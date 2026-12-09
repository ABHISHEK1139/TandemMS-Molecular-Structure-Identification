"""Spec2Mol-NP: Multi-Scale High-Res Spectrum Transformer + Multi-Type Fingerprint & Cross-Modal Contrastive Encoder.

Original architecture designed for CASMI 2026 natural-product MS/MS -> structure identification:
- High-resolution multi-scale sinusoidal m/z and neutral-loss (prec - mz) encodings (10^-2 to 10^3.3 Da)
- Intensity encodings [sqrt(it), it, log1p(100*it)/log(101)]
- Rich acquisition conditioning token (precursor m/z, adduct over all 60 CASMI adducts, collision energy, merge count, polarity)
- 6-layer Pre-LN Transformer with [CLS, masked-mean] pooling
- Dual-task heads:
  1. 10,226-bit multi-type fingerprint logits (ECFP4/ECFP6/FCFP4/RDK6/AP/TT/MACCS via fp_bits.npy) for direct
     dot-product retrieval over massive precomputed pools (VT 47.7M, PubChem 105M, Candidate Pool).
  2. 256-d L2-normalized contrastive spectrum-molecule cross-modal embedding for nonlinear candidate reranking.
  3. 10-element count head (C, H, N, O, P, S, F, Cl, Br, I).
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_ADDUCT_DEFAULT = 60
N_ELEM_DEFAULT = 10


class SinEmb(nn.Module):
    def __init__(self, dim: int, lo: float = -2.0, hi: float = 3.3):
        super().__init__()
        n = dim // 2
        wav = torch.pow(10.0, (hi - lo) * torch.linspace(0.0, 1.0, n) + lo)
        self.register_buffer("inv", (2.0 * math.pi) / wav)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = x.float().unsqueeze(-1) * self.inv
        return torch.cat([torch.sin(a), torch.cos(a)], dim=-1)


class TransformerBlock(nn.Module):
    def __init__(self, d: int, heads: int, drop: float = 0.1):
        super().__init__()
        self.heads = heads
        self.n1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.n2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(
            nn.Linear(d, 4 * d),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(4 * d, d),
        )
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor, pad: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        y = self.n1(x)
        q, k, v = self.qkv(y).view(B, N, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        attn_mask = (~pad)[:, None, None, :]
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        x = x + self.drop(self.proj(a.transpose(1, 2).reshape(B, N, D)))
        x = x + self.drop(self.ff(self.n2(x)))
        return x


class Spec2MolNP(nn.Module):
    def __init__(
        self,
        nbits: int = 10226,
        d: int = 320,
        layers: int = 6,
        heads: int = 8,
        embed_dim: int = 256,
        drop: float = 0.1,
        n_adduct: int = N_ADDUCT_DEFAULT,
        n_elem: int = N_ELEM_DEFAULT,
    ):
        super().__init__()
        self.nbits = nbits
        self.d = d
        self.layers = layers
        self.heads = heads
        self.embed_dim = embed_dim

        # Peak encoder: 128 mz + 128 nl + 64 intensity = 320 -> d
        d_mz = 128
        d_nl = 128
        d_it = 64
        self.mz_emb = SinEmb(d_mz, lo=-2.0, hi=3.3)
        self.nl_emb = SinEmb(d_nl, lo=-2.0, hi=3.3)
        self.it_emb = nn.Linear(3, d_it)
        self.peak_proj = nn.Sequential(
            nn.Linear(d_mz + d_nl + d_it, d),
            nn.GELU(),
            nn.Linear(d, d),
        )

        # Global conditioning token
        self.prec_emb = SinEmb(128, lo=-2.0, hi=3.3)
        self.ce_emb = SinEmb(64, lo=0.0, hi=2.2)
        self.ad_emb = nn.Embedding(n_adduct, d)
        self.global_proj = nn.Sequential(
            nn.Linear(128 + 64 + 4, d),
            nn.GELU(),
            nn.Linear(d, d),
        )

        self.blocks = nn.ModuleList([TransformerBlock(d, heads, drop) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)

        # Dual heads from [CLS, masked_mean] (2*d)
        self.fp_head = nn.Sequential(
            nn.Linear(2 * d, 1536),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(1536, nbits),
        )
        self.spec_proj = nn.Sequential(
            nn.Linear(2 * d, 512),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(512, embed_dim),
        )
        self.mol_encoder = nn.Sequential(
            nn.Linear(nbits, 768),
            nn.LayerNorm(768),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(768, 384),
            nn.GELU(),
            nn.Linear(384, embed_dim),
        )
        self.elem_head = nn.Sequential(
            nn.Linear(2 * d, 256),
            nn.GELU(),
            nn.Linear(256, n_elem),
        )

    def encode_spectra(
        self,
        mz: torch.Tensor,
        it: torch.Tensor,
        pad: torch.Tensor,
        prec: torch.Tensor,
        ad: torch.Tensor,
        ce: torch.Tensor,
        ce_known: torch.Tensor,
        merged: torch.Tensor,
        mode: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, N = mz.shape
        nl = (prec[:, None] - mz).clamp(min=0.0)
        it_log = torch.log1p(100.0 * (it * it)) / math.log(101.0)
        it_feat = self.it_emb(torch.stack([it, it * it, it_log], dim=-1))
        p = self.peak_proj(torch.cat([self.mz_emb(mz), self.nl_emb(nl), it_feat], dim=-1))

        g_in = torch.cat(
            [
                self.prec_emb(prec),
                self.ce_emb(ce / 10.0 + 1.0) * ce_known.unsqueeze(-1),
                ce_known.unsqueeze(-1),
                merged.unsqueeze(-1),
                mode.unsqueeze(-1),
                torch.log1p(prec).unsqueeze(-1) / 10.0,
            ],
            dim=-1,
        )
        g = self.global_proj(g_in) + self.ad_emb(ad)

        x = torch.cat([g.unsqueeze(1), p], dim=1)
        pad_full = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=pad.device), pad], dim=1)
        for blk in self.blocks:
            x = blk(x, pad_full)
        x = self.norm(x)

        cls = x[:, 0]
        msk = (~pad_full[:, 1:]).float().unsqueeze(-1)
        mean = (x[:, 1:] * msk).sum(dim=1) / msk.sum(dim=1).clamp(min=1.0)
        emb = torch.cat([cls, mean], dim=-1)

        fp_logits = self.fp_head(emb)
        z_spec = F.normalize(self.spec_proj(emb), dim=-1)
        elem_pred = self.elem_head(emb)
        return fp_logits, z_spec, elem_pred

    def encode_molecules(self, fp: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.mol_encoder(fp), dim=-1)

    def forward(self, mz, it, pad, prec, ad, ce, ce_known, merged, mode):
        """FPNet/ModelBank compatible signature returning (fp_logits, elem_pred)."""
        fp_logits, _, elem_pred = self.encode_spectra(mz, it, pad, prec, ad, ce, ce_known, merged, mode)
        return fp_logits, elem_pred
