"""Self-contained Kaggle runtime helpers for CASMI 2026 v166 & v167.

Provides:
  - score_spec2mol_np: Spec2Mol-NP fingerprint + contrastive scoring
  - score_class3_dual_contrast: Class3DualContrastNet cos + fp scoring
  - score_fiora_os_v1: FIORA OS v1.0.0 forward MS/MS entropy similarity (OOM/deadline guarded)
  - conditional_pool_rescue_v167: Conditional PCL + non-pool NP insertion (protect_k=1)

The notebook builder inlines the training peak filter for offline Kaggle use.
"""
from __future__ import annotations

import importlib.machinery as _im
import importlib.util
import math
import os
import subprocess
import sys
import time
import types
import warnings
import zipfile
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize
from src.models.fpnet import prep_peaks as _prep_c3

RDLogger.DisableLog("rdApp.*")

C3_N_BITS = 6930
C3_ADDUCT_LIST = [
    "[M+H]+", "[M+NH4]+", "[M+Na]+", "[M+K]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M]+",
    "[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+C2H4O2-H]-", "[M+Cl]-", "[M]-",
    "[M+2H]2+", "[M-2H]-", "[2M+H]+", "[2M+Na]+", "[2M+NH4]+", "[2M-H]-", "[2M+K]+",
    "[2M+CH2O2-H]-", "[2M+C2H4O2-H]-", "[2M+Na-2H]-", "[M+Na-2H]-", "[M-H2O]+", "<unk>",
]
C3_ADDUCT_IX = {a: i for i, a in enumerate(C3_ADDUCT_LIST)}
FIORA_MODES = {"[M+H]+", "[M-H]-", "[M]+", "[M]-"}

_M2_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
_M3_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=4096)
_RK_GEN = rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=2048, maxPath=6)
_TE = rdMolStandardize.TautomerEnumerator()


def find_one(root: Path | str, filename: str, must_contain: Optional[str] = None) -> Optional[Path]:
    root_p = Path(root)
    if not root_p.exists():
        return None
    hits = sorted(root_p.rglob(filename), key=lambda p: len(str(p)))
    if must_contain:
        filt = [p for p in hits if must_contain in str(p)]
        if filt:
            hits = filt
    return hits[0] if hits else None


def _z_vec(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    fin = np.isfinite(a)
    out = np.zeros(len(a), dtype=np.float64)
    if fin.sum() >= 2 and a[fin].std() >= eps:
        out[fin] = (a[fin] - a[fin].mean()) / a[fin].std()
    return out


@lru_cache(maxsize=65536)
def _canonical_key14(smiles: str) -> str:
    if not smiles:
        return ""
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return ""
    return Chem.MolToInchiKey(_TE.Canonicalize(m))[:14]


def compute_fp6930_for_smiles(
    smiles_list: Sequence[str],
    bits_6930: np.ndarray,
    cache: Optional[Dict[str, Tuple[np.ndarray, float]]] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Tuple[np.ndarray, float]]]:
    if cache is None:
        cache = {}
    n_b = len(bits_6930)
    out = np.zeros((len(smiles_list), n_b), dtype=np.uint8)
    norms = np.ones(len(smiles_list), dtype=np.float64)
    for i, smi in enumerate(smiles_list):
        hit = cache.get(smi)
        if hit is None:
            v = np.zeros(n_b, dtype=np.uint8)
            m = Chem.MolFromSmiles(smi) if (smi and smi not in ("C", "CC", "CCC")) else None
            if m is not None:
                m2 = _M2_GEN.GetFingerprintAsNumPy(m).astype(np.uint8)
                m3 = _M3_GEN.GetFingerprintAsNumPy(m).astype(np.uint8)
                rk = _RK_GEN.GetFingerprintAsNumPy(m).astype(np.uint8)
                mac = np.array(MACCSkeys.GenMACCSKeys(m), dtype=np.uint8)
                v = np.concatenate([m2, m3, rk, mac], dtype=np.uint8)[bits_6930]
            nm = math.sqrt(max(1.0, float(v.sum())))
            hit = (v, nm)
            cache[smi] = hit
        out[i], norms[i] = hit
    return out, norms, cache


def score_spec2mol_np(
    assets_root: Path | str,
    active_mids: Sequence[str],
    s_items: Sequence[dict],
    s_spans: Sequence[Tuple[int, int]],
    m_items: Sequence[dict],
    m_spans: Sequence[Tuple[int, int]],
    fp_by_mol: Dict[str, Tuple[np.ndarray, np.ndarray]],
    top25_by_mid: Dict[str, List[str]],
    nbits: int,
    fpnet6_mod: Any,
    device: str,
    batch_size: int = 64,
    keep_model: bool = False,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, Any], Dict[str, Any]]:
    t0 = time.time()
    info: Dict[str, Any] = {"ok": False}
    ckpt_p = find_one(assets_root, "spec2mol_np_best.pt") or find_one(assets_root, "best.pt", must_contain="spec2mol")
    py_p = find_one(assets_root, "spec2mol_np.py")
    if ckpt_p is None or py_p is None:
        info["error"] = f"missing assets ckpt={ckpt_p} py={py_p}"
        return {}, {}, {}, info

    spec = importlib.util.spec_from_file_location("spec2mol_np_runtime_mod", str(py_p))
    s2m_mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(s2m_mod)

    ck = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
    cfg = ck.get("cfg", {"nbits": int(nbits), "d": 320, "layers": 6, "heads": 8, "embed_dim": 256})
    model = s2m_mod.Spec2MolNP(**cfg).to(device).eval()
    model.load_state_dict(ck["model"])

    def _enc_specs(items: Sequence[dict]) -> Tuple[np.ndarray, np.ndarray]:
        if not items:
            ed = int(cfg.get("embed_dim", 256))
            return np.zeros((0, int(nbits)), dtype=np.float32), np.zeros((0, ed), dtype=np.float32)
        ls, zs = [], []
        for st in range(0, len(items), batch_size):
            inp = fpnet6_mod.collate(items[st : st + batch_size], device)
            fl, zsp, _ = model.encode_spectra(*inp)
            ls.append(fl.float().cpu().numpy())
            zs.append(zsp.float().cpu().numpy())
        return np.concatenate(ls, axis=0), np.concatenate(zs, axis=0)

    # Collect unique valid 10226-bit FPs from fp_by_mol so molecule encoding runs once
    uniq_fp_by_smi: Dict[str, np.ndarray] = {}
    for mid in active_mids:
        cfp, val = fp_by_mol[mid]
        for j, smi in enumerate(top25_by_mid[mid]):
            if bool(val[j]) and smi not in uniq_fp_by_smi:
                uniq_fp_by_smi[smi] = cfp[j]

    uniq_smis = sorted(uniq_fp_by_smi.keys())
    mol_emb_by_smi: Dict[str, np.ndarray] = {}
    s2m_fp_by_mid: Dict[str, np.ndarray] = {}
    s2m_ct_by_mid: Dict[str, np.ndarray] = {}
    q_fp_by_mid: Dict[str, np.ndarray] = {}
    q_z_by_mid: Dict[str, np.ndarray] = {}

    with torch.inference_mode():
        sz_l, sz_z = _enc_specs(s_items)
        mz_l, mz_z = _enc_specs(m_items)
        if uniq_smis:
            mat = np.stack([uniq_fp_by_smi[s] for s in uniq_smis], axis=0).astype(np.float32)
            embs = []
            for st in range(0, len(mat), 2048):
                Ft = torch.as_tensor(mat[st : st + 2048], device=device, dtype=torch.float32)
                embs.append(model.encode_molecules(Ft).float().cpu().numpy())
            all_embs = np.concatenate(embs, axis=0)
            for s, e in zip(uniq_smis, all_embs):
                mol_emb_by_smi[s] = e

    ed = int(cfg.get("embed_dim", 256))
    for mi, mid in enumerate(active_mids):
        top = top25_by_mid[mid]
        K = len(top)
        cfp, val = fp_by_mol[mid]
        a, b = s_spans[mi]
        ma, mb = m_spans[mi]
        parts_l, parts_z = [], []
        if b > a:
            parts_l.append(sz_l[a:b].mean(axis=0))
            parts_z.append(sz_z[a:b].mean(axis=0))
        if mb > ma:
            parts_l.append(mz_l[ma:mb].mean(axis=0))
            parts_z.append(mz_z[ma:mb].mean(axis=0))
        if not parts_l or K == 0:
            s2m_fp_by_mid[mid] = np.full(K, np.nan, dtype=np.float64)
            s2m_ct_by_mid[mid] = np.full(K, np.nan, dtype=np.float64)
            continue
        q_fp = np.mean(parts_l, axis=0).astype(np.float64)
        q_z = np.mean(parts_z, axis=0).astype(np.float64)
        q_z = q_z / max(1e-8, float(np.linalg.norm(q_z)))
        q_fp_by_mid[mid] = q_fp
        q_z_by_mid[mid] = q_z

        F10 = cfp.astype(np.float64)
        sc_fp = np.where(val, F10 @ q_fp, np.nan)
        cand_e = np.stack(
            [mol_emb_by_smi[s] if (bool(val[j]) and s in mol_emb_by_smi) else np.zeros(ed, dtype=np.float32) for j, s in enumerate(top)],
            axis=0,
        ).astype(np.float64)
        sc_ct = np.where(val, cand_e @ q_z, np.nan)
        s2m_fp_by_mid[mid] = sc_fp
        s2m_ct_by_mid[mid] = sc_ct

    if not keep_model:
        del model, ck
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()
        model_ref = None
    else:
        model_ref = model

    ctx = {
        "model": model_ref,
        "q_fp": q_fp_by_mid,
        "q_z": q_z_by_mid,
        "mol_embs": mol_emb_by_smi,
        "embed_dim": ed,
    }
    info.update(ok=True, scored=len(q_fp_by_mid), seconds=round(time.time() - t0, 2))
    return s2m_fp_by_mid, s2m_ct_by_mid, ctx, info


class _SinEmb(nn.Module):
    def __init__(self, dim: int, lo: float = -2.0, hi: float = 3.3):
        super().__init__()
        n = dim // 2
        wav = torch.pow(10.0, (hi - lo) * torch.linspace(0.0, 1.0, n) + lo)
        self.register_buffer("inv", (2.0 * math.pi) / wav)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = x.unsqueeze(-1) * self.inv
        return torch.cat([torch.sin(a), torch.cos(a)], -1)


class _TransformerBlock(nn.Module):
    def __init__(self, d: int, h: int, drop: float = 0.1):
        super().__init__()
        self.h = h
        self.n1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.o = nn.Linear(d, d)
        self.n2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor, pad: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        y = self.n1(x)
        q, k, v = self.qkv(y).view(B, N, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        m = (~pad)[:, None, None, :]
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=m)
        x = x + self.drop(self.o(a.transpose(1, 2).reshape(B, N, D)))
        return x + self.drop(self.ff(self.n2(x)))


class Class3DualContrastNet(nn.Module):
    def __init__(self, d: int = 256, layers: int = 5, heads: int = 8, proj_dim: int = 256, drop: float = 0.1):
        super().__init__()
        self.mz_emb = _SinEmb(96)
        self.nl_emb = _SinEmb(96)
        self.pk_lin = nn.Linear(96 + 96 + 4, d)
        self.prec_emb = _SinEmb(128)
        self.ce_emb = _SinEmb(32, lo=0.0, hi=2.2)
        self.ad_emb = nn.Embedding(len(C3_ADDUCT_LIST), 64)
        self.gl_lin = nn.Linear(128 + 32 + 64 + 3, d)
        self.blocks = nn.ModuleList([_TransformerBlock(d, heads, drop) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.spec_proj = nn.Sequential(nn.Linear(2 * d, 512), nn.GELU(), nn.Dropout(drop), nn.Linear(512, proj_dim))
        self.fp_head = nn.Sequential(nn.Linear(2 * d, 1024), nn.GELU(), nn.Dropout(drop), nn.Linear(1024, C3_N_BITS))
        self.mol_enc = nn.Sequential(
            nn.Linear(C3_N_BITS, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(512, proj_dim),
        )
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07)))

    def encode_spectrum(self, mz, it, pad, prec, ad, ce, ce_known, mode):
        B, N = mz.shape
        nl = (prec[:, None] - mz).clamp(min=0.0)
        frac = mz / prec[:, None].clamp(min=1.0)
        pk_scalar = torch.stack([it, it * it, torch.log1p(100.0 * it * it) / 4.615, frac], dim=-1)
        p = self.pk_lin(torch.cat([self.mz_emb(mz), self.nl_emb(nl), pk_scalar], dim=-1))
        g = self.gl_lin(torch.cat([
            self.prec_emb(prec),
            self.ce_emb(ce / 10.0 + 1.0),
            self.ad_emb(ad),
            ce_known.unsqueeze(-1),
            mode.unsqueeze(-1),
            torch.log1p(prec).unsqueeze(-1) / 10.0,
        ], dim=-1))
        x = torch.cat([g.unsqueeze(1), p], dim=1)
        pad_full = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=pad.device), pad], dim=1)
        for blk in self.blocks:
            x = blk(x, pad_full)
        x = self.norm(x)
        cls = x[:, 0]
        msk = (~pad_full[:, 1:]).float().unsqueeze(-1)
        mean = (x[:, 1:] * msk).sum(1) / msk.sum(1).clamp(min=1.0)
        emb = torch.cat([cls, mean], dim=-1)
        z_spec = F.normalize(self.spec_proj(emb), dim=-1)
        fp_logits = self.fp_head(emb)
        return z_spec, fp_logits

    def encode_molecule(self, fp_float: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.mol_enc(fp_float), dim=-1)


def _collate_c3_spectra(rows_batch: Sequence[tuple], max_peaks: int = 96, device: str = "cuda"):
    B = len(rows_batch)
    lens = [min(max_peaks, len(r[0])) for r in rows_batch]
    N = max(1, max(lens))
    mz = np.zeros((B, N), np.float32)
    it = np.zeros((B, N), np.float32)
    pad = np.ones((B, N), bool)
    prec = np.zeros(B, np.float32)
    ad = np.zeros(B, np.int64)
    ce = np.zeros(B, np.float32)
    ce_known = np.zeros(B, np.float32)
    mode = np.zeros(B, np.float32)
    for i, (pm, pi, p_mz, ad_ix, ce_v, ce_k, md) in enumerate(rows_batch):
        n = min(N, len(pm))
        if n > 0:
            mz[i, :n] = pm[:n]
            it[i, :n] = pi[:n]
            pad[i, :n] = False
        else:
            pad[i, 0] = False
        prec[i] = p_mz
        ad[i] = ad_ix
        ce[i] = ce_v
        ce_known[i] = ce_k
        mode[i] = md
    T = lambda a: torch.as_tensor(a, device=device)
    return T(mz), T(it), T(pad), T(prec), T(ad), T(ce), T(ce_known), T(mode)


def score_class3_dual_contrast(
    bundle_dir: Path | str,
    active_mids: Sequence[str],
    active_spec_df: Optional[pd.DataFrame],
    s_items: Sequence[dict],
    s_spans: Sequence[Tuple[int, int]],
    top25_by_mid: Dict[str, List[str]],
    fpnet6_mod: Any,
    device: str,
    keep_model: bool = False,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, Any], Dict[str, Any]]:
    t0 = time.time()
    info: Dict[str, Any] = {"ok": False}
    bdir = Path(bundle_dir)
    ckpt_p = bdir / "class3_dual_contrast_net.pt"
    bits_p = bdir / "fp_bits_6930.npy"
    if not ckpt_p.is_file() or not bits_p.is_file():
        info["error"] = f"missing c3 files in {bdir}"
        return {}, {}, {}, info

    bits_6930 = np.load(bits_p)
    ck = torch.load(str(ckpt_p), map_location="cpu", weights_only=True)
    model = Class3DualContrastNet(d=256, layers=5, heads=8, proj_dim=256, drop=0.1).to(device).eval()
    model.load_state_dict(ck["model"])

    uniq_smis = sorted({s for mid in active_mids for s in top25_by_mid[mid]})
    fp6930_mat, _, fp6930_cache = compute_fp6930_for_smiles(uniq_smis, bits_6930)
    smi_to_i = {s: i for i, s in enumerate(uniq_smis)}

    # Build spectra tuples matching training/eval (prep_peaks(..., max_peaks=96), ce=25.0, ce_known=0.0)
    df_by_mid: Dict[str, list] = {}
    if active_spec_df is not None and len(active_spec_df) > 0:
        has_raw = (
            "ms2_mzs" in active_spec_df.columns
            and ("ms2_normalized_intensities" in active_spec_df.columns or "ms2_intensities" in active_spec_df.columns)
        )
        if has_raw:
            it_col = "ms2_normalized_intensities" if "ms2_normalized_intensities" in active_spec_df.columns else "ms2_intensities"
            for r in active_spec_df.itertuples(index=False):
                mid = str(r.molecule_id)
                lst = df_by_mid.setdefault(mid, [])
                if len(lst) >= 16:
                    continue
                ad = str(getattr(r, "adduct", ""))
                p_mz = float(getattr(r, "precursor_mz", 0.0))
                pm, pi = _prep_c3(r.ms2_mzs, getattr(r, it_col), p_mz, max_peaks=96)
                ad_ix = C3_ADDUCT_IX.get(ad, C3_ADDUCT_IX["<unk>"])
                md = 1.0 if ad.endswith("+") else -1.0
                lst.append((pm, pi, p_mz, ad_ix, 25.0, 0.0, md))

    q_items: List[tuple] = []
    q_mids: List[str] = []
    for mid in active_mids:
        for item in df_by_mid.get(mid, []):
            q_items.append(item)
            q_mids.append(mid)

    mol_emb_by_smi: Dict[str, np.ndarray] = {}
    q_z_by_mid: Dict[str, np.ndarray] = {}
    q_fp_by_mid: Dict[str, np.ndarray] = {}
    c3_cos_by_mid: Dict[str, np.ndarray] = {}
    c3_fp_by_mid: Dict[str, np.ndarray] = {}

    with torch.inference_mode():
        if uniq_smis:
            m_list = []
            for st in range(0, len(uniq_smis), 512):
                tfp = torch.from_numpy(fp6930_mat[st : st + 512].astype(np.float32)).to(device)
                m_list.append(model.encode_molecule(tfp).float().cpu().numpy())
            all_m = np.concatenate(m_list, axis=0)
            for s, e in zip(uniq_smis, all_m):
                mol_emb_by_smi[s] = e

        qz_list, qfp_list = [], []
        for st in range(0, len(q_items), 256):
            zs, fpl = model.encode_spectrum(*_collate_c3_spectra(q_items[st : st + 256], device=device))
            qz_list.append(zs.float().cpu().numpy())
            qfp_list.append(fpl.float().cpu().numpy())
        qz_all = np.concatenate(qz_list, axis=0) if qz_list else np.zeros((0, 256), dtype=np.float32)
        qfp_all = np.concatenate(qfp_list, axis=0) if qfp_list else np.zeros((0, C3_N_BITS), dtype=np.float32)

    bz: Dict[str, list] = {}
    bfp: Dict[str, list] = {}
    for mid, zv, fv in zip(q_mids, qz_all, qfp_all):
        bz.setdefault(mid, []).append(zv)
        bfp.setdefault(mid, []).append(fv)

    for mid in active_mids:
        top = top25_by_mid[mid]
        K = len(top)
        if mid not in bz or K == 0:
            c3_cos_by_mid[mid] = np.full(K, np.nan, dtype=np.float64)
            c3_fp_by_mid[mid] = np.full(K, np.nan, dtype=np.float64)
            continue
        zv = np.mean(bz[mid], axis=0).astype(np.float64)
        zv = zv / max(1e-8, float(np.linalg.norm(zv)))
        fv = np.mean(bfp[mid], axis=0).astype(np.float64)
        q_z_by_mid[mid] = zv
        q_fp_by_mid[mid] = fv

        idxs = [smi_to_i[s] for s in top]
        me = np.stack([mol_emb_by_smi[s] for s in top], axis=0).astype(np.float64)
        fp_sub = fp6930_mat[idxs].astype(np.float64)
        norms = np.array([fp6930_cache[s][1] for s in top], dtype=np.float64)
        c3_cos_by_mid[mid] = me @ zv
        c3_fp_by_mid[mid] = (fp_sub @ fv) / norms

    if not keep_model:
        del model, ck
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()
        model_ref = None
    else:
        model_ref = model

    ctx = {
        "model": model_ref,
        "bits_6930": bits_6930,
        "fp6930_cache": fp6930_cache,
        "mol_embs": mol_emb_by_smi,
        "q_z": q_z_by_mid,
        "q_fp": q_fp_by_mid,
    }
    info.update(ok=bool(q_z_by_mid), scored=len(q_z_by_mid), seconds=round(time.time() - t0, 2))
    return c3_cos_by_mid, c3_fp_by_mid, ctx, info


class _StubVal:
    def __init__(self, *a, **k):
        pass

    def __call__(self, *a, **k):
        return _StubVal()

    def __getattr__(self, k):
        if k.startswith("__"):
            raise AttributeError(k)
        return _StubVal()


class _StubMod(types.ModuleType):
    def __getattr__(self, k):
        if k.startswith("__"):
            raise AttributeError(k)
        return _StubVal()


class _StubFinder:
    def __init__(self, roots: Sequence[str]):
        self.roots = set(roots)

    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in self.roots or name.startswith("fiora.visualization"):
            return _im.ModuleSpec(name, self, is_package=True)
        return None

    def create_module(self, spec):
        m = _StubMod(spec.name)
        m.__path__ = []
        return m

    def exec_module(self, module):
        pass


def _install_torch_scatter_shim():
    mod = types.ModuleType("torch_scatter")

    def scatter_sum(src: torch.Tensor, index: torch.Tensor, dim: int = -1, out: Optional[torch.Tensor] = None, dim_size: Optional[int] = None) -> torch.Tensor:
        if out is None:
            size = list(src.shape)
            if dim_size is None:
                dim_size = int(index.max().item()) + 1 if index.numel() > 0 else 0
            size[dim] = dim_size
            out = src.new_zeros(size)
        idx = index
        while idx.dim() < src.dim():
            idx = idx.unsqueeze(-1)
        idx = idx.expand_as(src)
        return out.scatter_add(dim, idx, src)

    def scatter_add(src: torch.Tensor, index: torch.Tensor, dim: int = -1, out: Optional[torch.Tensor] = None, dim_size: Optional[int] = None) -> torch.Tensor:
        return scatter_sum(src, index, dim=dim, out=out, dim_size=dim_size)

    def scatter_mean(src: torch.Tensor, index: torch.Tensor, dim: int = -1, out: Optional[torch.Tensor] = None, dim_size: Optional[int] = None) -> torch.Tensor:
        s = scatter_sum(src, index, dim=dim, out=out, dim_size=dim_size)
        ones = src.new_ones(src.shape)
        c = scatter_sum(ones, index, dim=dim, dim_size=s.shape[dim]).clamp(min=1.0)
        return s / c

    def scatter_max(src: torch.Tensor, index: torch.Tensor, dim: int = -1, out: Optional[torch.Tensor] = None, dim_size: Optional[int] = None):
        if dim_size is None:
            dim_size = int(index.max().item()) + 1 if index.numel() > 0 else 0
        size = list(src.shape)
        size[dim] = dim_size
        idx = index
        while idx.dim() < src.dim():
            idx = idx.unsqueeze(-1)
        idx = idx.expand_as(src)
        if out is None:
            out = src.new_full(size, float("-inf"))
        res = out.scatter_reduce(dim, idx, src, reduce="amax", include_self=True)
        res = torch.where(torch.isfinite(res), res, src.new_zeros(()))
        arg = index.new_zeros(size, dtype=torch.long)
        return res, arg

    def scatter_min(src: torch.Tensor, index: torch.Tensor, dim: int = -1, out: Optional[torch.Tensor] = None, dim_size: Optional[int] = None):
        r, a = scatter_max(-src, index, dim=dim, out=None if out is None else -out, dim_size=dim_size)
        return -r, a

    def scatter(src: torch.Tensor, index: torch.Tensor, dim: int = -1, out: Optional[torch.Tensor] = None, dim_size: Optional[int] = None, reduce: str = "sum"):
        if reduce in ("sum", "add"):
            return scatter_sum(src, index, dim=dim, out=out, dim_size=dim_size)
        if reduce == "mean":
            return scatter_mean(src, index, dim=dim, out=out, dim_size=dim_size)
        if reduce == "max":
            return scatter_max(src, index, dim=dim, out=out, dim_size=dim_size)[0]
        if reduce == "min":
            return scatter_min(src, index, dim=dim, out=out, dim_size=dim_size)[0]
        raise ValueError(f"Unsupported reduce={reduce}")

    mod.scatter_sum = scatter_sum
    mod.scatter_add = scatter_add
    mod.scatter_mean = scatter_mean
    mod.scatter_max = scatter_max
    mod.scatter_min = scatter_min
    mod.scatter = scatter
    sys.modules["torch_scatter"] = mod


def _fiora_clean(mz, it, prec, floor=0.01, topk=150):
    mz = np.asarray(mz, float)
    it = np.asarray(it, float)
    if mz.ndim != 1 or it.ndim != 1 or len(mz) != len(it) or not np.isfinite(prec):
        return np.array([], dtype=float), np.array([], dtype=float)
    k = np.isfinite(mz) & (mz > 0) & (mz <= prec + 1.0) & np.isfinite(it) & (it > 0)
    mz, it = mz[k], it[k]
    if len(it) == 0:
        return mz, it
    k = it >= floor * it.max()
    mz, it = mz[k], it[k]
    if len(it) > topk:
        o = np.argsort(-it)[:topk]
        mz, it = mz[o], it[o]
    o = np.argsort(mz)
    return mz[o], it[o]


def _fiora_weight(p):
    p = p / p.sum()
    s = -np.sum(p * np.log(p))
    if s < 3.0:
        p = p ** (0.25 + 0.25 * s)
        p = p / p.sum()
    return p


def _fiora_entropy_sim(mz1, i1, mz2, i2, tol=0.01) -> float:
    if len(mz1) == 0 or len(mz2) == 0:
        return 0.0
    a = _fiora_weight(np.asarray(i1, float))
    b = _fiora_weight(np.asarray(i2, float))
    used = np.zeros(len(mz2), bool)
    merged = []
    ua = np.zeros(len(mz1), bool)
    for i in np.argsort(-a):
        j0 = np.searchsorted(mz2, mz1[i] - tol)
        j1 = np.searchsorted(mz2, mz1[i] + tol, "right")
        best, bj = -1.0, -1
        for j in range(j0, j1):
            if not used[j] and b[j] > best:
                best, bj = b[j], j
        if bj >= 0:
            used[bj] = True
            ua[i] = True
            merged.append(a[i] + b[bj])
    rest = np.concatenate([a[~ua], b[~used], np.asarray(merged)])
    ab = rest / 2.0
    ab = ab[ab > 0]
    h = lambda p: -np.sum(p * np.log(p))
    sa, sb, sab = h(a[a > 0]), h(b[b > 0]), h(ab)
    return float(max(0.0, 1.0 - (2 * sab - sa - sb) / np.log(4)))


def _fiora_energy_ev(ce_ev) -> Optional[float]:
    try:
        values = np.atleast_1d(np.asarray(ce_ev, float))
        if not np.isfinite(values).all():
            return None
        ev = float(values.mean()) if len(values) else float("nan")
    except (ValueError, TypeError):
        return None
    return ev if np.isfinite(ev) and 1.0 < ev <= 100.0 else None


def score_fiora_os_v1(
    assets_root: Path | str,
    active_mids: Sequence[str],
    active_spec_df: Optional[pd.DataFrame],
    top25_by_mid: Dict[str, List[str]],
    device: str,
    site_dir: str | Path = "/kaggle/working/fiora_site",
    max_seconds: float = 240.0,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    t0 = time.time()
    info: Dict[str, Any] = {"ok": False}
    out_by_mid: Dict[str, np.ndarray] = {}

    if active_spec_df is None or len(active_spec_df) == 0:
        info["error"] = "empty active_spec_df"
        return out_by_mid, info

    state_p = find_one(assets_root, "fiora_OS_v1.0.0_state.pt")
    fm_p = find_one(assets_root, "FioraModel.py")
    if state_p is None or fm_p is None:
        info["error"] = f"missing FIORA assets state={state_p} fm={fm_p}"
        return out_by_mid, info

    fiora_root = state_p.parent.parent
    fiora_src = fm_p.parent.parent.parent

    site_p = Path(site_dir)
    site_p.mkdir(parents=True, exist_ok=True)
    whl_dir = fiora_root / "wheels"
    if whl_dir.is_dir():
        for whl in sorted(whl_dir.glob("*-any.whl")):
            mk = site_p / (whl.name + ".ok")
            if not mk.exists():
                with zipfile.ZipFile(whl, "r") as zf:
                    zf.extractall(site_p)
                mk.write_text("ok", encoding="utf-8")
        if importlib.util.find_spec("torch_scatter") is None or importlib.util.find_spec("torch_geometric") is None:
            plat_whls = [str(w) for w in sorted(whl_dir.glob("*.whl")) if not w.name.endswith("-any.whl")]
            if plat_whls:
                subprocess.run(
                    [sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", "--target", str(site_p)] + plat_whls,
                    capture_output=True,
                    text=True,
                )

    for p_str in (str(site_p), str(fiora_src)):
        if p_str not in sys.path:
            sys.path.insert(0, p_str)

    warnings.filterwarnings("ignore")
    try:
        import torch_geometric  # noqa: F401
        from torch_geometric.data import Batch
    except Exception as e:
        info["error"] = f"torch_geometric unavailable: {type(e).__name__}: {e}"
        return out_by_mid, info

    try:
        import torch_scatter  # noqa: F401
    except ModuleNotFoundError:
        _install_torch_scatter_shim()

    opt_mods = [m for m in ("IPython", "dill", "fastobo", "matplotlib", "pylab", "seaborn") if importlib.util.find_spec(m) is None]
    if opt_mods and not any(isinstance(f, _StubFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _StubFinder(opt_mods))

    from fiora.GNN.FioraModel import FioraModel
    from fiora.MS.SimulationFramework import SimulationFramework
    from fiora.GNN.AtomFeatureEncoder import AtomFeatureEncoder
    from fiora.GNN.BondFeatureEncoder import BondFeatureEncoder
    from fiora.GNN.CovariateFeatureEncoder import CovariateFeatureEncoder
    from fiora.MOL.Metabolite import Metabolite

    model = FioraModel.load_from_state_dict(str(state_p).replace("_state.pt", ".pt")).eval().to(device)
    params = model.model_params
    sets = params.get("setup_features_categorical_set")
    node_enc = AtomFeatureEncoder(feature_list=["symbol", "num_hydrogen", "ring_type"])
    bond_enc = BondFeatureEncoder(feature_list=["bond_type", "ring_type"])
    setup_enc = CovariateFeatureEncoder(
        feature_list=["collision_energy", "molecular_weight", "precursor_mode", "instrument", "element_composition"],
        sets_overwrite=sets,
    )
    rt_enc = CovariateFeatureEncoder(
        feature_list=["molecular_weight", "precursor_mode", "instrument"],
        sets_overwrite=sets,
    )
    setup_enc.normalize_features["collision_energy"]["max"] = 100.0
    setup_enc.normalize_features["molecular_weight"]["max"] = 1000.0
    rt_enc.normalize_features["molecular_weight"]["max"] = 1000.0
    sim = SimulationFramework(None, dev=device)
    transform_prob = "square" if params.get("training_label") == "compiled_probsSQRT" else "None"

    it_col = "ms2_normalized_intensities" if "ms2_normalized_intensities" in active_spec_df.columns else "ms2_intensities"
    ce_col = "collision_energy_ev" if "collision_energy_ev" in active_spec_df.columns else ("collision_energy" if "collision_energy" in active_spec_df.columns else None)

    q_specs: Dict[str, List[Tuple[str, float, np.ndarray, np.ndarray]]] = {}
    has_neg: Dict[str, bool] = {}
    for r in active_spec_df.itertuples(index=False):
        mid = str(r.molecule_id)
        ad = str(getattr(r, "adduct", ""))
        if ad not in FIORA_MODES or ce_col is None:
            continue
        ev = _fiora_energy_ev(getattr(r, ce_col))
        if ev is None:
            continue
        mz, it = _fiora_clean(getattr(r, "ms2_mzs"), getattr(r, it_col), float(getattr(r, "precursor_mz", np.nan)))
        if not len(mz):
            continue
        q_specs.setdefault(mid, []).append((ad, ev, mz, it))
        if ad.endswith("-"):
            has_neg[mid] = True

    # Prioritize negative-mode molecules first within deadline
    prioritized_mids = sorted(
        [m for m in active_mids if m in q_specs],
        key=lambda m: (0 if has_neg.get(m, False) else 1, active_mids.index(m) if isinstance(active_mids, list) else 0),
    )
    req_smis = sorted({s for m in prioritized_mids for s in top25_by_mid[m]})
    mols: Dict[str, Any] = {}
    timed_out = False
    for smi in req_smis:
        if (time.time() - t0) >= max_seconds * 0.45:
            timed_out = True
            break
        try:
            m = Metabolite(smi)
            m.create_molecular_structure_graph()
            m.compute_graph_attributes(node_enc, bond_enc)
            m.add_metadata({"name": "q", "collision_energy": 40.0, "instrument": "HCD", "precursor_mode": "[M+H]+"}, setup_enc, rt_enc)
            m.fragment_MOL(depth=1)
            mols[smi] = m
        except (ValueError, RuntimeError, IndexError, KeyError):
            mols[smi] = None

    req_conds: set[Tuple[str, str, float]] = set()
    for mid in prioritized_mids:
        conds = {(ad, ev) for ad, ev, _, _ in q_specs[mid]}
        for smi in top25_by_mid[mid]:
            if mols.get(smi) is not None:
                for ad, ev in conds:
                    req_conds.add((smi, ad, ev))

    jobs = sorted(req_conds, key=lambda t: len(mols[t[0]].edges_as_tuples))
    pred_cache: Dict[Tuple[str, str, float], Tuple[np.ndarray, np.ndarray]] = {}
    oom_fallbacks = 0

    def _run_chunk(chunk_items):
        data_list = []
        for smi, ad, ev in chunk_items:
            m = mols[smi]
            m.add_metadata({"name": "q", "collision_energy": float(ev), "instrument": "HCD", "precursor_mode": ad}, setup_enc, rt_enc)
            data_list.append(m.as_geometric_data(with_labels=False))
        batch = Batch.from_data_list(data_list).to(device)
        with torch.no_grad():
            out = model(batch, with_RT=False, with_CCS=False)
        probs = out["fragment_probs"].detach().cpu()
        sptr = out["segment_ptr"].detach().cpu().tolist()
        for k, (smi, ad, ev) in enumerate(chunk_items):
            m = mols[smi]
            m.compiled_probsALL_pred = probs[sptr[k] : sptr[k + 1]]
            sp_p = sim.simulate_spectrum(m, "compiled_probsALL_pred", precursor_mode=ad, transform_prob=transform_prob, min_intensity=0.001)
            pm = np.asarray(sp_p["mz"], float)
            pi = np.asarray(sp_p["intensity"], float)
            if len(pi) and np.isfinite(pm).all() and np.isfinite(pi).all() and (pi >= 0).all() and pi.sum() > 0:
                o = np.argsort(pm)
                pred_cache[(smi, ad, ev)] = (pm[o], pi[o])
        del batch, out, probs

    idx = 0
    while idx < len(jobs):
        if (time.time() - t0) >= max_seconds:
            timed_out = True
            break
        n_edges = len(mols[jobs[idx][0]].edges_as_tuples)
        bs = 4 if n_edges <= 40 else (2 if n_edges <= 65 else 1)
        chunk = []
        while idx < len(jobs) and len(chunk) < bs:
            ce_cnt = len(mols[jobs[idx][0]].edges_as_tuples)
            if chunk and ((n_edges <= 40 and ce_cnt > 40) or (n_edges <= 65 and ce_cnt > 65) or ce_cnt > 80):
                break
            chunk.append(jobs[idx])
            idx += 1
        try:
            _run_chunk(chunk)
        except RuntimeError:
            if str(device).startswith("cuda"):
                torch.cuda.empty_cache()
            oom_fallbacks += 1
            for item in chunk:
                try:
                    _run_chunk([item])
                except RuntimeError:
                    if str(device).startswith("cuda"):
                        torch.cuda.empty_cache()

    n_valid_mols = 0
    for mid in active_mids:
        sps = q_specs.get(mid, [])
        top = top25_by_mid[mid]
        arr = np.full(len(top), np.nan, dtype=np.float64)
        if not sps:
            out_by_mid[mid] = arr
            continue
        for ci, smi in enumerate(top):
            sims = []
            ok = True
            for ad, ev, qm, qi in sps:
                pr = pred_cache.get((smi, ad, ev))
                if pr is None:
                    ok = False
                    break
                sims.append(_fiora_entropy_sim(qm, qi, pr[0], pr[1]))
            if ok and sims:
                arr[ci] = float(np.mean(sims))
        if np.isfinite(arr).sum() >= 2 and np.nanstd(arr) >= 1e-8:
            n_valid_mols += 1
        out_by_mid[mid] = arr

    graph_failures = sum(mol is None for mol in mols.values())
    del model, sim, mols
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()

    info.update(
        ok=bool(n_valid_mols) or not q_specs,
        graph_failures=graph_failures,
        covered_mols=len(q_specs),
        scored_mols=n_valid_mols,
        preds=len(pred_cache),
        jobs=len(jobs),
        oom_fallbacks=oom_fallbacks,
        timed_out=timed_out,
        seconds=round(time.time() - t0, 2),
    )
    return out_by_mid, info


def _insert_candidates(base, external, channels, protect_k=1, margin_thr=0.30, max_add=5,
                       unlock=False, locked=False, strict_only=False):
    """Retain the base ordering. An external leader must independently win all three channels."""
    if strict_only:
        unlock, max_add = True, 1
    scores = _z_vec(np.array([0.40, 0.35, 0.25]) @ channels)
    k = len(base)
    ref = scores[min(protect_k, k - 1)]
    picks = [i for i in np.argsort(-scores[k:], kind='stable')[:max_add]
             if scores[k + i] > ref + margin_thr]
    if not picks:
        return list(base), 0, False
    ins = [external[i] for i in picks]
    lead = k + picks[0]
    unanimous = bool(
        np.all(channels[:, lead] > np.max(np.delete(channels, lead, axis=1), axis=1))
    )
    promote = bool(unlock and not locked and protect_k == 1 and unanimous and
                   scores[lead] > max(scores[:k]) + margin_thr)
    if promote:
        result = ins[:1] + base[:1] + ins[1:] + base[1:]
    elif strict_only and (not unanimous or scores[lead] <= max(scores[:k]) + margin_thr):
        return list(base), 0, False
    else:
        result = base[:protect_k] + ins + base[protect_k:]
    return result[:25], len(ins), promote


def conditional_pool_rescue_v167(
    assets_root: Path | str,
    active_mids: Sequence[str],
    active_spec_df: Optional[pd.DataFrame],
    reordered_by_mid: Dict[str, List[str]],
    all_cands_by_mid: Dict[str, List[str]],
    lib_max_by_mid: Dict[str, float],
    d2_tan_raw: Dict[str, np.ndarray],
    d2_cos_raw: Dict[str, np.ndarray],
    d2_query_logits: Dict[str, np.ndarray],
    s2m_fp_by_mid: Dict[str, np.ndarray],
    s2m_ct_by_mid: Dict[str, np.ndarray],
    s2m_ctx: Dict[str, Any],
    c3_cos_by_mid: Dict[str, np.ndarray],
    c3_fp_by_mid: Dict[str, np.ndarray],
    c3_ctx: Dict[str, Any],
    fp_bits_10k: np.ndarray,
    chem_mod: Any,
    device: str,
    dmax_gate: float = 0.80,
    protect_k: int = 1,
    margin_thr: float = 0.30,
    max_add: int = 5,
    ppm_tol: float = 8.5,
    unlock: bool = False,
    locked_mids=(),
    evidence=None,
    strict_only: bool = False,
) -> Tuple[Dict[str, List[str]], Dict[str, Any]]:
    t0 = time.time()
    if rdBase.rdkitVersion != '2026.03.3':
        raise RuntimeError('Official candidate identity requires RDKit 2026.03.3')
    info: Dict[str, Any] = {"ok": False, "rescued_mols": 0, "inserted_cands": 0, "protect_k": int(protect_k), "margin_thr": float(margin_thr)}
    out_by_mid = {m: list(v) for m, v in reordered_by_mid.items()}

    pcl_p = find_one(assets_root, "pubchemlite_curated.parquet")
    np_p = find_one(assets_root, "natural_products.parquet")
    if pcl_p is None and np_p is None:
        info["error"] = "no external coverage parquet found"
        return out_by_mid, info
    if active_spec_df is None or len(active_spec_df) == 0:
        info["error"] = "empty active_spec_df"
        return out_by_mid, info

    pcl_mass = np.zeros(0, dtype=np.float64)
    pcl_smi = np.zeros(0, dtype=str)
    if pcl_p is not None and pcl_p.is_file():
        pcl = pd.read_parquet(pcl_p)
        pcl_mass = pcl["exact_mass"].values.astype(np.float64)
        pcl_smi = pcl["canonical_smiles"].values.astype(str)

    np_ext_mass = np.zeros(0, dtype=np.float64)
    np_ext_smi = np.zeros(0, dtype=str)
    if np_p is not None and np_p.is_file():
        np_tab = pd.read_parquet(np_p)
        np_ext = np_tab[(~np_tab["in_casmi_pool"]) & np_tab["mono_mass"].notna() & (np_tab["smiles"] != "")].copy()
        np_ext_mass = np_ext["mono_mass"].values.astype(np.float64)
        np_ext_smi = np_ext["smiles"].values.astype(str)

    # Map each active mid to its neutral mass
    m0_by_mid: Dict[str, float] = {}
    for r in active_spec_df.itertuples(index=False):
        mid = str(r.molecule_id)
        if mid in m0_by_mid:
            continue
        pmz = getattr(r, "precursor_mz", None)
        ad = getattr(r, "adduct", None)
        if pmz is None or ad is None:
            continue
        nm = float(chem_mod.neutral_mass([float(pmz)], [str(ad)])[0])
        if math.isfinite(nm) and nm > 0.0:
            m0_by_mid[mid] = nm

    ext_cands_by_mid: Dict[str, List[str]] = {}
    uniq_ext_smis: set[str] = set()
    for mid in active_mids:
        if lib_max_by_mid.get(mid, 0.0) >= dmax_gate:
            continue
        top = reordered_by_mid.get(mid, [])
        m0 = m0_by_mid.get(mid)
        if not top or m0 is None:
            continue
        cands_raw: List[str] = []
        if len(pcl_mass) > 0:
            m_pcl = (np.abs(pcl_mass - m0) / m0 * 1e6) <= ppm_tol
            cands_raw.extend(pcl_smi[m_pcl].tolist())
        if len(np_ext_mass) > 0:
            m_np = (np.abs(np_ext_mass - m0) / m0 * 1e6) <= ppm_tol
            cands_raw.extend(np_ext_smi[m_np].tolist())
        if not cands_raw:
            continue

        base_keys = {_canonical_key14(s) for s in all_cands_by_mid.get(mid, top)}
        base_keys.discard("")
        seen_ek = set()
        kept_ext: List[str] = []
        for s in dict.fromkeys(cands_raw):
            ek = _canonical_key14(s)
            if ek and ek not in base_keys and ek not in seen_ek:
                seen_ek.add(ek)
                kept_ext.append(s)
                uniq_ext_smis.add(s)
        if kept_ext:
            ext_cands_by_mid[mid] = kept_ext

    if not ext_cands_by_mid:
        info.update(ok=True, eligible_ext_mols=0, seconds=round(time.time() - t0, 2))
        return out_by_mid, info

    # Compute 10226-bit and 6930-bit FPs and neural embeddings ONCE for unique external SMILES
    ext_smis_sorted = sorted(uniq_ext_smis)
    nb10 = len(fp_bits_10k)
    ext_fp10 = np.zeros((len(ext_smis_sorted), nb10), dtype=np.float32)
    ext_ok10 = np.zeros(len(ext_smis_sorted), dtype=bool)
    for i, s in enumerate(ext_smis_sorted):
        rf = chem_mod.raw_fingerprint(s)
        if rf is not None:
            ext_fp10[i] = rf[fp_bits_10k].astype(np.float32)
            ext_ok10[i] = True
    ext_fp10_idx = {s: i for i, s in enumerate(ext_smis_sorted)}

    s2m_model = s2m_ctx.get("model")
    s2m_mol_embs: Dict[str, np.ndarray] = s2m_ctx.get("mol_embs", {})
    c3_model = c3_ctx.get("model")
    c3_mol_embs: Dict[str, np.ndarray] = c3_ctx.get("mol_embs", {})
    bits_6930 = c3_ctx.get("bits_6930")
    fp6930_cache = c3_ctx.get("fp6930_cache", {})

    with torch.inference_mode():
        if s2m_model is not None and len(ext_smis_sorted) > 0:
            embs = []
            for st in range(0, len(ext_smis_sorted), 2048):
                Ft = torch.as_tensor(ext_fp10[st : st + 2048], device=device, dtype=torch.float32)
                embs.append(s2m_model.encode_molecules(Ft).float().cpu().numpy())
            for s, ok, e in zip(ext_smis_sorted, ext_ok10, np.concatenate(embs, axis=0)):
                if ok:
                    s2m_mol_embs[s] = e
        if c3_model is not None and bits_6930 is not None and len(ext_smis_sorted) > 0:
            ext_fp6930, _, fp6930_cache = compute_fp6930_for_smiles(ext_smis_sorted, bits_6930, fp6930_cache)
            embs = []
            for st in range(0, len(ext_smis_sorted), 512):
                tfp = torch.from_numpy(ext_fp6930[st : st + 512].astype(np.float32)).to(device)
                embs.append(c3_model.encode_molecule(tfp).float().cpu().numpy())
            for s, e in zip(ext_smis_sorted, np.concatenate(embs, axis=0)):
                c3_mol_embs[s] = e

    # Free GPU encoders cleanly
    if s2m_model is not None:
        s2m_ctx["model"] = None
    if c3_model is not None:
        c3_ctx["model"] = None
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()

    n_rescued = n_promoted = 0
    n_inserted = 0
    ed_s2m = int(s2m_ctx.get("embed_dim", 256))
    for mid, ext_smis in ext_cands_by_mid.items():
        base_orig = all_cands_by_mid[mid][:25]
        reordered = out_by_mid[mid]
        K_base = len(reordered)
        if mid not in d2_query_logits or mid not in s2m_ctx.get('q_fp', {}) or mid not in c3_ctx.get('q_z', {}):
            continue

        # Map reordered SMILES back to original top25 indices so cached base scores align!
        orig_pos = {s: j for j, s in enumerate(base_orig)}
        ord_idx = [orig_pos[s] for s in reordered]

        # Drop unscorable external candidates before joint normalization.
        ext_smis = [s for s in ext_smis if ext_ok10[ext_fp10_idx[s]] and s in s2m_mol_embs and s in c3_mol_embs]
        if not ext_smis:
            continue
        K_ext = len(ext_smis)
        e_idxs = [ext_fp10_idx[s] for s in ext_smis]
        F10_ext = ext_fp10[e_idxs].astype(np.float64)
        ok_ext = ext_ok10[e_idxs]
        fsum_ext = F10_ext.sum(axis=1)

        # 1. D2 channel
        if mid in d2_tan_raw and mid in d2_cos_raw:
            z64 = np.asarray(d2_query_logits[mid], dtype=np.float64)
            if z64.shape != (nb10,) or not np.isfinite(z64).all():
                raise ValueError('Expected a single finite combined DreamsFP query vector')
            p = 1.0 / (1.0 + np.exp(-np.clip(z64, -20.0, 20.0)))
            p2 = float((p * p).sum())
            fdot_e = F10_ext @ p
            tan_e = np.where(ok_ext, fdot_e / np.maximum(1e-9, fsum_ext + p2 - fdot_e), np.nan)
            cos_e = np.where(ok_ext, (F10_ext @ z64) / np.sqrt(np.maximum(1.0, fsum_ext)), np.nan)
            tan_all = np.concatenate([d2_tan_raw[mid][ord_idx], tan_e])
            cos_all = np.concatenate([d2_cos_raw[mid][ord_idx], cos_e])
            s_d2 = _z_vec(0.5 * _z_vec(tan_all) + 0.5 * _z_vec(cos_all))
        else:
            s_d2 = np.zeros(K_base + K_ext, dtype=np.float64)

        # 2. Spec2Mol-NP channel
        q_fp_s2m = s2m_ctx.get("q_fp", {}).get(mid)
        q_z_s2m = s2m_ctx.get("q_z", {}).get(mid)
        if q_fp_s2m is not None and q_z_s2m is not None and mid in s2m_fp_by_mid:
            sfp_e = np.where(ok_ext, F10_ext @ q_fp_s2m, np.nan)
            cand_e = np.stack([s2m_mol_embs.get(s, np.zeros(ed_s2m, dtype=np.float32)) for s in ext_smis], axis=0).astype(np.float64)
            sct_e = np.where(ok_ext, cand_e @ q_z_s2m, np.nan)
            sfp_all = np.concatenate([s2m_fp_by_mid[mid][ord_idx], sfp_e])
            sct_all = np.concatenate([s2m_ct_by_mid[mid][ord_idx], sct_e])
            s_s2m = _z_vec(0.5 * _z_vec(sfp_all) + 0.5 * _z_vec(sct_all))
        else:
            s_s2m = np.zeros(K_base + K_ext, dtype=np.float64)

        # 3. Class3DualContrastNet channel
        q_z_c3 = c3_ctx.get("q_z", {}).get(mid)
        q_fp_c3 = c3_ctx.get("q_fp", {}).get(mid)
        if q_z_c3 is not None and q_fp_c3 is not None and bits_6930 is not None and mid in c3_cos_by_mid:
            ef69, enorms, fp6930_cache = compute_fp6930_for_smiles(ext_smis, bits_6930, fp6930_cache)
            cand_c3 = np.stack([c3_mol_embs[s] for s in ext_smis], axis=0).astype(np.float64)
            c3c_e = cand_c3 @ q_z_c3
            c3f_e = (ef69.astype(np.float64) @ q_fp_c3) / enorms
            c3c_all = np.concatenate([c3_cos_by_mid[mid][ord_idx], c3c_e])
            c3f_all = np.concatenate([c3_fp_by_mid[mid][ord_idx], c3f_e])
            s_c3 = _z_vec(0.65 * _z_vec(c3c_all) + 0.35 * _z_vec(c3f_all))
        else:
            s_c3 = np.zeros(K_base + K_ext, dtype=np.float64)

        channels = np.stack([s_d2, s_s2m, s_c3])
        if evidence is not None:
            evidence[mid] = (reordered, ext_smis, channels)
        result, count, promoted = _insert_candidates(reordered, ext_smis, channels, protect_k,
                                                     margin_thr, max_add, unlock, mid in locked_mids, strict_only)
        if count:
            out_by_mid[mid] = result
            n_rescued += 1
            n_inserted += count
            n_promoted += int(promoted)

    info.update(
        ok=True,
        eligible_ext_mols=len(ext_cands_by_mid),
        uniq_ext_smis=len(ext_smis_sorted),
        rescued_mols=n_rescued,
        inserted_cands=n_inserted,
        external_leaders=n_promoted,
        seconds=round(time.time() - t0, 2),
    )
    return out_by_mid, info
