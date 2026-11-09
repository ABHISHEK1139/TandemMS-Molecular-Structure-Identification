"""S2 spectrum-candidate scorer: high-resolution peak transformer + count-fingerprint molecule encoder.

Shared by training (scripts/s2_train.py) and offline Kaggle inference. Inputs are plain numpy so the
module has no dependency on the training data layout.
"""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

TEST_ADDUCTS = ['[M+H]+', '[M+NH4]+', '[M-H2O+H]+', '[M-2H2O+H]+', '[M+Na]+', '[M+K]+',
                '[M-H]-', '[M-H2O-H]-', '[M+CH2O2-H]-', '[M+Cl]-']
ADDUCT_ID = {a: i + 1 for i, a in enumerate(TEST_ADDUCTS)}
ECFP_BITS = 4096
FCFP_BITS = 1024
FP_DIM = ECFP_BITS + FCFP_BITS
K_PEAKS = 128


def fourier_periods(n, lo, hi):
    return torch.logspace(math.log10(lo), math.log10(hi), n)


class S2Model(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        d = cfg['width']
        nf = cfg['n_freq']
        self.register_buffer('omega', 2 * math.pi / fourier_periods(nf, cfg['period_lo'], cfg['period_hi']))
        self.peak_in = nn.Linear(4 + 4 * nf, d)
        self.meta_in = nn.Sequential(nn.Linear(5 + 2 * nf, d), nn.GELU(), nn.Linear(d, d))
        self.adduct = nn.Embedding(len(TEST_ADDUCTS) + 1, d)
        self.inst = nn.Embedding(6, d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        layer = nn.TransformerEncoderLayer(d, cfg['heads'], 4 * d, cfg['dropout'], batch_first=True, norm_first=True,
                                           activation='gelu')
        self.encoder = nn.TransformerEncoder(layer, cfg['layers'], enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.spec_proj = nn.Linear(d, cfg['emb'])
        self.fp_head = nn.Linear(d, FP_DIM)
        h = cfg['mol_hidden']
        self.mol = nn.Sequential(nn.Linear(FP_DIM, h), nn.GELU(), nn.Dropout(cfg['dropout']),
                                 nn.Linear(h, h // 2), nn.GELU(), nn.Linear(h // 2, cfg['emb']))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))

    def _four(self, x):
        a = x[..., None] * self.omega
        return torch.cat([a.sin(), a.cos()], -1)

    def encode_spectra(self, mz, inten, n_peaks, prec, meta, adduct, inst):
        """mz/inten [B,K] (zero padded), n_peaks [B], prec [B], meta [B,5], adduct/inst [B] long."""
        loss = (prec[:, None] - mz).clamp(min=0)
        feats = torch.cat([
            (mz / 1000)[..., None], (loss / 1000)[..., None],
            inten.clamp(min=0).sqrt()[..., None], (torch.log1p(100 * inten.clamp(min=0)) / math.log(101))[..., None],
            self._four(mz), self._four(loss)], -1)
        tok = self.peak_in(feats)
        c = self.cls.expand(len(mz), -1, -1) + (self.meta_in(torch.cat([meta, self._four(prec)], -1))
                                                + self.adduct(adduct) + self.inst(inst))[:, None]
        tok = torch.cat([c, tok], 1)
        mask = torch.arange(mz.shape[1] + 1, device=mz.device)[None] > n_peaks[:, None]
        h = self.norm(self.encoder(tok, src_key_padding_mask=mask)[:, 0])
        return F.normalize(self.spec_proj(h), dim=-1), self.fp_head(h)

    def encode_molecules(self, x):
        return F.normalize(self.mol(x), dim=-1)


def default_cfg(**kw):
    cfg = dict(width=256, heads=8, layers=6, dropout=0.1, emb=256, n_freq=32, period_lo=0.01, period_hi=2000.0,
               mol_hidden=1024)
    cfg.update(kw)
    return cfg


def spectrum_arrays(mzs, intens, precursor):
    """Test-style preprocessing: drop invalid / above precursor+2 Da, keep top-K by intensity, mz-sorted."""
    mz = np.asarray(mzs, dtype=np.float64).reshape(-1)
    it = np.asarray(intens, dtype=np.float64).reshape(-1)
    keep = np.isfinite(mz) & np.isfinite(it) & (mz > 0) & (it > 0) & (mz <= float(precursor) + 2.0)
    mz, it = mz[keep], it[keep]
    if len(mz) > K_PEAKS:
        sel = np.argpartition(-it, K_PEAKS - 1)[:K_PEAKS]
        mz, it = mz[sel], it[sel]
    o = np.argsort(mz, kind='stable')
    mz, it = mz[o], it[o]
    if len(mz):
        it = it / it.max()
    out = np.zeros((K_PEAKS, 2), np.float32)
    out[:len(mz), 0] = mz
    out[:len(mz), 1] = it
    return out, len(mz)


def meta_vector(precursor, ce_list, polarity):
    ce = np.asarray([c for c in (ce_list if ce_list is not None else []) if c is not None and np.isfinite(c)],
                    dtype=np.float64)
    ev = float(ce.mean()) if len(ce) else 0.0
    return np.array([float(precursor) / 1000, min(max(ev, 0), 300) / 100, float(len(ce) > 0), min(len(ce), 8) / 4,
                     float(polarity)], np.float32)


_FP_GEN = {}


def mol_features(smiles):
    """Dense log1p count features (Morgan r3 4096 + FCFP r2 1024); None if unparsable."""
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator
    if not _FP_GEN:
        _FP_GEN['e'] = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=ECFP_BITS)
        _FP_GEN['f'] = rdFingerprintGenerator.GetMorganGenerator(
            radius=2, fpSize=FCFP_BITS, atomInvariantsGenerator=rdFingerprintGenerator.GetMorganFeatureAtomInvGen())
    m = Chem.MolFromSmiles(str(smiles))
    if m is None:
        return None
    v = np.zeros(FP_DIM, np.float32)
    for k, c in _FP_GEN['e'].GetCountFingerprint(m).GetNonzeroElements().items():
        v[k] = c
    for k, c in _FP_GEN['f'].GetCountFingerprint(m).GetNonzeroElements().items():
        v[ECFP_BITS + k] = c
    return np.log1p(np.minimum(v, 255))
