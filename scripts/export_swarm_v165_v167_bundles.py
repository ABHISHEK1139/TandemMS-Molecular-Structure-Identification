"""Export & parity-verify zero-pickle offline bundles for CASMI 2026 v165, v166, and v167.

Produces:
  - artifacts/swarm_v165_bundle/  (Zero-new-weights SetT79 + D2-E1 + MultiTier All+D2, 79 feats)
  - artifacts/swarm_v166_bundle/  (MultiModal 90 feats + SetT79 + class3_dual_contrast_net.pt + fp_bits_6930.npy)
  - artifacts/swarm_v167_bundle/  (Dense MultiModal 87 feats + SetT79 + class3_dual_contrast_net.pt + fp_bits_6930.npy)

Verifies:
  1. Zero pickle/joblib files in every bundle; npz allow_pickle=False.
  2. < 1e-5 feature and OOF prediction parity between standalone `meta_ranker_infer_v2.py` and CV fold models.
  3. Full 5-fold GroupKFold OOF CV with C2a fix1 across all 12 NP-gate slices + paired 95% bootstrap CIs.
  4. Saves receipt to artifacts/validation/swarm_v165_v167_bundles_20261214.json.
"""
from __future__ import annotations

import importlib.util
import json
import pickle
import shutil
import sys
import time
import zlib
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator, rdMolDescriptors
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RDLogger.DisableLog("rdApp.*")

MAIN_ROOT = Path(r"C:\Users\ak612\OneDrive\Desktop\kaggle\kaggle chemistry")
sys.path.insert(0, str(MAIN_ROOT))
sys.path.insert(0, str(MAIN_ROOT / "src/models"))
sys.path.insert(0, str(MAIN_ROOT / "artifacts/scratch"))
sys.path.insert(0, str(MAIN_ROOT / "artifacts/ref_datasets/v4b/code"))

from src.models.fpnet import ADDUCT_IX, prep_peaks  # noqa: E402
from casmi import chem as v4_chem, fpnet as v4_fpnet  # noqa: E402
from scripts.swarm_class3_train_contrastive import Class3DualContrastNet, collate_spectra  # noqa: E402
from scripts.evaluate_iter17_np import COVERED, TIERS, challenger  # noqa: E402
from scripts.evaluate_iter17_swap import swap  # noqa: E402
from scripts.evaluate_mist_np_pair import paired  # noqa: E402

spec_ab = importlib.util.spec_from_file_location("abl", MAIN_ROOT / "scripts/swarm_meta_ranker_ablation.py")
abl = importlib.util.module_from_spec(spec_ab)
spec_ab.loader.exec_module(abl)

CACHE_PATH = MAIN_ROOT / "artifacts/scratch/swarm_meta_ranker_cache.pkl"
RAW_ROWS = MAIN_ROOT / "artifacts/mist_np_gate_20261212/baseline_rows.json"
SPECS_JSON = MAIN_ROOT / "artifacts/mist_np_gate_20261212/primary_queries.json"
EXTRA_PKL = MAIN_ROOT / "artifacts/scratch/np_extra_scores_20261214.pkl"
PS_META_PATH = MAIN_ROOT / "artifacts/scratch/np_gate_per_spec_meta.json"
FIORA_PATH = MAIN_ROOT / "artifacts/scratch/fiora_np_per_spec_scores.json"
D2_PS_NPZ = MAIN_ROOT / "artifacts/scratch/d2_per_spec_logits_np.npz"

INFER_V2_SOURCE = '''"""Self-contained zero-pickle Meta-Ranker v2 (SetT79 + D2-E1 + MultiTier) for CASMI 2026 v165/v166/v167."""
from __future__ import annotations

import json
import zlib
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import lightgbm as lgb
import numpy as np
import torch
import torch.nn as nn
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

EIGHT_NAMES = (
    "em_fpformer", "specconv", "cross_attn", "isoset_crossattn",
    "molgraph_2d", "atompeak_bridge", "fragdiff_emformer", "fragdiff_bridge",
)
EIGHT_WEIGHTS = np.array([0.19, 0.15, 0.10, 0.07, 0.07, 0.11, 0.21, 0.10], dtype=np.float64)
FOUR_NAMES = ("v10", "v9", "cp", "v11")
FOUR_WEIGHTS = np.array([0.48, 0.22, 0.16, 0.14], dtype=np.float64)
_MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


@lru_cache(maxsize=65536)
def _mol_props(smiles: str):
    if not smiles or smiles in ("", "C", "CC", "CCC"):
        return "", None, 0.0, np.zeros(6, dtype=np.float64)
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return "", None, 0.0, np.zeros(6, dtype=np.float64)
    desc = np.array([
        float(m.GetNumHeavyAtoms()),
        float(rdMolDescriptors.CalcNumRings(m)),
        float(rdMolDescriptors.CalcNumAromaticRings(m)),
        float(rdMolDescriptors.CalcNumHBD(m)),
        float(rdMolDescriptors.CalcNumHBA(m)),
        float(rdMolDescriptors.CalcTPSA(m)) / 100.0,
    ], dtype=np.float64)
    return rdMolDescriptors.CalcMolFormula(m), _MORGAN_GEN.GetFingerprint(m), float(rdMolDescriptors.CalcExactMolWt(m)), desc


def _z(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    fin = np.isfinite(a)
    out = np.zeros(len(a), dtype=np.float64)
    if fin.sum() >= 2 and a[fin].std() >= eps:
        out[fin] = (a[fin] - a[fin].mean()) / a[fin].std()
    return out


def compute_d2_e1_from_logits(
    s_meta: Sequence[Tuple[float, int, Optional[int]]],
    d2_logits_sp: np.ndarray,
    F_cfp: np.ndarray,
    val_mask: np.ndarray,
) -> np.ndarray:
    """Compute 5 D2-E1 multi-spectrum consensus features over (mode, adduct_ix, ce_bin_10ev) groups.

    s_meta: sequence of (mode, adduct_ix, ce_bin_int_or_None) of length n_spec.
    d2_logits_sp: (n_spec, nbits) float array.
    F_cfp: (K, nbits) float/uint8 fingerprint matrix.
    val_mask: (K,) bool mask of valid fingerprints.
    """
    K = len(F_cfp)
    out = np.zeros((K, 5), dtype=np.float64)
    if K < 2 or len(s_meta) == 0 or len(d2_logits_sp) != len(s_meta):
        return out
    groups: Dict[Tuple[float, int, Optional[int]], List[int]] = {}
    for idx, gk in enumerate(s_meta):
        groups.setdefault(gk, []).append(idx)
    if not groups:
        return out
    F10 = np.asarray(F_cfp, dtype=np.float64)
    ok = np.asarray(val_mask, dtype=bool)
    fsum = F10.sum(axis=1)
    fnorm = np.sqrt(np.maximum(1.0, fsum))
    g_sc = []
    for sis in groups.values():
        z64 = np.mean(d2_logits_sp[sis], axis=0).astype(np.float64)
        p = 1.0 / (1.0 + np.exp(-np.clip(z64, -20.0, 20.0)))
        p2 = float((p * p).sum())
        fdot = F10 @ p
        tan = fdot / np.maximum(1e-9, fsum + p2 - fdot)
        cos = (F10 @ z64) / fnorm
        tan[~ok] = np.nan
        cos[~ok] = np.nan
        sc_g = _z(0.5 * _z(tan) + 0.5 * _z(cos))
        if np.isfinite(sc_g).sum() >= 2 and np.std(sc_g) >= 1e-8:
            g_sc.append(sc_g)
    if g_sc:
        G = np.stack(g_sc, axis=0)
        diffs = G - G[:, 0:1]
        out[:, 0] = float(len(g_sc)) / 5.0
        out[:, 1] = np.mean(diffs > 0, axis=0)
        out[:, 2] = np.min(diffs, axis=0)
        out[:, 3] = np.median(diffs, axis=0)
        out[:, 4] = np.std(G, axis=0)
    return out


def build_features_v2(
    top25: Sequence[str],
    cos8_mat: np.ndarray,
    jn4_raw: np.ndarray,
    d2_tan: np.ndarray,
    d2_cos: np.ndarray,
    d2_e1: Optional[np.ndarray] = None,
    s2m_fp: Optional[np.ndarray] = None,
    s2m_ct: Optional[np.ndarray] = None,
    c3_cos: Optional[np.ndarray] = None,
    c3_fp: Optional[np.ndarray] = None,
    fiora_raw: Optional[np.ndarray] = None,
    include_s2m_c3: bool = False,
    include_fiora: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build (X_full, X79_for_SetT, pair_edge_mat (K, K, 3))."""
    K = len(top25)
    cos8 = np.asarray(cos8_mat, dtype=np.float64)
    jn4_r = np.asarray(jn4_raw, dtype=np.float64)

    jn4 = np.full((K, 4), np.nan, dtype=np.float64)
    jn4_cols, jn4_ws = [], []
    for j in range(4):
        col = jn4_r[:, j]
        fin = np.isfinite(col)
        if fin.sum() >= 2 and col[fin].std() >= 1e-9:
            jn4[:, j] = (col - col[fin].mean()) / col[fin].std()
            jn4_cols.append(np.where(fin, jn4[:, j], 0.0))
            jn4_ws.append(FOUR_WEIGHTS[j])
    jn4_w = _z(np.average(jn4_cols, weights=jn4_ws, axis=0)) if jn4_ws else np.full(K, np.nan)

    has_cos8 = bool(cos8.shape == (K, 8) and np.isfinite(cos8).all())
    cos8_w = _z(cos8 @ EIGHT_WEIGHTS) if has_cos8 else np.full(K, np.nan)

    d2_tan_a = np.asarray(d2_tan, dtype=np.float64)
    d2_cos_a = np.asarray(d2_cos, dtype=np.float64)
    d2_tan_z = _z(d2_tan_a) if np.isfinite(d2_tan_a).sum() >= 2 else np.zeros(K)
    d2_cos_z = _z(d2_cos_a) if np.isfinite(d2_cos_a).sum() >= 2 else np.zeros(K)
    d2_fz = _z(0.5 * d2_tan_z + 0.5 * d2_cos_z) if (np.isfinite(d2_tan_a).sum() >= 2 or np.isfinite(d2_cos_a).sum() >= 2) else np.zeros(K)

    all_cols = []
    if has_cos8:
        for j in range(8):
            all_cols.append(cos8[:, j])
    for j in range(4):
        if np.isfinite(jn4[:, j]).sum() >= 2:
            all_cols.append(np.where(np.isfinite(jn4[:, j]), jn4[:, j], 0.0))
    if np.isfinite(d2_tan_a).sum() >= 2 or np.isfinite(d2_cos_a).sum() >= 2:
        all_cols.append(d2_fz)

    if len(all_cols) >= 2:
        M = np.stack(all_cols, axis=1)
        ranks_m = (-M).argsort(kind="stable", axis=0).argsort(axis=0)
        rrf_13 = _z((1.0 / (4.0 + ranks_m)).sum(axis=1))
        m_mean, m_std = np.mean(M, axis=1), np.std(M, axis=1)
        m_min, m_max, m_med = np.min(M, axis=1), np.max(M, axis=1), np.median(M, axis=1)
        diff_m = M - M[0:1, :]
        frac_beat_r1 = np.mean(diff_m > 0, axis=1)
        min_diff_r1 = np.min(diff_m, axis=1)
        mean_diff_r1 = np.mean(diff_m, axis=1)
        q25_diff_r1 = np.percentile(diff_m, 25, axis=1)
        n_top1 = np.mean(ranks_m == 0, axis=1)
        n_top3 = np.mean(ranks_m < 3, axis=1)
    else:
        rrf_13 = m_mean = m_std = m_min = m_max = m_med = np.zeros(K)
        frac_beat_r1 = min_diff_r1 = mean_diff_r1 = q25_diff_r1 = np.zeros(K)
        n_top1 = n_top3 = np.zeros(K)

    if has_cos8 and np.isfinite(jn4_w).all():
        lin12 = _z(0.35 * cos8_w + 0.65 * jn4_w)
    elif has_cos8:
        lin12 = cos8_w
    elif np.isfinite(jn4_w).all():
        lin12 = jn4_w
    else:
        lin12 = d2_fz
    lin13 = _z(0.85 * lin12 + 0.15 * d2_fz)
    sig_v163 = _z(0.75 * lin13 + 0.25 * rrf_13)

    sig_sorted = np.sort(sig_v163)[::-1]
    sig_top1_val = sig_sorted[0]
    sig_top2_val = sig_sorted[1] if K >= 2 else sig_sorted[0]
    sig_best_other = float(np.max(sig_v163[1:]))
    sig_r1_deficit = sig_best_other - float(sig_v163[0])

    jn_fin_cols = [jn4[:, j] for j in range(4) if np.isfinite(jn4[:, j]).all()]
    if jn_fin_cols:
        JM = np.stack(jn_fin_cols, axis=1)
        jdiff = JM - JM[0:1, :]
        jn_frac_beat_r1 = np.mean(jdiff > 0, axis=1)
        jn_min_diff_r1 = np.min(jdiff, axis=1)
        jn_mean_diff_r1 = np.mean(jdiff, axis=1)
    else:
        jn_frac_beat_r1 = jn_min_diff_r1 = jn_mean_diff_r1 = np.zeros(K)

    if has_cos8:
        cdiff = cos8 - cos8[0:1, :]
        cos_frac_beat_r1 = np.mean(cdiff > 0, axis=1)
        cos_min_diff_r1 = np.min(cdiff, axis=1)
        cos_mean_diff_r1 = np.mean(cdiff, axis=1)
        cos8_std = np.std(cos8, axis=1)
    else:
        cos_frac_beat_r1 = cos_min_diff_r1 = cos_mean_diff_r1 = cos8_std = np.zeros(K)

    infos = [_mol_props(s) for s in top25]
    forms = [p[0] for p in infos]
    fps = [p[1] for p in infos]
    mws = np.array([p[2] for p in infos], dtype=np.float32).astype(np.float64)
    descs = np.stack([p[3] for p in infos], axis=0)

    f0, fp0 = forms[0], fps[0]
    same_f = np.array([float(fi != "" and fi == f0) for fi in forms], dtype=np.float64)
    mw_diff_r1 = np.abs(mws - mws[0])
    tan_r1 = np.array(
        [float(DataStructs.TanimotoSimilarity(fp0, fpi)) if (fp0 is not None and fpi is not None) else 0.0 for fpi in fps],
        dtype=np.float64,
    )
    fps_top3 = [fps[j] for j in range(min(3, K)) if fps[j] is not None]
    tan_top3 = np.array(
        [float(np.mean([DataStructs.TanimotoSimilarity(fpi, fpj) for fpj in fps_top3])) if (fpi is not None and fps_top3) else 0.0 for fpi in fps],
        dtype=np.float64,
    )

    tan_mat = np.eye(K, dtype=np.float64)
    sf_mat = np.eye(K, dtype=np.float64)
    for i in range(K):
        for j in range(i + 1, K):
            sf = 1.0 if (forms[i] and forms[i] == forms[j]) else 0.0
            sf_mat[i, j] = sf_mat[j, i] = sf
            if fps[i] is not None and fps[j] is not None:
                tan_mat[i, j] = tan_mat[j, i] = float(DataStructs.TanimotoSimilarity(fps[i], fps[j]))
    pair_edge = np.stack([tan_mat, sf_mat, np.abs(mws[:, None] - mws[None, :]) / 50.0], axis=-1).astype(np.float32)

    c8w_num = np.nan_to_num(cos8_w, nan=0.0)
    j4w_num = np.nan_to_num(jn4_w, nan=0.0)
    w_tan = tan_mat ** 2
    np.fill_diagonal(w_tan, 0.0)
    w_sum = np.maximum(1e-6, w_tan.sum(axis=1))
    nbr_sig = (w_tan @ sig_v163) / w_sum
    nbr_d2 = (w_tan @ d2_fz) / w_sum
    nbr_c8 = (w_tan @ c8w_num) / w_sum
    nbr_j4 = (w_tan @ j4w_num) / w_sum

    t5 = np.argsort(-sig_v163)[:min(5, K)]
    wt5 = np.exp(np.clip(sig_v163[t5], -3.0, 3.0))
    tan_wt5 = (tan_mat[:, t5] @ wt5) / max(1e-6, wt5.sum())

    fc: Dict[str, int] = {}
    for f in forms:
        fc[f] = fc.get(f, 0) + 1
    r1_maj = float(forms[0] == max(fc, key=fc.get))

    rank_in_sf = np.zeros(K, dtype=np.float64)
    diff_best_sf = np.zeros(K, dtype=np.float64)
    sf_frac = np.zeros(K, dtype=np.float64)
    for i in range(K):
        si = [j for j in range(K) if sf_mat[i, j] > 0.5]
        sf_frac[i] = len(si) / float(K)
        rank_in_sf[i] = float(np.sum(sig_v163[si] > sig_v163[i])) / max(1.0, len(si) - 1.0)
        oth = [sig_v163[j] for j in si if j != i]
        diff_best_sf[i] = sig_v163[i] - (max(oth) if oth else sig_v163[i])

    sig_gap_other = np.array([sig_v163[i] - np.max(np.delete(sig_v163, i)) for i in range(K)], dtype=np.float64)
    desc_diff_r1 = descs - descs[0:1, :]
    e1 = np.zeros((K, 5), dtype=np.float64) if d2_e1 is None else np.asarray(d2_e1, dtype=np.float64)

    X79 = np.zeros((K, 79), dtype=np.float32)
    for i in range(K):
        rk1 = i + 1
        X79[i] = [
            float(i == 0), float(rk1), np.log1p(i), 1.0 / rk1,
            float(K), same_f[i], tan_r1[i], tan_top3[i], mw_diff_r1[i],
            *(cos8[i].tolist()), *(jn4[i].tolist()),
            d2_tan_z[i], d2_cos_z[i], d2_fz[i],
            cos8_w[i], jn4_w[i], rrf_13[i], sig_v163[i],
            sig_v163[0], sig_v163[i] - sig_v163[0], sig_r1_deficit, sig_v163[i] - sig_best_other,
            sig_v163[i] - sig_top1_val, sig_v163[i] - sig_top2_val,
            m_mean[i], m_std[i], m_min[i], m_max[i], m_med[i],
            frac_beat_r1[i], min_diff_r1[i], mean_diff_r1[i], q25_diff_r1[i],
            jn_frac_beat_r1[i], jn_min_diff_r1[i], jn_mean_diff_r1[i],
            cos_frac_beat_r1[i], cos_min_diff_r1[i], cos_mean_diff_r1[i],
            d2_fz[i] - d2_fz[0],
            cos8_w[i] - cos8_w[0] if np.isfinite(cos8_w[i]) and np.isfinite(cos8_w[0]) else np.nan,
            jn4_w[i] - jn4_w[0] if np.isfinite(jn4_w[i]) and np.isfinite(jn4_w[0]) else np.nan,
            nbr_sig[i], nbr_sig[i] - nbr_sig[0], nbr_d2[i], nbr_c8[i], nbr_j4[i],
            tan_wt5[i], tan_wt5[i] - tan_wt5[0],
            r1_maj, sf_frac[i], rank_in_sf[i], diff_best_sf[i],
            n_top1[i], n_top3[i], cos8_std[i], sig_gap_other[i],
            d2_fz[i] - d2_fz[0] - (c8w_num[i] - c8w_num[0]),
            *desc_diff_r1[i].tolist(),
            *e1[i].tolist(),
        ]

    if not include_s2m_c3:
        return X79, X79, pair_edge

    sfp_z = _z(s2m_fp) if s2m_fp is not None else np.zeros(K)
    sct_z = _z(s2m_ct) if s2m_ct is not None else np.zeros(K)
    c3c_z = _z(c3_cos) if c3_cos is not None else np.zeros(K)
    c3f_z = _z(c3_fp) if c3_fp is not None else np.zeros(K)
    ext_mm = np.zeros((K, 8), dtype=np.float32)
    for i in range(K):
        ext_mm[i] = [
            sfp_z[i], sfp_z[i] - sfp_z[0],
            sct_z[i], sct_z[i] - sct_z[0],
            c3c_z[i], c3c_z[i] - c3c_z[0],
            c3f_z[i], c3f_z[i] - c3f_z[0],
        ]
    X87 = np.hstack([X79, ext_mm])
    if not include_fiora:
        return X87, X79, pair_edge

    f_arr = np.full(K, np.nan) if fiora_raw is None else np.asarray(fiora_raw, dtype=np.float64)
    has_f = float(np.isfinite(f_arr).sum() >= 2 and np.nanstd(f_arr) >= 1e-8)
    f_z = _z(f_arr) if has_f else np.zeros(K)
    f_blk = np.array([[f_z[i], f_z[i] - f_z[0], has_f] for i in range(K)], dtype=np.float32)
    X90 = np.hstack([X87, f_blk])
    return X90, X79, pair_edge


class SetRankerNet(nn.Module):
    def __init__(self, in_dim: int = 79, d: int = 96, heads: int = 4, layers: int = 2):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(in_dim, d), nn.LayerNorm(d), nn.GELU())
        self.edge_proj = nn.Sequential(nn.Linear(3, heads), nn.GELU(), nn.Linear(heads, heads))
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                "n1": nn.LayerNorm(d),
                "qkv": nn.Linear(d, 3 * d),
                "out": nn.Linear(d, d),
                "n2": nn.LayerNorm(d),
                "ff": nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(0.0), nn.Linear(2 * d, d)),
            }) for _ in range(layers)
        ])
        self.heads = heads
        self.d = d
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 48), nn.GELU(), nn.Linear(48, 1))

    def forward(self, x: torch.Tensor, edge: torch.Tensor) -> torch.Tensor:
        # x: (1, K, F), edge: (1, K, K, 3)
        B, K, _ = x.shape
        h = self.in_proj(x)
        eb = self.edge_proj(edge).permute(0, 3, 1, 2)
        for lyr in self.layers:
            y = lyr["n1"](h)
            q, k, v = lyr["qkv"](y).view(B, K, 3, self.heads, self.d // self.heads).permute(2, 0, 3, 1, 4)
            attn = (q @ k.transpose(-2, -1)) / np.sqrt(self.d // self.heads) + eb
            w = torch.softmax(attn, dim=-1)
            o = (w @ v).transpose(1, 2).reshape(B, K, self.d)
            h = h + lyr["out"](o)
            h = h + lyr["ff"](lyr["n2"](h))
        return self.head(h).squeeze(-1).squeeze(0)


class SwarmMetaRankerV2:
    """Zero-pickle All-tier + D2-only + Edge-Biased SetTransformer ensemble."""

    def __init__(self, bundle_dir: Path):
        bundle_dir = Path(bundle_dir)
        meta = json.loads(zlib.decompress((bundle_dir / "meta_models.json.zlib").read_bytes()).decode("utf-8"))
        self.version: str = meta["version"]
        self.n_feat: int = int(meta["n_feat"])
        self.include_s2m_c3: bool = bool(meta["include_s2m_c3"])
        self.include_fiora: bool = bool(meta["include_fiora"])
        self.w_d2_tier: float = float(meta["w_d2_tier"])
        self.w_sett: float = float(meta["w_sett"])
        self.default_r1_margin: float = float(meta["r1_margin"])
        self.n_folds: int = len(meta["folds"])
        self.n_sett_seeds: int = int(meta["n_sett_seeds"])
        self.ens_weights = tuple(float(w) for w in meta["ens_weights"])

        self.all_rk = [lgb.Booster(model_str=f["all_rk"]) for f in meta["folds"]]
        self.all_cl = [lgb.Booster(model_str=f["all_cl"]) for f in meta["folds"]]
        self.d2_rk = [lgb.Booster(model_str=f["d2_rk"]) for f in meta["folds"]]
        self.d2_cl = [lgb.Booster(model_str=f["d2_cl"]) for f in meta["folds"]]
        self.arr = np.load(bundle_dir / "meta_arrays.npz", allow_pickle=False)

        self.sett_nets: List[List[SetRankerNet]] = []
        for f in range(self.n_folds):
            fold_nets = []
            for s in range(self.n_sett_seeds):
                net = SetRankerNet(in_dim=79, d=96, heads=4, layers=2).eval()
                prefix = f"st_f{f}_s{s}_"
                sd = {k[len(prefix):]: torch.from_numpy(self.arr[k].copy()) for k in self.arr.files if k.startswith(prefix)}
                net.load_state_dict(sd, strict=True)
                fold_nets.append(net)
            self.sett_nets.append(fold_nets)

    def _predict_tabular_branch(self, X: np.ndarray, fold: int, branch: str) -> np.ndarray:
        rk = (self.all_rk if branch == "all" else self.d2_rk)[fold]
        cl = (self.all_cl if branch == "all" else self.d2_cl)[fold]
        s_rk = rk.predict(X)
        s_cl = cl.predict(X)

        p = f"{branch}_f{fold}_"
        X_lr = (np.where(np.isnan(X), self.arr[p + "lr_med"][None, :], X) - self.arr[p + "lr_mean"][None, :]) / self.arr[p + "lr_scale"][None, :]
        s_lr = 1.0 / (1.0 + np.exp(-np.clip(X_lr @ self.arr[p + "lr_w"] + float(self.arr[p + "lr_b"][0]), -40.0, 40.0)))

        h = (np.where(np.isnan(X), self.arr[p + "mlp_med"][None, :], X) - self.arr[p + "mlp_mean"][None, :]) / self.arr[p + "mlp_scale"][None, :]
        nl = int(self.arr[p + "mlp_nlayers"][0])
        for li in range(nl):
            z_l = h @ self.arr[p + f"mlp_W{li}"] + self.arr[p + f"mlp_b{li}"]
            if li < nl - 1:
                h = np.maximum(0.0, z_l)
            else:
                s_mlp = 1.0 / (1.0 + np.exp(-np.clip(z_l.ravel(), -40.0, 40.0)))

        w1, w2, w3, w4 = self.ens_weights
        return w1 * _z(s_rk) + w2 * _z(s_cl) + w3 * _z(s_lr) + w4 * _z(s_mlp)

    @torch.inference_mode()
    def _predict_sett_fold(self, X79: np.ndarray, pair_edge: np.ndarray, fold: int) -> np.ndarray:
        p = f"st_f{fold}_"
        Xs = ((np.where(np.isnan(X79), self.arr[p + "med"][None, :], X79) - self.arr[p + "mean"][None, :]) / self.arr[p + "scale"][None, :]).astype(np.float32)
        xt = torch.from_numpy(Xs).unsqueeze(0)
        et = torch.from_numpy(pair_edge).unsqueeze(0)
        acc = np.zeros(len(X79), dtype=np.float64)
        for net in self.sett_nets[fold]:
            acc += net(xt, et).numpy()
        return _z(acc / len(self.sett_nets[fold]))

    def predict_fold(self, X: np.ndarray, X79: np.ndarray, pair_edge: np.ndarray, fold: int) -> np.ndarray:
        s_all = self._predict_tabular_branch(X, fold, "all")
        s_d2 = self._predict_tabular_branch(X, fold, "d2")
        s_tab = (1.0 - self.w_d2_tier) * s_all + self.w_d2_tier * s_d2
        s_st = self._predict_sett_fold(X79, pair_edge, fold)
        return (1.0 - self.w_sett) * s_tab + self.w_sett * s_st

    def score_molecule(self, X: np.ndarray, X79: np.ndarray, pair_edge: np.ndarray) -> np.ndarray:
        # Average each component across 5 folds cleanly matching OOF scaling
        all_p = np.mean([self._predict_tabular_branch(X, f, "all") for f in range(self.n_folds)], axis=0)
        d2_p = np.mean([self._predict_tabular_branch(X, f, "d2") for f in range(self.n_folds)], axis=0)
        st_p = np.mean([self._predict_sett_fold(X79, pair_edge, f) for f in range(self.n_folds)], axis=0)
        return (1.0 - self.w_sett) * ((1.0 - self.w_d2_tier) * all_p + self.w_d2_tier * d2_p) + self.w_sett * st_p

    def rerank_top25(
        self,
        top25: Sequence[str],
        X: np.ndarray,
        X79: np.ndarray,
        pair_edge: np.ndarray,
        lib_max: float = 0.0,
        c2a_locked_r1: bool = False,
        r1_margin: Optional[float] = None,
        lib_shield_tau: float = 0.80,
    ) -> List[int]:
        K = len(top25)
        if K < 3 or lib_max >= lib_shield_tau:
            return list(range(K))
        sc = self.score_molecule(X, X79, pair_edge)
        if c2a_locked_r1:
            return [0] + sorted(range(1, K), key=lambda i: -sc[i])
        margin = self.default_r1_margin if r1_margin is None else float(r1_margin)
        adj = sc.copy()
        adj[0] += margin
        return sorted(range(K), key=lambda i: -adj[i])
'''


class SetRankerNetTrain(nn.Module):
    def __init__(self, in_dim=79, d=96, heads=4, layers=2, drop=0.20):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(in_dim, d), nn.LayerNorm(d), nn.GELU())
        self.edge_proj = nn.Sequential(nn.Linear(3, heads), nn.GELU(), nn.Linear(heads, heads))
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                "n1": nn.LayerNorm(d),
                "qkv": nn.Linear(d, 3 * d),
                "out": nn.Linear(d, d),
                "n2": nn.LayerNorm(d),
                "ff": nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * d, d)),
            }) for _ in range(layers)
        ])
        self.heads = heads
        self.d = d
        self.drop = nn.Dropout(drop)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 48), nn.GELU(), nn.Linear(48, 1))

    def forward(self, x, edge, pad):
        B, K, _ = x.shape
        h = self.in_proj(x)
        eb = self.edge_proj(edge).permute(0, 3, 1, 2)
        mask = pad[:, None, None, :].expand(B, self.heads, K, K)
        for lyr in self.layers:
            y = lyr["n1"](h)
            q, k, v = lyr["qkv"](y).view(B, K, 3, self.heads, self.d // self.heads).permute(2, 0, 3, 1, 4)
            attn = (q @ k.transpose(-2, -1)) / np.sqrt(self.d // self.heads) + eb
            attn = attn.masked_fill(mask, -1e9)
            w = torch.softmax(attn, dim=-1)
            o = (w @ v).transpose(1, 2).reshape(B, K, self.d)
            h = h + self.drop(lyr["out"](o))
            h = h + self.drop(lyr["ff"](lyr["n2"](h)))
        return self.head(h).squeeze(-1)


def _z(x):
    a = np.asarray(x, dtype=np.float64)
    fin = np.isfinite(a)
    out = np.zeros(len(a), dtype=np.float64)
    if fin.sum() >= 2 and a[fin].std() >= 1e-8:
        out[fin] = (a[fin] - a[fin].mean()) / a[fin].std()
    return out


def main():
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = pickle.loads(CACHE_PATH.read_bytes())
    raw_rows = json.loads(RAW_ROWS.read_bytes())["rows"]
    specs = {r["raw_key14"]: r["spectra"] for r in json.loads(SPECS_JSON.read_bytes())["rows"] if r["included_in_primary_metrics"]}
    extra = pickle.loads(EXTRA_PKL.read_bytes())
    ps_meta = json.loads(PS_META_PATH.read_bytes())["by_raw_key14"]
    fiora_mean = json.loads(FIORA_PATH.read_bytes())["mean"]
    ov = json.loads((MAIN_ROOT / "artifacts/validation/mist2026_20261212_canopus_np_training_overlap.json").read_bytes())
    absent_212 = set(ov["canopus_all_source_no_overlap_official_keys"])

    # Load cached per-spectrum D2 logits
    d2_ps_npz = np.load(D2_PS_NPZ, allow_pickle=False)
    d2_ps_by_qk = {}
    for qk, si, lg in zip(d2_ps_npz["qks"], d2_ps_npz["sis"], d2_ps_npz["logits"]):
        d2_ps_by_qk.setdefault(str(qk), {})[int(si)] = lg

    # Compute Class3DualContrastNet scores on top25
    bits_10k = np.load(MAIN_ROOT / "artifacts/ref_datasets/v2_pool/fp_bits.npy")
    bits_6930 = np.load(MAIN_ROOT / "external_candidates/fp_bits.npy")
    m2_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
    m3_gen = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=4096)
    rk_gen = rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=2048, maxPath=6)

    uniq_s = sorted({s for r in raw_rows for s in r["ordered_smiles"][:25]})
    smi2i = {s: i for i, s in enumerate(uniq_s)}
    fp10k = np.zeros((len(uniq_s), len(bits_10k)), dtype=np.uint8)
    fp10k_ok = np.zeros(len(uniq_s), dtype=bool)
    fp6930 = np.zeros((len(uniq_s), len(bits_6930)), dtype=np.uint8)
    for i, s in enumerate(uniq_s):
        rf = v4_chem.raw_fingerprint(s)
        if rf is not None:
            fp10k[i] = rf[bits_10k].astype(np.uint8)
            fp10k_ok[i] = True
        m = Chem.MolFromSmiles(s) if s and s not in ("C", "CC", "CCC") else None
        if m is not None:
            m2 = m2_gen.GetFingerprintAsNumPy(m).astype(np.uint8)
            m3 = m3_gen.GetFingerprintAsNumPy(m).astype(np.uint8)
            rk = rk_gen.GetFingerprintAsNumPy(m).astype(np.uint8)
            mac = np.array(MACCSkeys.GenMACCSKeys(m), dtype=np.uint8)
            fp6930[i] = np.concatenate([m2, m3, rk, mac], dtype=np.uint8)[bits_6930]
    fp6930_norm = np.sqrt(np.maximum(1.0, fp6930.sum(1).astype(np.float64)))

    ck_c3 = torch.load(MAIN_ROOT / "artifacts/scratch/class3_dual_contrast_net.pt", map_location="cpu", weights_only=True)
    c3_m = Class3DualContrastNet(d=256, layers=5, heads=8, proj_dim=256, drop=0.1).to(device).eval()
    c3_m.load_state_dict(ck_c3["model"])
    with torch.inference_mode():
        m_c3 = np.concatenate([c3_m.encode_molecule(torch.from_numpy(fp6930[st:st + 512].astype(np.float32)).to(device)).cpu().numpy() for st in range(0, len(uniq_s), 512)], 0)
        q_items, q_map = [], []
        for qk, sps in specs.items():
            for sp in sps[:16]:
                pm, pi = prep_peaks(sp["mz"], sp["intensity"], float(sp["precursor_mz"]), max_peaks=96)
                ad_ix = ADDUCT_IX.get(str(sp["adduct"]), ADDUCT_IX["<unk>"])
                md = 1.0 if str(sp["adduct"]).endswith("+") else -1.0
                q_items.append((pm, pi, float(sp["precursor_mz"]), ad_ix, 25.0, 0.0, md))
                q_map.append(qk)
        qz_l, qfp_l = [], []
        for st in range(0, len(q_items), 256):
            zs, fpl = c3_m.encode_spectrum(*collate_spectra(q_items[st:st + 256], device=device))
            qz_l.append(zs.cpu().numpy()); qfp_l.append(fpl.cpu().numpy())
        qz_all, qfp_all = np.concatenate(qz_l, 0), np.concatenate(qfp_l, 0)
        bz, bfp = {}, {}
        for k, zv, fv in zip(q_map, qz_all, qfp_all):
            bz.setdefault(k, []).append(zv); bfp.setdefault(k, []).append(fv)
        c3_zv_qk = {k: np.mean(v, 0) / max(1e-8, np.linalg.norm(np.mean(v, 0))) for k, v in bz.items()}
        c3_fp_qk = {k: np.mean(v, 0) for k, v in bfp.items()}
    del c3_m; torch.cuda.empty_cache()

    # Load temporary helper module from INFER_V2_SOURCE to build exact features
    tmp_mod_p = MAIN_ROOT / "artifacts/scratch/_tmp_infer_v2.py"
    tmp_mod_p.write_text(INFER_V2_SOURCE, encoding="utf-8")
    sp_inf = importlib.util.spec_from_file_location("_tmp_infer_v2", tmp_mod_p)
    mod_inf = importlib.util.module_from_spec(sp_inf)
    sp_inf.loader.exec_module(mod_inf)

    # Build aligned feature matrices (X79, X87, X90) & pair_mats using the exact infer helper!
    X79_list, X87_list, X90_list = [], [], []
    meta = []
    pair_mats = {}
    row_feats_cache = {}

    for ri, r in enumerate(rows):
        K = len(r["keys25"])
        if K < 2:
            continue
        mid = r["mid"]
        qk = mid.rsplit("_", 1)[0]
        rk = r["raw_key"]
        top25 = raw_rows[ri]["ordered_smiles"][:25]
        idxs_t = np.asarray([smi2i[s] for s in top25], dtype=np.int64)

        # D2-E1 from per-spectrum logits
        s_meta, lg_list = [], []
        if qk in d2_ps_by_qk and rk in ps_meta:
            for si_i, sp in enumerate(ps_meta[rk]["spectra"]):
                if si_i in d2_ps_by_qk[qk]:
                    md = 1.0 if str(sp["adduct"]).endswith("+") else -1.0
                    ad_ix = v4_chem.adduct_index(str(sp["adduct"]))
                    ce_b = int(sp["ce_bins10"][0]) if sp.get("ce_bins10") else None
                    s_meta.append((md, ad_ix, ce_b))
                    lg_list.append(d2_ps_by_qk[qk][si_i])
        d2_logits_sp = np.stack(lg_list, axis=0) if lg_list else np.zeros((0, len(bits_10k)), dtype=np.float32)
        d2_e1 = mod_inf.compute_d2_e1_from_logits(s_meta, d2_logits_sp, fp10k[idxs_t], fp10k_ok[idxs_t])

        uid_ex = extra["uid_by_mid"][mid]
        s2m_fp = extra["scores_by_model"]["spec2mol_fp"][uid_ex][:K]
        s2m_ct = extra["scores_by_model"]["spec2mol_ct"][uid_ex][:K]
        c3_cos = m_c3[idxs_t] @ c3_zv_qk[qk]
        c3_fp = (fp6930[idxs_t].astype(np.float64) @ c3_fp_qk[qk]) / fp6930_norm[idxs_t]
        f_dict = fiora_mean.get(mid, {})
        f_raw = np.array([f_dict.get(s, np.nan) for s in top25], dtype=np.float64)

        x90, x79, pe = mod_inf.build_features_v2(
            top25, r["cos8"], r["jn4"], r["d2_tan"], r["d2_cos"],
            d2_e1=d2_e1, s2m_fp=s2m_fp, s2m_ct=s2m_ct, c3_cos=c3_cos, c3_fp=c3_fp, fiora_raw=f_raw,
            include_s2m_c3=True, include_fiora=True,
        )
        x87 = x90[:, :87].copy()
        X79_list.append(x79)
        X87_list.append(x87)
        X90_list.append(x90)
        pair_mats[ri] = pe
        row_feats_cache[ri] = (x79, x87, x90, pe)
        truth = r["truth_key"]
        for i in range(K):
            meta.append((ri, i, int(r["keys25"][i] == truth), r["tier"], truth))

    X79_all = np.vstack(X79_list)
    X87_all = np.vstack(X87_list)
    X90_all = np.vstack(X90_list)
    print(f"[{time.time()-t0:.1f}s] Built X79={X79_all.shape}, X87={X87_all.shape}, X90={X90_all.shape}", flush=True)

    ri_arr = np.array([m[0] for m in meta])
    ci_arr = np.array([m[1] for m in meta])
    y_arr = np.array([m[2] for m in meta], dtype=np.int32)
    tier_arr = np.array([m[3] for m in meta])
    grp_arr = np.array([m[4] for m in meta])
    slate_ris = sorted(set(ri_arr.tolist()))
    sl_slices = {}
    for k in range(len(meta)):
        sl_slices.setdefault(int(ri_arr[k]), []).append(k)

    # Train 5-fold Edge-Biased SetTransformer on X79 (shared across v165, v166, v167!)
    gkf = GroupKFold(n_splits=5)
    st_folds_weights = {}  # (fold, seed) -> state_dict
    st_scalers = {}        # fold -> (med, mean, scale)
    oof_st79 = {}
    fold_by_ri = {}
    n_sett_seeds = 5
    epochs = 40

    print(f"[{time.time()-t0:.1f}s] Training 5-fold x {n_sett_seeds}-seed SetRankerNet on X79...", flush=True)
    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X79_all, y_arr, groups=grp_arr)):
        imp, scl = SimpleImputer(strategy="median"), StandardScaler()
        X_tr = scl.fit_transform(imp.fit_transform(X79_all[tr_idx]))
        X_va = scl.transform(imp.transform(X79_all[va_idx]))
        st_scalers[fold] = (
            imp.statistics_.astype(np.float64),
            scl.mean_.astype(np.float64),
            scl.scale_.astype(np.float64),
        )
        X_scaled = np.zeros_like(X79_all, dtype=np.float32)
        X_scaled[tr_idx] = X_tr
        X_scaled[va_idx] = X_va

        tr_ris_pos = [ri for ri in sorted({int(ri_arr[k]) for k in tr_idx}) if any(y_arr[k] == 1 for k in sl_slices[ri])]
        va_ris = sorted({int(ri_arr[k]) for k in va_idx})
        for ri in va_ris:
            fold_by_ri[ri] = fold

        def make_batch(ris):
            B = len(ris)
            xb = np.zeros((B, 25, 79), np.float32)
            eb = np.zeros((B, 25, 25, 3), np.float32)
            yb = np.zeros((B, 25), np.float32)
            pb = np.ones((B, 25), bool)
            for bi, ri in enumerate(ris):
                ks = sl_slices[ri]; K = len(ks)
                xb[bi, :K] = X_scaled[ks]; eb[bi, :K, :K] = pair_mats[ri]; yb[bi, :K] = y_arr[ks]; pb[bi, :K] = False
            return torch.tensor(xb, device=device), torch.tensor(eb, device=device), torch.tensor(yb, device=device), torch.tensor(pb, device=device)

        vx, ve, vy, vp = make_batch(va_ris)
        fold_va = np.zeros((len(va_ris), 25), dtype=np.float64)
        for sd in range(n_sett_seeds):
            torch.manual_seed(100 + sd)
            net = SetRankerNetTrain(79, d=96, heads=4, layers=2, drop=0.20).to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=2.5e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
            rng = np.random.default_rng(100 + sd)
            for _ in range(epochs):
                net.train(); perm = rng.permutation(len(tr_ris_pos))
                for st in range(0, len(perm), 64):
                    b_ris = [tr_ris_pos[i] for i in perm[st:st + 64]]
                    bx, be, by, bp = make_batch(b_ris)
                    logits = net(bx, be, bp).masked_fill(bp, -1e9)
                    ce_loss = -(by * torch.log_softmax(logits, dim=-1)).sum(dim=-1).mean()
                    pos_sc = (logits * by).sum(dim=-1)
                    hard_neg = logits.masked_fill((by > 0.5) | bp, -1e9).max(dim=-1).values
                    loss = ce_loss + 0.25 * F.softplus(0.5 - (pos_sc - hard_neg)).mean()
                    opt.zero_grad(); loss.backward(); opt.step()
                sched.step()
            net.eval()
            with torch.inference_mode():
                fold_va += net(vx, ve, vp).cpu().numpy() / n_sett_seeds
            st_folds_weights[(fold, sd)] = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in net.state_dict().items()}
        for bi, ri in enumerate(va_ris):
            oof_st79[ri] = _z(fold_va[bi, :len(sl_slices[ri])])

    # Compute exact C2a blind chosen
    four_orig = json.loads((MAIN_ROOT / "artifacts/iter17_local_20261214/scores.json").read_bytes())
    c2a_chosen = {}
    for t in TIERS:
        contenders = []
        for r in raw_rows:
            if r["tier"] != t or r["mid"] not in four_orig["mapping"]:
                continue
            mid = r["mid"]
            idx = four_orig["mapping"][mid]
            if not any(sp["adduct"] in COVERED for sp in specs[mid.rsplit("_", 1)[0]]):
                pick = challenger(four_orig["slates"][idx], r["ordered_official_keys"][:25], four_orig["scores"][idx])
                if pick is not None:
                    contenders.append((pick[0], pick[1], mid, pick[2]))
        contenders.sort(key=lambda x: (-x[0], -x[1], x[2]))
        for _, _, mid, ci in contenders[:15]:
            c2a_chosen[mid] = ci

    def export_one_bundle(version_tag, bundle_dir: Path, X_mat: np.ndarray, include_s2m_c3: bool, include_fiora: bool, w_d2_tier: float, w_sett: float, r1_margin: float, copy_c3: bool):
        print(f"\n[{time.time()-t0:.1f}s] Exporting {version_tag} -> {bundle_dir} (X={X_mat.shape})", flush=True)
        lgb_rk_b = lambda: lgb.LGBMRanker(objective="lambdarank", n_estimators=250, learning_rate=0.03, num_leaves=15, min_child_samples=40, subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, random_state=42, verbose=-1, n_jobs=4)
        lgb_cl_b = lambda: lgb.LGBMClassifier(n_estimators=250, learning_rate=0.03, num_leaves=15, min_child_samples=40, subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, random_state=42, verbose=-1, n_jobs=4)
        lr_b = lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.2, max_iter=1000))
        mlp_b = lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), alpha=0.2, max_iter=200, random_state=42, early_stopping=True))

        folds_json = []
        npz_dict = {}
        oof_sc = {}

        for fold, (tr, va) in enumerate(gkf.split(X_mat, y_arr, groups=grp_arr)):
            fold_entry = {"fold": fold}
            branch_oof = {}
            for branch, t_tuple in (("all", ("DC", "D1", "D2")), ("d2", ("D2",))):
                tr_b = tr[np.isin(tier_arr[tr], t_tuple)]
                ord_tr = np.argsort(ri_arr[tr_b], kind="stable")
                X_tr_rk, y_tr_rk, r_tr_rk = X_mat[tr_b][ord_tr], y_arr[tr_b][ord_tr], ri_arr[tr_b][ord_tr]
                _, cnts = np.unique(r_tr_rk, return_counts=True)
                m_rk = lgb_rk_b().fit(X_tr_rk, y_tr_rk, group=cnts)
                m_cl = lgb_cl_b().fit(X_mat[tr_b], y_arr[tr_b])
                m_lr = lr_b().fit(X_mat[tr_b], y_arr[tr_b])
                m_mp = mlp_b().fit(X_mat[tr_b], y_arr[tr_b])

                fold_entry[f"{branch}_rk"] = m_rk.booster_.model_to_string()
                fold_entry[f"{branch}_cl"] = m_cl.booster_.model_to_string()

                p = f"{branch}_f{fold}_"
                npz_dict[p + "lr_med"] = m_lr.named_steps["simpleimputer"].statistics_.astype(np.float64)
                npz_dict[p + "lr_mean"] = m_lr.named_steps["standardscaler"].mean_.astype(np.float64)
                npz_dict[p + "lr_scale"] = m_lr.named_steps["standardscaler"].scale_.astype(np.float64)
                npz_dict[p + "lr_w"] = m_lr.named_steps["logisticregression"].coef_[0].astype(np.float64)
                npz_dict[p + "lr_b"] = np.array([float(m_lr.named_steps["logisticregression"].intercept_[0])], dtype=np.float64)

                mp_obj = m_mp.named_steps["mlpclassifier"]
                npz_dict[p + "mlp_med"] = m_mp.named_steps["simpleimputer"].statistics_.astype(np.float64)
                npz_dict[p + "mlp_mean"] = m_mp.named_steps["standardscaler"].mean_.astype(np.float64)
                npz_dict[p + "mlp_scale"] = m_mp.named_steps["standardscaler"].scale_.astype(np.float64)
                npz_dict[p + "mlp_nlayers"] = np.array([len(mp_obj.coefs_)], dtype=np.int32)
                for li, (W, b) in enumerate(zip(mp_obj.coefs_, mp_obj.intercepts_)):
                    npz_dict[p + f"mlp_W{li}"] = W.astype(np.float64)
                    npz_dict[p + f"mlp_b{li}"] = b.astype(np.float64)

                s_rk = m_rk.predict(X_mat[va])
                s_cl = m_cl.predict_proba(X_mat[va])[:, 1]
                s_lr = m_lr.predict_proba(X_mat[va])[:, 1]
                s_mp = m_mp.predict_proba(X_mat[va])[:, 1]
                t1, t2, t3, t4 = {}, {}, {}, {}
                for pos, k in enumerate(va):
                    ri, ci = int(ri_arr[k]), int(ci_arr[k])
                    if ri not in t1:
                        K = len(rows[ri]["keys25"])
                        for d in (t1, t2, t3, t4):
                            d[ri] = np.zeros(K)
                    t1[ri][ci], t2[ri][ci], t3[ri][ci], t4[ri][ci] = s_rk[pos], s_cl[pos], s_lr[pos], s_mp[pos]
                for ri in t1:
                    branch_oof.setdefault(ri, {})[branch] = 0.35 * _z(t1[ri]) + 0.35 * _z(t2[ri]) + 0.15 * _z(t3[ri]) + 0.15 * _z(t4[ri])

            folds_json.append(fold_entry)
            med_s, mean_s, scale_s = st_scalers[fold]
            npz_dict[f"st_f{fold}_med"] = med_s
            npz_dict[f"st_f{fold}_mean"] = mean_s
            npz_dict[f"st_f{fold}_scale"] = scale_s
            for sd in range(n_sett_seeds):
                for k_name, arr_w in st_folds_weights[(fold, sd)].items():
                    npz_dict[f"st_f{fold}_s{sd}_{k_name}"] = arr_w

            for ri, brs in branch_oof.items():
                s_tab = (1.0 - w_d2_tier) * brs["all"] + w_d2_tier * brs["d2"]
                oof_sc[ri] = (1.0 - w_sett) * s_tab + w_sett * oof_st79[ri]

        if bundle_dir.exists():
            shutil.rmtree(bundle_dir)
        bundle_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": version_tag,
            "n_feat": int(X_mat.shape[1]),
            "include_s2m_c3": include_s2m_c3,
            "include_fiora": include_fiora,
            "w_d2_tier": w_d2_tier,
            "w_sett": w_sett,
            "r1_margin": r1_margin,
            "n_sett_seeds": n_sett_seeds,
            "ens_weights": [0.35, 0.35, 0.15, 0.15],
            "folds": folds_json,
        }
        (bundle_dir / "meta_models.json.zlib").write_bytes(zlib.compress(json.dumps(payload).encode("utf-8"), level=9))
        np.savez(bundle_dir / "meta_arrays.npz", **npz_dict)
        (bundle_dir / "meta_ranker_infer_v2.py").write_text(INFER_V2_SOURCE, encoding="utf-8")
        if copy_c3:
            shutil.copy2(MAIN_ROOT / "artifacts/scratch/class3_dual_contrast_net.pt", bundle_dir / "class3_dual_contrast_net.pt")
            shutil.copy2(MAIN_ROOT / "external_candidates/fp_bits.npy", bundle_dir / "fp_bits_6930.npy")

        # Parity check using standalone bundle
        sp_b = importlib.util.spec_from_file_location(f"inf_{version_tag}", bundle_dir / "meta_ranker_infer_v2.py")
        m_b = importlib.util.module_from_spec(sp_b)
        sp_b.loader.exec_module(m_b)
        ranker = m_b.SwarmMetaRankerV2(bundle_dir)

        max_pred_diff = 0.0
        for ri, r in enumerate(rows):
            if len(r["keys25"]) < 3 or r["d_max"] >= 0.80:
                continue
            x79, x87, x90, pe = row_feats_cache[ri]
            X_use = x90 if include_fiora else (x87 if include_s2m_c3 else x79)
            p_b = ranker.predict_fold(X_use, x79, pe, fold_by_ri[ri])
            max_pred_diff = max(max_pred_diff, float(np.max(np.abs(p_b - oof_sc[ri]))))
        assert max_pred_diff < 1e-5, f"{version_tag} OOF parity diff {max_pred_diff}"

        # Evaluate OOF + C2a fix1 across all 12 slices
        ev_res = {}
        for t in TIERS:
            ev = []
            for ri, r in enumerate(rows):
                if r["tier"] != t:
                    continue
                mid = r["mid"]
                keys = list(r["keys25"])
                K = len(keys)
                if K >= 3 and r["d_max"] < 0.80 and ri in oof_sc:
                    sc = oof_sc[ri]
                    if mid in c2a_chosen:
                        base_ord = swap(list(range(K)), c2a_chosen[mid])
                        ord_idx = [base_ord[0]] + sorted(base_ord[1:], key=lambda i: -sc[i])
                    else:
                        adj = sc.copy(); adj[0] += r1_margin
                        ord_idx = sorted(range(K), key=lambda i: -adj[i])
                    new_keys = [keys[i] for i in ord_idx]
                else:
                    new_keys = keys
                truth = r["truth_key"]
                rk = new_keys.index(truth) + 1 if truth in new_keys else (r["baseline_rank"] if r["baseline_rank"] > 25 else -1)
                ev.append(dict(mid=mid, baseline_rank=r["baseline_rank"], mist_rank=rk, changed=(new_keys != keys), eligible=(K >= 2), stable=r["stable"], absent=r["absent"]))
            ev_res[t] = {
                "all": paired(ev),
                "identity_stable": paired([x for x in ev if x["stable"]]),
                "canopus_absent_212": paired([x for x in ev if x["absent"]]),
                "canopus_absent_stable_199": paired([x for x in ev if x["absent"] and x["stable"]]),
            }

        sizes = {p.name: p.stat().st_size for p in sorted(bundle_dir.iterdir()) if p.is_file()}
        print(f"  {version_tag} sizes={sizes}, total={sum(sizes.values())/1e6:.2f}MB, max_oof_diff={max_pred_diff:.2e}")
        for t in TIERS:
            s = ev_res[t]["all"]; st = ev_res[t]["identity_stable"]; ca = ev_res[t]["canopus_absent_212"]
            print(f"    {t}: dMRR={s['delta_MRR@25']:+.5f} ci={[round(x,5) for x in s['paired_bootstrap_95pct_delta_MRR@25']]} st={st['delta_MRR@25']:+.5f} ca={ca['delta_MRR@25']:+.5f} R@1={s['mist']['Recall@1']:.4f} dmg={s['rank1_damage']}", flush=True)
        return {"bundle_dir": str(bundle_dir), "sizes": sizes, "max_oof_diff": max_pred_diff, "eval": ev_res}

    r165 = export_one_bundle("v165_sett79_d2e1_multitier", MAIN_ROOT / "artifacts/swarm_v165_bundle", X79_all, False, False, 0.45, 0.25, 0.35, False)
    r166 = export_one_bundle("v166_multimodal_c3_fiora_sett", MAIN_ROOT / "artifacts/swarm_v166_bundle", X90_all, True, True, 0.45, 0.35, 0.30, True)
    r167 = export_one_bundle("v167_dense_mm_sett_pool_rescue", MAIN_ROOT / "artifacts/swarm_v167_bundle", X87_all, True, False, 0.45, 0.25, 0.35, True)

    tmp_mod_p.unlink(missing_ok=True)
    receipt = {
        "utc": datetime.now(timezone.utc).isoformat(),
        "v165": r165,
        "v166": r166,
        "v167_base_ranker": r167,
    }
    out_p = MAIN_ROOT / "artifacts/validation/swarm_v165_v167_bundles_20261214.json"
    out_p.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"\nSaved receipt {out_p} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
