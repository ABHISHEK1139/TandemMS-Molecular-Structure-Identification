"""Self-contained zero-pickle Meta-Ranker v2 (SetT79 + D2-E1 + MultiTier) for CASMI 2026 v165/v166/v167."""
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


"""Frozen D2-only ranker. Appended to the pinned feature and network definitions at export."""


class Choice79:
    def __init__(self, path):
        import lightgbm as lgb
        import numpy as np
        import torch
        with np.load(path, allow_pickle=False) as saved:
            self.a = {k:saved[k] for k in saved.files}
        self.boost = [lgb.Booster(model_str=self.a[name].tobytes().decode()) for name in ('rk', 'cl')]
        self.models = []
        for seed in range(5):
            prefix = f'net{seed}_'
            net = SetRankerNet().eval()
            net.load_state_dict({k[len(prefix):]:torch.from_numpy(v) for k,v in self.a.items() if k.startswith(prefix)})
            self.models.append(net)

    def scale(self, x, name):
        import numpy as np
        a = self.a
        return (np.where(np.isnan(x), a[name+'med'], x)-a[name+'mu'])/a[name+'sd']

    def score(self, x, edges):
        import numpy as np
        import torch
        a = self.a
        if x.shape[1] != 79 or edges.shape != (len(x),len(x),3) or len(x) < 3:
            raise ValueError('Misaligned candidate list')
        trees = [b.predict(x, num_threads=1) for b in self.boost]
        sigmoid = lambda v: 1./(1.+np.exp(-np.clip(v,-60.,60.)))
        lr = sigmoid(self.scale(x,'lr') @ a['lr_w'] + a['lr_b'])
        h = self.scale(x,'mp')
        for j in range(3):
            h = h @ a[f'mp_w{j}'] + a[f'mp_b{j}']
            if j < 2:
                h = np.maximum(0., h)
        tab = .35*_z(trees[0]) + .35*_z(trees[1]) + .15*_z(lr) + .15*_z(sigmoid(h[:,0]))
        with torch.inference_mode():
            xx = torch.from_numpy(self.scale(x, 'net').astype(np.float32))[None]
            ee = torch.from_numpy(edges.astype(np.float32))[None]
            st = np.mean([m(xx,ee).numpy() for m in self.models], axis=0, dtype=np.float64)
        score = .75*tab + .25*_z(st)
        if score.shape != (len(x),) or not np.isfinite(score).all():
            raise ValueError('Invalid model scores')
        return score


def choice79_list(model, top, scores8, scores4, fps, raw, merged, tags):
    """Mirror the cached D2 aggregate and retain separate adduct and energy groups."""
    import numpy as np
    if len(raw) != len(tags) or not len(raw) or not len(merged):
        raise ValueError('Unmatched spectra or missing polarity merge')
    v = (.5*(raw.mean(0) + merged.mean(0))).astype(np.float64)
    f = np.asarray(fps, np.float64)
    p = 1./(1.+np.exp(-np.clip(v, -20.,20.)))
    dot = f @ p
    tan = dot/np.maximum(1e-9, f.sum(1) + p@p - dot)
    cos = (f @ v)/np.sqrt(np.maximum(1., f.sum(1)))
    e1 = compute_d2_e1_from_logits(tags, raw, f, np.ones(len(top),bool))
    x, _, edges = build_features_v2(top, np.asarray(scores8,np.float32), np.asarray(scores4,np.float32),
                                   tan.astype(np.float32), cos.astype(np.float32), d2_e1=e1)
    pred = model.score(x, edges)
    pred[0] += .35
    return np.argsort(-pred,kind='stable').tolist()
