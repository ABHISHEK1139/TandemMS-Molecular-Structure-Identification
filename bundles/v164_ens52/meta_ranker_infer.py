"""Self-contained zero-pickle Meta-Ranker inference helper for CASMI 2026 v164."""
from __future__ import annotations

import json
import zlib
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import lightgbm as lgb
import numpy as np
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
        return "", None, 0.0
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return "", None, 0.0
    return rdMolDescriptors.CalcMolFormula(m), _MORGAN_GEN.GetFingerprint(m), float(rdMolDescriptors.CalcExactMolWt(m))


def _z(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    fin = np.isfinite(a)
    out = np.zeros(len(a), dtype=np.float64)
    if fin.sum() >= 2 and a[fin].std() >= eps:
        out[fin] = (a[fin] - a[fin].mean()) / a[fin].std()
    return out


def build_ens52_features(
    top25: Sequence[str],
    cos8_mat: np.ndarray,
    jn4_raw: np.ndarray,
    d2_tan: np.ndarray,
    d2_cos: np.ndarray,
) -> np.ndarray:
    """Build exact 52-feature matrix (K, 52) for a molecule's top-25 candidates."""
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
    else:
        rrf_13 = m_mean = m_std = m_min = m_max = m_med = np.zeros(K)
        frac_beat_r1 = min_diff_r1 = mean_diff_r1 = q25_diff_r1 = np.zeros(K)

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
    else:
        cos_frac_beat_r1 = cos_min_diff_r1 = cos_mean_diff_r1 = np.zeros(K)

    infos = [_mol_props(s) for s in top25]
    f0, fp0, mw0 = infos[0]
    same_f = np.array([float(fi != "" and fi == f0) for fi, _, _ in infos], dtype=np.float64)
    mws = np.array([mwi for _, _, mwi in infos], dtype=np.float32).astype(np.float64)
    mw_diff_r1 = np.abs(mws - mws[0])
    tan_r1 = np.array(
        [float(DataStructs.TanimotoSimilarity(fp0, fpi)) if (fp0 is not None and fpi is not None) else 0.0 for _, fpi, _ in infos],
        dtype=np.float64,
    )
    fps_top3 = [infos[j][1] for j in range(min(3, K)) if infos[j][1] is not None]
    tan_top3 = np.array(
        [float(np.mean([DataStructs.TanimotoSimilarity(fpi, fpj) for fpj in fps_top3])) if (fpi is not None and fps_top3) else 0.0 for _, fpi, _ in infos],
        dtype=np.float64,
    )

    out = np.zeros((K, 52), dtype=np.float32)
    for i in range(K):
        rk1 = i + 1
        out[i] = [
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
        ]
    return out


class Ens52MetaRanker:
    """5-fold bagged LightGBM + pure-NumPy LogReg/MLP ensemble."""

    def __init__(self, bundle_dir: Path):
        bundle_dir = Path(bundle_dir)
        meta = json.loads(zlib.decompress((bundle_dir / "ens52_models.json.zlib").read_bytes()).decode("utf-8"))
        self.feature_names: List[str] = meta["feature_names"]
        self.weights = tuple(float(w) for w in meta["model_weights"])
        self.default_r1_margin = float(meta["r1_margin"])
        self.rankers = [lgb.Booster(model_str=f["lgbm_ranker_str"]) for f in meta["folds"]]
        self.clfs = [lgb.Booster(model_str=f["lgbm_clf_str"]) for f in meta["folds"]]
        self.n_folds = len(self.rankers)
        self.lin_npz = np.load(bundle_dir / "ens52_linear_mlp.npz", allow_pickle=False)

    def predict_fold(self, X: np.ndarray, fold: int) -> np.ndarray:
        """Predict single-fold ensemble score for one molecule's (K, 52) matrix."""
        s_rk = self.rankers[fold].predict(X)
        s_clf = self.clfs[fold].predict(X)

        # Pure NumPy LogReg
        lr_med = self.lin_npz[f"f{fold}_lr_med"]
        lr_mean = self.lin_npz[f"f{fold}_lr_mean"]
        lr_scale = self.lin_npz[f"f{fold}_lr_scale"]
        lr_w = self.lin_npz[f"f{fold}_lr_w"]
        lr_b = float(self.lin_npz[f"f{fold}_lr_b"][0])
        X_lr = (np.where(np.isnan(X), lr_med[None, :], X) - lr_mean[None, :]) / lr_scale[None, :]
        s_lr = 1.0 / (1.0 + np.exp(-np.clip(X_lr @ lr_w + lr_b, -40.0, 40.0)))

        # Pure NumPy MLP
        mlp_med = self.lin_npz[f"f{fold}_mlp_med"]
        mlp_mean = self.lin_npz[f"f{fold}_mlp_mean"]
        mlp_scale = self.lin_npz[f"f{fold}_mlp_scale"]
        h = (np.where(np.isnan(X), mlp_med[None, :], X) - mlp_mean[None, :]) / mlp_scale[None, :]
        n_layers = int(self.lin_npz[f"f{fold}_mlp_nlayers"][0])
        for li in range(n_layers):
            W = self.lin_npz[f"f{fold}_mlp_W{li}"]
            b = self.lin_npz[f"f{fold}_mlp_b{li}"]
            z_l = h @ W + b
            if li < n_layers - 1:
                h = np.maximum(0.0, z_l)
            else:
                s_mlp = 1.0 / (1.0 + np.exp(-np.clip(z_l.ravel(), -40.0, 40.0)))

        w_rk, w_clf, w_lr, w_mlp = self.weights
        return w_rk * _z(s_rk) + w_clf * _z(s_clf) + w_lr * _z(s_lr) + w_mlp * _z(s_mlp)

    def score_molecule(self, X: np.ndarray) -> np.ndarray:
        """Average per-molecule z-scored ensemble predictions across all 5 folds."""
        fold_preds = [self.predict_fold(X, f) for f in range(self.n_folds)]
        return np.mean(fold_preds, axis=0)

    def rerank_top25(
        self,
        top25: Sequence[str],
        X: np.ndarray,
        lib_max: float = 0.0,
        c2a_locked_r1: bool = False,
        r1_margin: Optional[float] = None,
        lib_shield_tau: float = 0.80,
    ) -> List[int]:
        """Return reordered index permutation of 0..len(top25)-1 with Cell 41 & C2a safeguards."""
        K = len(top25)
        if K < 3 or lib_max >= lib_shield_tau:
            return list(range(K))
        sc = self.score_molecule(X)
        if c2a_locked_r1:
            return [0] + sorted(range(1, K), key=lambda i: -sc[i])
        margin = self.default_r1_margin if r1_margin is None else float(r1_margin)
        adj = sc.copy()
        adj[0] += margin
        return sorted(range(K), key=lambda i: -adj[i])
