"""Export & verify zero-pickle offline Kaggle v164 ens52 meta-ranker bundle.

Writes to MAIN_ROOT/artifacts/swarm_v164_bundle/:
  - ens52_models.json.zlib   (5x LGBMRanker + 5x LGBMClassifier model_to_string + metadata)
  - ens52_linear_mlp.npz     (pure NumPy arrays for 5x LogReg + 5x MLP, allow_pickle=False)
  - meta_ranker_infer.py     (self-contained inference module, zero repo imports, zero pickle)

Verifies:
  1. <= 2.5 MB total bundle footprint.
  2. < 1e-6 numerical parity between standalone meta_ranker_infer.py and CV fold models.
  3. Fix #1 (Cell 41 parity d_max < 0.80 & K >= 3 + C2a R1 shield on blind lists) at
     r1_margin = 0.35 vs 0.45 on BOTH standard NP (DC/D1/D2 x 4 cohorts) AND stronger-base simulation.
  4. Saves full receipt to MAIN_ROOT/artifacts/validation/swarm_meta_ranker_bundle_20261214.json.
"""
from __future__ import annotations

import importlib.util
import json
import pickle
import sys
import time
import zlib
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

WORKTREE_ROOT = Path(__file__).resolve().parents[1]
MAIN_ROOT = Path(r"C:\Users\ak612\OneDrive\Desktop\kaggle\kaggle chemistry")
sys.path.insert(0, str(MAIN_ROOT))


def _load(name, fname):
    spec = importlib.util.spec_from_file_location(name, WORKTREE_ROOT / "scripts" / fname)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_abl = _load("swarm_meta_ranker_ablation", "swarm_meta_ranker_ablation.py")
_evl = _load("swarm_meta_ranker_eval", "swarm_meta_ranker_eval.py")
_trn = _load("swarm_meta_ranker_transfer_check", "swarm_meta_ranker_transfer_check.py")

TIERS = _abl.TIERS
COHORTS = _abl.COHORTS
build_features = _abl.build_features
z_vec = _abl.z_vec
evaluate_orders = _evl.evaluate_orders
v163_reference_orders = _evl.v163_reference_orders
permute_row_dict = _trn.permute_row_dict

CACHE_PATH = MAIN_ROOT / "artifacts" / "scratch" / "swarm_meta_ranker_cache.pkl"
BUNDLE_DIR = MAIN_ROOT / "artifacts" / "swarm_v164_bundle"
OUT_JSON = MAIN_ROOT / "artifacts" / "validation" / "swarm_meta_ranker_bundle_20261214.json"

INFER_MODULE_SOURCE = '''"""Self-contained zero-pickle Meta-Ranker inference helper for CASMI 2026 v164."""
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
'''


def main():
    t0 = time.time()
    with CACHE_PATH.open("rb") as f:
        rows = pickle.load(f)
    v163_eval, v163_ranks = v163_reference_orders(rows)

    X57, meta, fnames57 = build_features(rows, domain_invariant=True)
    drop_cols = {"d_max", "dmax_ge_80", "dmax_ge_825", "has_cos8", "n_jn4"}
    idx_52 = [i for i, fn in enumerate(fnames57) if fn not in drop_cols]
    X52 = X57[:, idx_52]
    fnames52 = [fnames57[i] for i in idx_52]

    lgb_rk_b = lambda: lgb.LGBMRanker(objective="lambdarank", n_estimators=250, learning_rate=0.03, num_leaves=15, min_child_samples=40, subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, random_state=42, verbose=-1, n_jobs=4)
    lgb_clf_b = lambda: lgb.LGBMClassifier(n_estimators=250, learning_rate=0.03, num_leaves=15, min_child_samples=40, subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, random_state=42, verbose=-1, n_jobs=4)
    lr_b = lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.2, max_iter=1000))
    mlp_b = lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), alpha=0.2, max_iter=200, random_state=42, early_stopping=True))

    ri_arr = np.array([m[0] for m in meta])
    ci_arr = np.array([m[1] for m in meta])
    y_arr = np.array([m[2] for m in meta], dtype=np.int32)
    grp_arr = np.array([m[4] for m in meta])

    gkf = GroupKFold(n_splits=5)
    folds_json = []
    npz_dict = {}
    fold_models = []
    fold_by_ri = {}
    oof_ens52 = {}

    for fold, (tr, va) in enumerate(gkf.split(X52, y_arr, groups=grp_arr)):
        ord_tr = np.argsort(ri_arr[tr], kind="stable")
        X_tr, y_tr, r_tr = X52[tr][ord_tr], y_arr[tr][ord_tr], ri_arr[tr][ord_tr]
        _, cnts = np.unique(r_tr, return_counts=True)
        m_rk = lgb_rk_b().fit(X_tr, y_tr, group=cnts)
        m_clf = lgb_clf_b().fit(X52[tr], y_arr[tr])
        m_lr = lr_b().fit(X52[tr], y_arr[tr])
        m_mlp = mlp_b().fit(X52[tr], y_arr[tr])
        fold_models.append((m_rk, m_clf, m_lr, m_mlp))

        folds_json.append({
            "fold": fold,
            "lgbm_ranker_str": m_rk.booster_.model_to_string(),
            "lgbm_clf_str": m_clf.booster_.model_to_string(),
        })
        npz_dict[f"f{fold}_lr_med"] = m_lr.named_steps["simpleimputer"].statistics_.astype(np.float64)
        npz_dict[f"f{fold}_lr_mean"] = m_lr.named_steps["standardscaler"].mean_.astype(np.float64)
        npz_dict[f"f{fold}_lr_scale"] = m_lr.named_steps["standardscaler"].scale_.astype(np.float64)
        npz_dict[f"f{fold}_lr_w"] = m_lr.named_steps["logisticregression"].coef_[0].astype(np.float64)
        npz_dict[f"f{fold}_lr_b"] = np.array([float(m_lr.named_steps["logisticregression"].intercept_[0])], dtype=np.float64)

        mlp_obj = m_mlp.named_steps["mlpclassifier"]
        npz_dict[f"f{fold}_mlp_med"] = m_mlp.named_steps["simpleimputer"].statistics_.astype(np.float64)
        npz_dict[f"f{fold}_mlp_mean"] = m_mlp.named_steps["standardscaler"].mean_.astype(np.float64)
        npz_dict[f"f{fold}_mlp_scale"] = m_mlp.named_steps["standardscaler"].scale_.astype(np.float64)
        npz_dict[f"f{fold}_mlp_nlayers"] = np.array([len(mlp_obj.coefs_)], dtype=np.int32)
        for li, (W, b) in enumerate(zip(mlp_obj.coefs_, mlp_obj.intercepts_)):
            npz_dict[f"f{fold}_mlp_W{li}"] = W.astype(np.float64)
            npz_dict[f"f{fold}_mlp_b{li}"] = b.astype(np.float64)

        # OOF predictions
        s_rk = m_rk.predict(X52[va])
        s_clf = m_clf.predict_proba(X52[va])[:, 1]
        s_lr = m_lr.predict_proba(X52[va])[:, 1]
        s_mlp = m_mlp.predict_proba(X52[va])[:, 1]
        tmp_rk, tmp_clf, tmp_lr, tmp_mlp = {}, {}, {}, {}
        for pos, k in enumerate(va):
            ri, ci = int(ri_arr[k]), int(ci_arr[k])
            fold_by_ri[ri] = fold
            if ri not in tmp_rk:
                K = len(rows[ri]["keys25"])
                for d in (tmp_rk, tmp_clf, tmp_lr, tmp_mlp):
                    d[ri] = np.zeros(K)
            tmp_rk[ri][ci] = s_rk[pos]
            tmp_clf[ri][ci] = s_clf[pos]
            tmp_lr[ri][ci] = s_lr[pos]
            tmp_mlp[ri][ci] = s_mlp[pos]
        for ri in tmp_rk:
            oof_ens52[ri] = 0.35 * z_vec(tmp_rk[ri]) + 0.35 * z_vec(tmp_clf[ri]) + 0.15 * z_vec(tmp_lr[ri]) + 0.15 * z_vec(tmp_mlp[ri])

    # Write bundle to disk
    BUNDLE_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": "v164_ens52_no_dmax_meta",
        "feature_names": fnames52,
        "model_weights": [0.35, 0.35, 0.15, 0.15],
        "r1_margin": 0.35,
        "folds": folds_json,
    }
    zlib_bytes = zlib.compress(json.dumps(payload).encode("utf-8"), level=9)
    (BUNDLE_DIR / "ens52_models.json.zlib").write_bytes(zlib_bytes)
    np.savez(BUNDLE_DIR / "ens52_linear_mlp.npz", **npz_dict)
    (BUNDLE_DIR / "meta_ranker_infer.py").write_text(INFER_MODULE_SOURCE, encoding="utf-8")

    # Size audit
    file_sizes = {p.name: p.stat().st_size for p in sorted(BUNDLE_DIR.iterdir()) if p.is_file()}
    total_bytes = sum(file_sizes.values())
    assert total_bytes <= 2_500_000, f"Bundle {total_bytes} bytes exceeds 2.5 MB limit!"

    # Load standalone module and verify < 1e-6 parity on OOF predictions + build_ens52_features
    spec_inf = importlib.util.spec_from_file_location("meta_ranker_infer", BUNDLE_DIR / "meta_ranker_infer.py")
    mod_inf = importlib.util.module_from_spec(spec_inf)
    spec_inf.loader.exec_module(mod_inf)
    bundle = mod_inf.Ens52MetaRanker(BUNDLE_DIR)

    # Check feature builder & OOF fold parity against cache rows
    boc = json.loads((MAIN_ROOT / "artifacts/mist_np_gate_20261212/baseline_rows.json").read_bytes())["rows"]
    max_feat_diff = 0.0
    max_oof_pred_diff = 0.0
    checked_mols = 0
    for ri, r in enumerate(rows):
        K = len(r["keys25"])
        if K < 3 or r["d_max"] >= 0.80:
            continue
        top25 = boc[ri]["ordered_smiles"][:25]
        X_built = mod_inf.build_ens52_features(top25, r["cos8"], r["jn4"], r["d2_tan"], r["d2_cos"])
        X_ref = X52[ri_arr == ri]
        # Allow NaN==NaN match
        nan_eq = np.array_equal(np.isnan(X_built), np.isnan(X_ref))
        assert nan_eq, f"NaN pattern mismatch at {r['mid']}"
        fin = np.isfinite(X_ref)
        fdiff = float(np.max(np.abs(X_built[fin] - X_ref[fin])))
        max_feat_diff = max(max_feat_diff, fdiff)

        p_bundle = bundle.predict_fold(X_built, fold_by_ri[ri])
        pdiff = float(np.max(np.abs(p_bundle - oof_ens52[ri])))
        max_oof_pred_diff = max(max_oof_pred_diff, pdiff)
        checked_mols += 1

    assert max_feat_diff < 1e-5, f"Feature diff {max_feat_diff}"
    assert max_oof_pred_diff < 1e-6, f"Pred diff {max_oof_pred_diff}"

    # Evaluate Fix #1 (Cell 41 parity + C2a R1 shield on blind lists) at r1_margin = 0.35 vs 0.45
    four_orig = json.loads((MAIN_ROOT / "artifacts/iter17_local_20261214/scores.json").read_bytes())
    from scripts.evaluate_iter17_np import challenger  # noqa: E402
    from scripts.evaluate_iter17_swap import swap  # noqa: E402
    specs_raw = json.loads((MAIN_ROOT / "artifacts/mist_np_gate_20261212/primary_queries.json").read_bytes())["rows"]
    spectra = {r["raw_key14"]: r["spectra"] for r in specs_raw if r["included_in_primary_metrics"]}
    COVERED = {"[M+H]+", "[M+Na]+", "[M+NH4]+", "[M-H2O+H]+"}

    c2a_chosen = {}
    for t in TIERS:
        contenders = []
        for r in rows:
            if r["tier"] != t or r["mid"] not in four_orig["mapping"]:
                continue
            idx = four_orig["mapping"][r["mid"]]
            if not any(sp["adduct"] in COVERED for sp in spectra[r["mid"].rsplit("_", 1)[0]]):
                pick = challenger(four_orig["slates"][idx], r["keys25"], four_orig["scores"][idx])
                if pick is not None:
                    contenders.append((pick[0], pick[1], r["mid"], pick[2]))
        contenders.sort(key=lambda x: (-x[0], -x[1], x[2]))
        for _, _, mid, ci in contenders[:15]:
            c2a_chosen[mid] = ci

    def eval_fix1(rows_in, sc_map, margin, c2a_map, ref_ranks=None):
        orders = {}
        for ri, r in enumerate(rows_in):
            K = len(r["keys25"])
            if K < 3 or r["d_max"] >= 0.80 or ri not in sc_map:
                continue
            sc = sc_map[ri]
            if r["mid"] in c2a_map:
                ord_ix = swap(list(range(K)), c2a_map[r["mid"]])
                ord_ix = [ord_ix[0]] + sorted(ord_ix[1:], key=lambda i: -sc[i])
                orders[ri] = ord_ix
            else:
                adj = sc.copy()
                adj[0] += margin
                orders[ri] = sorted(range(K), key=lambda i: -adj[i])
        return evaluate_orders(rows_in, orders, ref_ranks)

    fix1_standard = {}
    for m in (0.20, 0.35, 0.45):
        res, _ = eval_fix1(rows, oof_ens52, m, c2a_chosen, v163_ranks)
        fix1_standard[f"fix1_ens52_m{m:.2f}"] = res

    # Stronger V66AG base simulation WITH Fix #1
    rng = np.random.default_rng(20261214)
    strong_rows = []
    for ri, r in enumerate(rows):
        K = len(r["keys25"])
        br = r["baseline_rank"]
        if K >= 2 and 2 <= br <= 5 and rng.random() < 0.40:
            perm = list(range(K))
            perm[0], perm[br - 1] = perm[br - 1], perm[0]
            strong_rows.append(permute_row_dict(r, perm))
        else:
            strong_rows.append(dict(r))
    X57_s, meta_s, _ = build_features(strong_rows, domain_invariant=True)
    X52_s = X57_s[:, idx_52]
    ri_s = np.array([m[0] for m in meta_s])
    ci_s = np.array([m[1] for m in meta_s])
    strong_ens52 = {}
    for fold in range(5):
        m_rk, m_clf, m_lr, m_mlp = fold_models[fold]
        va_mask = np.array([fold_by_ri[int(ri_s[k])] == fold for k in range(len(meta_s))])
        s_rk = m_rk.predict(X52_s[va_mask])
        s_clf = m_clf.predict_proba(X52_s[va_mask])[:, 1]
        s_lr = m_lr.predict_proba(X52_s[va_mask])[:, 1]
        s_mlp = m_mlp.predict_proba(X52_s[va_mask])[:, 1]
        va_idxs = np.flatnonzero(va_mask)
        tmp_rk, tmp_clf, tmp_lr, tmp_mlp = {}, {}, {}, {}
        for pos, k in enumerate(va_idxs):
            ri, ci = int(ri_s[k]), int(ci_s[k])
            if ri not in tmp_rk:
                K = len(strong_rows[ri]["keys25"])
                for d in (tmp_rk, tmp_clf, tmp_lr, tmp_mlp):
                    d[ri] = np.zeros(K)
            tmp_rk[ri][ci] = s_rk[pos]
            tmp_clf[ri][ci] = s_clf[pos]
            tmp_lr[ri][ci] = s_lr[pos]
            tmp_mlp[ri][ci] = s_mlp[pos]
        for ri in tmp_rk:
            strong_ens52[ri] = 0.35 * z_vec(tmp_rk[ri]) + 0.35 * z_vec(tmp_clf[ri]) + 0.15 * z_vec(tmp_lr[ri]) + 0.15 * z_vec(tmp_mlp[ri])

    # C2a on strong_rows (re-check valid blind contenders; note challenger uses top25 SMILES)
    c2a_strong = {mid: ci for mid, ci in c2a_chosen.items() if any(sr["mid"] == mid and sr["keys25"][ci] != sr["keys25"][0] for sr in strong_rows)}
    fix1_strong = {}
    for m in (0.35, 0.45):
        res_s, _ = eval_fix1(strong_rows, strong_ens52, m, c2a_strong)
        fix1_strong[f"strong_fix1_ens52_m{m:.2f}"] = {
            t: {
                "strong_base_mrr25": res_s[t]["all"]["baseline"]["MRR@25"],
                "new_mrr25": res_s[t]["all"]["mist"]["MRR@25"],
                "delta_over_strong_base": res_s[t]["all"]["delta_MRR@25"],
                "rescues": res_s[t]["all"]["rescues"],
                "rescues_6_25": res_s[t]["all"]["rescues_6_25_to_1"],
                "r1_dmg": res_s[t]["all"]["rank1_damage"],
            }
            for t in TIERS
        }

    # Benchmark standalone bundle inference speed on 400 mols (~10k rows)
    sample_Xs = [X52[ri_arr == ri] for ri in range(400) if len(rows[ri]["keys25"]) >= 3][:400]
    t_b0 = time.perf_counter()
    for Xm in sample_Xs:
        _ = bundle.score_molecule(Xm)
    bundle_400mol_s = time.perf_counter() - t_b0

    report = {
        "utc": datetime.now(timezone.utc).isoformat(),
        "bundle_dir": str(BUNDLE_DIR),
        "file_sizes_bytes": file_sizes,
        "total_bundle_bytes": total_bytes,
        "total_bundle_mb": round(total_bytes / (1024 * 1024), 3),
        "parity_checked_molecules": checked_mols,
        "max_feature_abs_diff": max_feat_diff,
        "max_oof_pred_abs_diff": max_oof_pred_diff,
        "bundle_400mol_cpu_seconds": round(bundle_400mol_s, 3),
        "fix1_standard_np": fix1_standard,
        "fix1_stronger_base_sim": fix1_strong,
        "elapsed_s": round(time.time() - t0, 1),
    }
    OUT_JSON.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Exported bundle to {BUNDLE_DIR} ({total_bytes / 1024:.1f} KB, {report['total_bundle_mb']:.3f} MB)")
    print(f"Parity ({checked_mols} mols): max_feat_diff={max_feat_diff:.2e}, max_pred_diff={max_oof_pred_diff:.2e}, 400-mol CPU={bundle_400mol_s:.2f}s")
    for k, res in fix1_standard.items():
        dc, d1, d2 = res["DC"]["all"], res["D1"]["all"], res["D2"]["all"]
        print(f"  {k}: DC={dc['delta_MRR@25']:+.5f}(v163 {dc['delta_vs_v163_MRR@25']:+.5f}, dmg={dc['rank1_damage']}) | D1={d1['delta_MRR@25']:+.5f}(v163 {d1['delta_vs_v163_MRR@25']:+.5f}, dmg={d1['rank1_damage']}) | D2={d2['delta_MRR@25']:+.5f}(v163 {d2['delta_vs_v163_MRR@25']:+.5f}, dmg={d2['rank1_damage']})")
    for k, res in fix1_strong.items():
        print(f"  {k}: DC={res['DC']['delta_over_strong_base']:+.5f}(dmg={res['DC']['r1_dmg']}) | D1={res['D1']['delta_over_strong_base']:+.5f}(dmg={res['D1']['r1_dmg']}) | D2={res['D2']['delta_over_strong_base']:+.5f}(dmg={res['D2']['r1_dmg']})")


if __name__ == "__main__":
    main()
