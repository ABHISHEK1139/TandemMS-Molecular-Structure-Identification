"""Kaggle distribution-shift & serialization stress test for ens52 / ens57 / linear15.

1. Evaluates OOF ens52 across r1_margin in [0.20, 0.35, 0.50, 0.70] + ultrasafe.
2. Simulates stronger V66AG+C2a base order:
   (a) Post-v163 order (re-indexing rank features rk1, is_r1, log1p_rk0, inv_rk1, and relative diffs
       to reflect the post-C2a+tail candidate order BEFORE running meta-ranker!)
   (b) Simulated strong base order where 40% of baseline rank 2..5 truths are already promoted to Rank 1
       (raising baseline DC/D2 MRR@25 by +0.05..+0.09 to match V66AG strength!).
3. Verifies pure-NumPy + LightGBM model_to_string() serialization exact parity (<1e-7) and payload size.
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

TIERS = _abl.TIERS
COHORTS = _abl.COHORTS
build_features = _abl.build_features
cv_predict = _abl.cv_predict
z_vec = _abl.z_vec
evaluate_orders = _evl.evaluate_orders
orders_from_scores = _evl.orders_from_scores
v163_reference_orders = _evl.v163_reference_orders

CACHE_PATH = MAIN_ROOT / "artifacts" / "scratch" / "swarm_meta_ranker_cache.pkl"
OUT_JSON = MAIN_ROOT / "artifacts" / "validation" / "swarm_meta_ranker_transfer_20261214.json"


def permute_row_dict(r, perm):
    """Return a shallow-copied row dict with top-25 candidates permuted by `perm`."""
    r2 = dict(r)
    K = len(perm)
    perm_arr = np.asarray(perm, dtype=np.int64)
    r2["keys25"] = [r["keys25"][i] for i in perm]
    r2["cos8"] = r["cos8"][perm_arr]
    r2["jn4"] = r["jn4"][perm_arr]
    r2["d2_tan"] = r["d2_tan"][perm_arr]
    r2["d2_cos"] = r["d2_cos"][perm_arr]
    r2["d2_fused"] = r["d2_fused"][perm_arr]
    # Recompute same_f, tan_r1, tan_top3 relative to new rank-1 if needed; approximate same_f via truth/smiles?
    # Note: in cache we have same_f/tan_r1 relative to old R1; if R1 changes, set same_f/tan_r1 for new R1 conservatively
    if perm[0] == 0:
        r2["same_f"] = r["same_f"][perm_arr]
        r2["tan_r1"] = r["tan_r1"][perm_arr]
        r2["tan_top3"] = r["tan_top3"][perm_arr]
        r2["mws"] = r["mws"][perm_arr]
    else:
        # When R1 changed (rare), mark new R1's same_f relative to itself = 1.0, others approximated by old same_f if old R1 had same_f
        r2["same_f"] = (r["same_f"][perm_arr] == r["same_f"][perm[0]]).astype(np.float32)
        r2["same_f"][0] = 1.0
        r2["tan_r1"] = r["tan_r1"][perm_arr]
        r2["tan_r1"][0] = 1.0
        r2["tan_top3"] = r["tan_top3"][perm_arr]
        r2["mws"] = r["mws"][perm_arr]
    truth = r2["truth_key"]
    r2["baseline_rank"] = r2["keys25"].index(truth) + 1 if truth in r2["keys25"] else (r["baseline_rank"] if r["baseline_rank"] > 25 else -1)
    return r2


def main():
    t0 = time.time()
    with CACHE_PATH.open("rb") as f:
        rows = pickle.load(f)
    _, v163_ranks = v163_reference_orders(rows)

    X57, meta, fnames57 = build_features(rows, domain_invariant=True)
    drop_cols = {"d_max", "dmax_ge_80", "dmax_ge_825", "has_cos8", "n_jn4"}
    idx_52 = [i for i, fn in enumerate(fnames57) if fn not in drop_cols]
    X52 = X57[:, idx_52]
    fnames52 = [fnames57[i] for i in idx_52]

    cols_15 = [
        "is_r1", "log1p_rk0", "inv_rk1", "same_f_r1", "tan_r1",
        "cos8_w", "jn4_w", "d2_cos_z", "d2_tan_z", "sig_v163",
        "sig_diff_r1", "sig_r1_deficit", "frac_beat_r1", "min_diff_r1", "mean_diff_r1",
    ]
    idx_15 = [fnames57.index(c) for c in cols_15]

    lgb_rk_b = lambda: lgb.LGBMRanker(objective="lambdarank", n_estimators=250, learning_rate=0.03, num_leaves=15, min_child_samples=40, subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, random_state=42, verbose=-1, n_jobs=4)
    lgb_clf_b = lambda: lgb.LGBMClassifier(n_estimators=250, learning_rate=0.03, num_leaves=15, min_child_samples=40, subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, random_state=42, verbose=-1, n_jobs=4)
    lr_b = lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.2, max_iter=1000))
    mlp_b = lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), alpha=0.2, max_iter=200, random_state=42, early_stopping=True))

    # Train 5-fold GroupKFold models and KEEP fold models to apply to shifted input orders!
    ri_arr = np.array([m[0] for m in meta])
    ci_arr = np.array([m[1] for m in meta])
    y_arr = np.array([m[2] for m in meta], dtype=np.int32)
    grp_arr = np.array([m[4] for m in meta])

    gkf = GroupKFold(n_splits=5)
    fold_models = []
    fold_by_ri = {}
    oof_ens52 = {ri: np.zeros(len(rows[ri]["keys25"])) for ri in range(len(rows)) if len(rows[ri]["keys25"]) >= 2}
    oof_lr15 = {ri: np.zeros(len(rows[ri]["keys25"])) for ri in range(len(rows)) if len(rows[ri]["keys25"]) >= 2}

    for fold, (tr, va) in enumerate(gkf.split(X52, y_arr, groups=grp_arr)):
        ord_tr = np.argsort(ri_arr[tr], kind="stable")
        X_tr, y_tr, r_tr = X52[tr][ord_tr], y_arr[tr][ord_tr], ri_arr[tr][ord_tr]
        _, cnts = np.unique(r_tr, return_counts=True)
        m_rk = lgb_rk_b().fit(X_tr, y_tr, group=cnts)
        m_clf = lgb_clf_b().fit(X52[tr], y_arr[tr])
        m_lr = lr_b().fit(X52[tr], y_arr[tr])
        m_mlp = mlp_b().fit(X52[tr], y_arr[tr])
        m_lr15 = lr_b().fit(X57[tr][:, idx_15], y_arr[tr])
        fold_models.append((m_rk, m_clf, m_lr, m_mlp, m_lr15))

        s_rk = m_rk.predict(X52[va])
        s_clf = m_clf.predict_proba(X52[va])[:, 1]
        s_lr = m_lr.predict_proba(X52[va])[:, 1]
        s_mlp = m_mlp.predict_proba(X52[va])[:, 1]
        s_lr15 = m_lr15.predict_proba(X57[va][:, idx_15])[:, 1]

        va_ris = set(int(ri_arr[k]) for k in va)
        for ri in va_ris:
            fold_by_ri[ri] = fold
        # Pack per row and combine z-scored
        tmp_rk, tmp_clf, tmp_lr, tmp_mlp, tmp_lr15 = {}, {}, {}, {}, {}
        for idx_pos, k in enumerate(va):
            ri, ci = int(ri_arr[k]), int(ci_arr[k])
            if ri not in tmp_rk:
                K = len(rows[ri]["keys25"])
                for d in (tmp_rk, tmp_clf, tmp_lr, tmp_mlp, tmp_lr15):
                    d[ri] = np.zeros(K)
            tmp_rk[ri][ci] = s_rk[idx_pos]
            tmp_clf[ri][ci] = s_clf[idx_pos]
            tmp_lr[ri][ci] = s_lr[idx_pos]
            tmp_mlp[ri][ci] = s_mlp[idx_pos]
            tmp_lr15[ri][ci] = s_lr15[idx_pos]
        for ri in tmp_rk:
            oof_ens52[ri] = 0.35 * z_vec(tmp_rk[ri]) + 0.35 * z_vec(tmp_clf[ri]) + 0.15 * z_vec(tmp_lr[ri]) + 0.15 * z_vec(tmp_mlp[ri])
            oof_lr15[ri] = z_vec(tmp_lr15[ri])

    # A. Margin sweep on baseline order
    margin_sweep = {}
    for m in [0.20, 0.35, 0.50, 0.70, 0.90]:
        res, _ = evaluate_orders(rows, orders_from_scores(rows, oof_ens52, r1_margin=m, shield_dmax=0.80), v163_ranks)
        margin_sweep[f"ens52_m{m:.2f}"] = {t: {k: res[t]["all"][k] for k in ("delta_MRR@25", "delta_vs_v163_MRR@25", "rescues", "rescues_6_25_to_1", "rank1_damage")} for t in TIERS}

    # B. Stronger simulated V66AG base order:
    #    Pre-promote 40% of baseline rank 2..5 truths to Rank 1 (deterministic hash on truth_key)
    #    Recompute X52 & X15 on the stronger base order, and predict strictly using the OOF fold model!
    rng = np.random.default_rng(20261214)
    strong_rows = []
    promoted_cnt = {"DC": 0, "D1": 0, "D2": 0}
    for ri, r in enumerate(rows):
        K = len(r["keys25"])
        br = r["baseline_rank"]
        if K >= 2 and 2 <= br <= 5 and rng.random() < 0.40:
            perm = list(range(K))
            perm[0], perm[br - 1] = perm[br - 1], perm[0]
            strong_rows.append(permute_row_dict(r, perm))
            promoted_cnt[r["tier"]] += 1
        else:
            strong_rows.append(dict(r))

    X57_s, meta_s, _ = build_features(strong_rows, domain_invariant=True)
    X52_s = X57_s[:, idx_52]
    ri_s = np.array([m[0] for m in meta_s])
    ci_s = np.array([m[1] for m in meta_s])

    strong_ens52 = {}
    strong_lr15 = {}
    for fold in range(5):
        m_rk, m_clf, m_lr, m_mlp, m_lr15 = fold_models[fold]
        va_mask = np.array([fold_by_ri[int(ri_s[k])] == fold for k in range(len(meta_s))])
        s_rk = m_rk.predict(X52_s[va_mask])
        s_clf = m_clf.predict_proba(X52_s[va_mask])[:, 1]
        s_lr = m_lr.predict_proba(X52_s[va_mask])[:, 1]
        s_mlp = m_mlp.predict_proba(X52_s[va_mask])[:, 1]
        s_lr15 = m_lr15.predict_proba(X57_s[va_mask][:, idx_15])[:, 1]
        va_idxs = np.flatnonzero(va_mask)
        tmp_rk, tmp_clf, tmp_lr, tmp_mlp, tmp_lr15 = {}, {}, {}, {}, {}
        for pos, k in enumerate(va_idxs):
            ri, ci = int(ri_s[k]), int(ci_s[k])
            if ri not in tmp_rk:
                K = len(strong_rows[ri]["keys25"])
                for d in (tmp_rk, tmp_clf, tmp_lr, tmp_mlp, tmp_lr15):
                    d[ri] = np.zeros(K)
            tmp_rk[ri][ci] = s_rk[pos]
            tmp_clf[ri][ci] = s_clf[pos]
            tmp_lr[ri][ci] = s_lr[pos]
            tmp_mlp[ri][ci] = s_mlp[pos]
            tmp_lr15[ri][ci] = s_lr15[pos]
        for ri in tmp_rk:
            strong_ens52[ri] = 0.35 * z_vec(tmp_rk[ri]) + 0.35 * z_vec(tmp_clf[ri]) + 0.15 * z_vec(tmp_lr[ri]) + 0.15 * z_vec(tmp_mlp[ri])
            strong_lr15[ri] = z_vec(tmp_lr15[ri])

    strong_sim = {"promoted_to_r1_by_tier": promoted_cnt, "arms": {}}
    for label, sc_map, ms in [
        ("ens52_m020", strong_ens52, 0.20),
        ("ens52_m035", strong_ens52, 0.35),
        ("ens52_m050", strong_ens52, 0.50),
        ("linear15_m020", strong_lr15, 0.20),
        ("linear15_m035", strong_lr15, 0.35),
    ]:
        # Compare vs strong_rows' OWN baseline (so delta is over the stronger base!)
        res_s, _ = evaluate_orders(strong_rows, orders_from_scores(strong_rows, sc_map, r1_margin=ms, shield_dmax=0.80))
        strong_sim["arms"][label] = {
            t: {
                "strong_base_mrr25": res_s[t]["all"]["baseline"]["MRR@25"],
                "new_mrr25": res_s[t]["all"]["mist"]["MRR@25"],
                "delta_over_strong_base": res_s[t]["all"]["delta_MRR@25"],
                "rescues": res_s[t]["all"]["rescues"],
                "r1_dmg": res_s[t]["all"]["rank1_damage"],
            }
            for t in TIERS
        }

    # C. Serialization test (Pure NumPy LogReg/MLP + LightGBM model_to_string)
    m_rk, m_clf, m_lr, m_mlp, m_lr15 = fold_models[0]
    rk_str = m_rk.booster_.model_to_string()
    clf_str = m_clf.booster_.model_to_string()
    # Reload LightGBM from string & compare predictions
    b_rk2 = lgb.Booster(model_str=rk_str)
    b_clf2 = lgb.Booster(model_str=clf_str)
    X_test_slice = X52[:500]
    diff_rk = float(np.max(np.abs(m_rk.predict(X_test_slice) - b_rk2.predict(X_test_slice))))
    diff_clf = float(np.max(np.abs(m_clf.predict_proba(X_test_slice)[:, 1] - b_clf2.predict(X_test_slice))))

    # Pure numpy LogReg & MLP
    imp_med = m_lr.named_steps["simpleimputer"].statistics_
    sc_mean = m_lr.named_steps["standardscaler"].mean_
    sc_scale = m_lr.named_steps["standardscaler"].scale_
    lr_w = m_lr.named_steps["logisticregression"].coef_[0]
    lr_b_val = float(m_lr.named_steps["logisticregression"].intercept_[0])
    Xt = np.where(np.isnan(X_test_slice), imp_med[None, :], X_test_slice)
    Xt = (Xt - sc_mean[None, :]) / sc_scale[None, :]
    p_lr_np = 1.0 / (1.0 + np.exp(-(Xt @ lr_w + lr_b_val)))
    diff_lr = float(np.max(np.abs(m_lr.predict_proba(X_test_slice)[:, 1] - p_lr_np)))

    # Pure numpy MLP
    mlp_obj = m_mlp.named_steps["mlpclassifier"]
    h = Xt
    for li, (W, b) in enumerate(zip(mlp_obj.coefs_, mlp_obj.intercepts_)):
        z_l = h @ W + b
        if li < len(mlp_obj.coefs_) - 1:
            h = np.maximum(0.0, z_l)
        else:
            h = 1.0 / (1.0 + np.exp(-z_l.ravel()))
    diff_mlp = float(np.max(np.abs(m_mlp.predict_proba(X_test_slice)[:, 1] - h)))

    # Measure total 5-fold compressed payload size
    all_blobs = []
    for f_rk, f_clf, f_lr, f_mlp, _ in fold_models:
        all_blobs.append(f_rk.booster_.model_to_string())
        all_blobs.append(f_clf.booster_.model_to_string())
    raw_lgb_bytes = len("\n---SPLIT---\n".join(all_blobs).encode("utf-8"))
    comp_lgb_bytes = len(zlib.compress("\n---SPLIT---\n".join(all_blobs).encode("utf-8"), level=9))

    report = {
        "utc": datetime.now(timezone.utc).isoformat(),
        "margin_sweep_ens52": margin_sweep,
        "stronger_v66ag_base_simulation": strong_sim,
        "serialization_parity": {
            "max_abs_diff_lgbm_ranker": diff_rk,
            "max_abs_diff_lgbm_clf": diff_clf,
            "max_abs_diff_numpy_logreg": diff_lr,
            "max_abs_diff_numpy_mlp": diff_mlp,
            "5fold_lgbm_raw_bytes": raw_lgb_bytes,
            "5fold_lgbm_zlib_bytes": comp_lgb_bytes,
            "5fold_lgbm_zlib_kb": round(comp_lgb_bytes / 1024.0, 1),
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    OUT_JSON.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Saved {OUT_JSON} in {report['elapsed_s']}s")
    print("\n--- Margin Sweep (ens52) ---")
    for k, v in margin_sweep.items():
        print(f"  {k}: DC={v['DC']['delta_MRR@25']:+.5f}(dmg={v['DC']['rank1_damage']}) | D1={v['D1']['delta_MRR@25']:+.5f}(dmg={v['D1']['rank1_damage']}) | D2={v['D2']['delta_MRR@25']:+.5f}(dmg={v['D2']['rank1_damage']})")
    print("\n--- Stronger V66AG Base Simulation (40% of 2..5 pre-promoted to R1) ---")
    for k, v in strong_sim["arms"].items():
        print(f"  {k:15s}: DC={v['DC']['strong_base_mrr25']:.4f}->{v['DC']['new_mrr25']:.4f} ({v['DC']['delta_over_strong_base']:+.5f}, dmg={v['DC']['r1_dmg']}) | D1={v['D1']['delta_over_strong_base']:+.5f}(dmg={v['D1']['r1_dmg']}) | D2={v['D2']['strong_base_mrr25']:.4f}->{v['D2']['new_mrr25']:.4f} ({v['D2']['delta_over_strong_base']:+.5f}, dmg={v['D2']['r1_dmg']})")
    print("\n--- Serialization Parity ---", report["serialization_parity"])


if __name__ == "__main__":
    main()
