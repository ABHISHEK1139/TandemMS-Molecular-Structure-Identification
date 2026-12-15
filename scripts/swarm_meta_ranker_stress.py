"""Critical Kaggle-transfer & feature-audit stress test for Rank-1 Unlock Meta-Ranker.

Checks:
1. Exact Kaggle Cell 40/41 input parity (d_max/library_max distribution, missingness, base_rank caveat).
2. Pure-signal 52-feat (dropping d_max/missingness indicators) & Ultra-clean 15-feat Linear/Logistic/Ridge
   vs 57-feat Ensemble.
3. Train=(D2 only) -> Evaluate OOF on DC and D1 across d_max bins (<0.30, 0.30-0.60, 0.60-0.80, >=0.80)
   and canopus_absent_212.
4. Permutation feature importance on OOF DC and D2.
5. Ultra-safe Rank-1 unlock operating points (minimizing rank1_damage for V66AG Kaggle transfer).
"""
from __future__ import annotations

import importlib.util
import json
import pickle
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pyarrow.parquet as pq
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

WORKTREE_ROOT = Path(__file__).resolve().parents[1]
MAIN_ROOT = Path(r"C:\Users\ak612\OneDrive\Desktop\kaggle\kaggle chemistry")
sys.path.insert(0, str(MAIN_ROOT))

from scripts.evaluate_mist_np_pair import paired  # noqa: E402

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
KAGGLE_EV_PATH = MAIN_ROOT / "artifacts" / "v161_local_frontier_audit_20261212" / "frozen_candidate_evidence.parquet"
OUT_JSON = MAIN_ROOT / "artifacts" / "validation" / "swarm_meta_ranker_stress_20261214.json"


def dmax_bin_summary(rows, orders_by_ri, v163_ranks_by_mid):
    bins = [("<0.30", lambda d: d < 0.30),
            ("0.30-0.60", lambda d: 0.30 <= d < 0.60),
            ("0.60-0.80", lambda d: 0.60 <= d < 0.80),
            (">=0.80", lambda d: d >= 0.80)]
    out = {}
    for t in TIERS:
        out[t] = {}
        for bname, pred_fn in bins:
            er = []
            for ri, r in enumerate(rows):
                if r["tier"] != t or not pred_fn(r["d_max"]):
                    continue
                keys = list(r["keys25"])
                K = len(keys)
                if K >= 2 and ri in orders_by_ri:
                    new_keys = [keys[i] for i in orders_by_ri[ri]]
                else:
                    new_keys = keys
                truth = r["truth_key"]
                rk = new_keys.index(truth) + 1 if truth in new_keys else (r["baseline_rank"] if r["baseline_rank"] > 25 else -1)
                er.append(dict(mid=r["mid"], baseline_rank=r["baseline_rank"], mist_rank=rk,
                               changed=(new_keys != keys), eligible=(K >= 2), stable=r["stable"], absent=r["absent"]))
            if not er:
                out[t][bname] = {"n": 0}
                continue
            st = paired(er)
            v_rr = np.array([1.0 / v163_ranks_by_mid[x["mid"]] if 1 <= v163_ranks_by_mid[x["mid"]] <= 25 else 0.0 for x in er])
            m_rr = np.array([1.0 / x["mist_rank"] if 1 <= x["mist_rank"] <= 25 else 0.0 for x in er])
            out[t][bname] = {
                "n": len(er),
                "base_mrr25": st["baseline"]["MRR@25"],
                "new_mrr25": st["mist"]["MRR@25"],
                "delta_vs_base": st["delta_MRR@25"],
                "delta_vs_v163": float(np.mean(m_rr - v_rr)),
                "rescues": st["rescues"],
                "rescues_6_25": int(sum(6 <= x["baseline_rank"] <= 25 and x["mist_rank"] == 1 for x in er)),
                "r1_dmg": st["rank1_damage"],
            }
    return out


def main():
    t0 = time.time()
    with CACHE_PATH.open("rb") as f:
        rows = pickle.load(f)
    v163_eval, v163_ranks = v163_reference_orders(rows)
    X57, meta, fnames57 = build_features(rows, domain_invariant=True)

    # 1. Input parity check against frozen_candidate_evidence.parquet (Kaggle V161/0.532 run)
    ev_df = pq.read_table(KAGGLE_EV_PATH, columns=["molecule_id", "library_max"]).to_pandas()
    lm_kag = ev_df.groupby("molecule_id")["library_max"].max().to_numpy()
    parity = {
        "kaggle_v161_n_mols": int(len(lm_kag)),
        "kaggle_libmax_lt_080": int((lm_kag < 0.80).sum()),
        "kaggle_libmax_ge_080": int((lm_kag >= 0.80).sum()),
        "kaggle_libmax_quantiles": [float(x) for x in np.quantile(lm_kag, [0.0, 0.25, 0.5, 0.75, 0.9])],
        "np_gate_by_tier": {},
    }
    for t in TIERS:
        tr = [r for r in rows if r["tier"] == t]
        dm = np.array([r["d_max"] for r in tr])
        parity["np_gate_by_tier"][t] = {
            "n": len(tr),
            "dmax_lt_080": int((dm < 0.80).sum()),
            "dmax_ge_080": int((dm >= 0.80).sum()),
            "has_cos8_lt_080": int(sum(r["has_tail"] for r in tr if r["d_max"] < 0.80)),
            "has_jn4_lt_080": int(sum(r["has_jn4"] for r in tr if r["d_max"] < 0.80)),
            "has_d2_lt_080": int(sum(len(r["keys25"]) >= 2 for r in tr if r["d_max"] < 0.80)),
            "dmax_quantiles": [float(x) for x in np.quantile(dm, [0.0, 0.25, 0.5, 0.75, 0.9])],
        }

    # 2. Define feature subsets:
    #    - 52-feat Pure Signal (drops d_max, dmax_ge_80, dmax_ge_825, has_cos8, n_jn4)
    #    - 15-feat Ultra-Clean Linear/Consensus
    drop_cols = {"d_max", "dmax_ge_80", "dmax_ge_825", "has_cos8", "n_jn4"}
    idx_52 = [i for i, fn in enumerate(fnames57) if fn not in drop_cols]
    cols_15 = [
        "is_r1", "log1p_rk0", "inv_rk1", "same_f_r1", "tan_r1",
        "cos8_w", "jn4_w", "d2_cos_z", "d2_tan_z", "sig_v163",
        "sig_diff_r1", "sig_r1_deficit", "frac_beat_r1", "min_diff_r1", "mean_diff_r1",
    ]
    idx_15 = [fnames57.index(c) for c in cols_15]
    X52 = X57[:, idx_52]
    X15 = X57[:, idx_15]

    lgb_rk_b = lambda: lgb.LGBMRanker(objective="lambdarank", n_estimators=250, learning_rate=0.03, num_leaves=15, min_child_samples=40, subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, random_state=42, verbose=-1, n_jobs=4)
    lgb_clf_b = lambda: lgb.LGBMClassifier(n_estimators=250, learning_rate=0.03, num_leaves=15, min_child_samples=40, subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, random_state=42, verbose=-1, n_jobs=4)
    lr_b = lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.2, max_iter=1000))
    ridge_b = lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=10.0))
    mlp_b = lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), alpha=0.2, max_iter=200, random_state=42, early_stopping=True))

    def run_ens(X_use, train_tiers=("DC", "D1", "D2")):
        p_rk, _ = cv_predict(rows, X_use, meta, lgb_rk_b, use_ranker=True, train_tiers=train_tiers)
        p_clf, _ = cv_predict(rows, X_use, meta, lgb_clf_b, use_ranker=False, train_tiers=train_tiers)
        p_lr, _ = cv_predict(rows, X_use, meta, lr_b, use_ranker=False, train_tiers=train_tiers)
        p_mlp, _ = cv_predict(rows, X_use, meta, mlp_b, use_ranker=False, train_tiers=train_tiers)
        return {ri: 0.35 * z_vec(p_rk[ri]) + 0.35 * z_vec(p_clf[ri]) + 0.15 * z_vec(p_lr[ri]) + 0.15 * z_vec(p_mlp[ri]) for ri in p_rk}

    print("Running 57-feat, 52-feat, 15-feat, and Train=(D2-only) stress checks...")
    p57 = run_ens(X57, ("DC", "D1", "D2"))
    p52 = run_ens(X52, ("DC", "D1", "D2"))
    p57_d2 = run_ens(X57, ("D2",))
    p52_d2 = run_ens(X52, ("D2",))
    p15_lr, _ = cv_predict(rows, X15, meta, lr_b, use_ranker=False, train_tiers=("DC", "D1", "D2"))
    p15_lr_d2, _ = cv_predict(rows, X15, meta, lr_b, use_ranker=False, train_tiers=("D2",))
    p15_lr_z = {ri: z_vec(v) for ri, v in p15_lr.items()}
    p15_lr_d2_z = {ri: z_vec(v) for ri, v in p15_lr_d2.items()}

    # 15-feat Ridge (custom 5-fold GroupKFold)
    ri_arr = np.array([m[0] for m in meta])
    ci_arr = np.array([m[1] for m in meta])
    y_arr = np.array([m[2] for m in meta], dtype=np.int32)
    grp_arr = np.array([m[4] for m in meta])
    oof_ridge = np.zeros(len(meta))
    for tr, va in GroupKFold(5).split(X15, y_arr, groups=grp_arr):
        m = ridge_b().fit(X15[tr], y_arr[tr])
        oof_ridge[va] = m.predict(X15[va])
    p15_ridge = {}
    for k in range(len(meta)):
        ri, ci = int(ri_arr[k]), int(ci_arr[k])
        if ri not in p15_ridge:
            p15_ridge[ri] = np.zeros(len(rows[ri]["keys25"]))
        p15_ridge[ri][ci] = oof_ridge[k]
    p15_ridge_z = {ri: z_vec(v) for ri, v in p15_ridge.items()}

    # Also test ultra-safe Rank-1 unlock (ensemble margin >= 0.4 AND frac_beat_r1 >= 0.60)
    orders_safe = {}
    for ri, r in enumerate(rows):
        K = len(r["keys25"])
        if K < 2 or ri not in p52:
            continue
        sc = p52[ri].copy()
        if r["d_max"] >= 0.80:
            orders_safe[ri] = [0] + sorted(range(1, K), key=lambda i: -sc[i])
        else:
            # Check frac_beat_r1 from X57
            sub_mask = (ri_arr == ri)
            fb = X57[sub_mask, fnames57.index("frac_beat_r1")]
            adj = sc.copy()
            adj[0] += 0.5
            for i in range(1, K):
                if fb[i] < 0.60:
                    adj[i] = min(adj[i], adj[0] - 1e-6)
            orders_safe[ri] = sorted(range(K), key=lambda i: -adj[i])

    arms = {}
    configs = {
        "ens57_margin_02": orders_from_scores(rows, p57, r1_margin=0.2, shield_dmax=0.80),
        "ens52_no_dmax_meta_margin_02": orders_from_scores(rows, p52, r1_margin=0.2, shield_dmax=0.80),
        "ens57_trainD2only_margin_02": orders_from_scores(rows, p57_d2, r1_margin=0.2, shield_dmax=0.80),
        "ens52_trainD2only_margin_02": orders_from_scores(rows, p52_d2, r1_margin=0.2, shield_dmax=0.80),
        "linear15_logreg_margin_02": orders_from_scores(rows, p15_lr_z, r1_margin=0.2, shield_dmax=0.80),
        "linear15_logreg_trainD2only_margin_02": orders_from_scores(rows, p15_lr_d2_z, r1_margin=0.2, shield_dmax=0.80),
        "linear15_ridge_margin_02": orders_from_scores(rows, p15_ridge_z, r1_margin=0.2, shield_dmax=0.80),
        "ens52_ultrasafe_m05_fb60": orders_safe,
    }
    for name, ord_map in configs.items():
        ev_res, _ = evaluate_orders(rows, ord_map, v163_ranks)
        arms[name] = {
            "slices": ev_res,
            "dmax_bins": dmax_bin_summary(rows, ord_map, v163_ranks),
        }

    # 3. Permutation importance on OOF DC and D2 for 52-feat LGBMRanker (using a single trained-on-folds model)
    print("Computing permutation importance on OOF DC & D2...")
    gkf = GroupKFold(5)
    fold_models = []
    val_indices_by_fold = []
    for tr, va in gkf.split(X52, y_arr, groups=grp_arr):
        ord_tr = np.argsort(ri_arr[tr], kind="stable")
        X_tr, y_tr, r_tr = X52[tr][ord_tr], y_arr[tr][ord_tr], ri_arr[tr][ord_tr]
        _, cnts = np.unique(r_tr, return_counts=True)
        m = lgb_rk_b().fit(X_tr, y_tr, group=cnts)
        fold_models.append(m)
        val_indices_by_fold.append(va)

    def eval_perm(X_mat):
        oof = np.zeros(len(meta))
        for m, va in zip(fold_models, val_indices_by_fold):
            oof[va] = m.predict(X_mat[va])
        p_by_ri = {}
        for k in range(len(meta)):
            ri, ci = int(ri_arr[k]), int(ci_arr[k])
            if ri not in p_by_ri:
                p_by_ri[ri] = np.zeros(len(rows[ri]["keys25"]))
            p_by_ri[ri][ci] = oof[k]
        ord_map = orders_from_scores(rows, p_by_ri, r1_margin=0.3, shield_dmax=0.80)
        deltas = {}
        for t in ("DC", "D2"):
            base_sum, new_sum, cnt = 0.0, 0.0, 0
            for ri, r in enumerate(rows):
                if r["tier"] != t:
                    continue
                cnt += 1
                br = r["baseline_rank"]
                base_sum += (1.0 / br) if 1 <= br <= 25 else 0.0
                keys = r["keys25"]
                if len(keys) >= 2 and ri in ord_map:
                    new_keys = [keys[i] for i in ord_map[ri]]
                else:
                    new_keys = keys
                rk = new_keys.index(r["truth_key"]) + 1 if r["truth_key"] in new_keys else (br if br > 25 else -1)
                new_sum += (1.0 / rk) if 1 <= rk <= 25 else 0.0
            deltas[t] = (new_sum - base_sum) / cnt
        return deltas["DC"], deltas["D2"]

    base_dc, base_d2 = eval_perm(X52)
    rng = np.random.default_rng(42)
    perm_imp = []
    fnames52 = [fnames57[i] for i in idx_52]
    for col_j, fn in enumerate(fnames52):
        Xp = X52.copy()
        Xp[:, col_j] = rng.permutation(Xp[:, col_j])
        p_dc, p_d2 = eval_perm(Xp)
        perm_imp.append({
            "feature": fn,
            "drop_DC_mrr": float(base_dc - p_dc),
            "drop_D2_mrr": float(base_d2 - p_d2),
            "mean_drop": float(0.5 * ((base_dc - p_dc) + (base_d2 - p_d2))),
        })
    perm_imp.sort(key=lambda x: -x["mean_drop"])

    # Also logreg 15-feat coefficients (averaged across 5 folds)
    coefs = []
    for tr, _ in gkf.split(X15, y_arr, groups=grp_arr):
        pipe = lr_b().fit(X15[tr], y_arr[tr])
        coefs.append(pipe.named_steps["logisticregression"].coef_[0])
    mean_coef = np.mean(coefs, axis=0)
    lr15_weights = [{"feature": c, "coef": float(w)} for c, w in sorted(zip(cols_15, mean_coef), key=lambda x: -abs(x[1]))]

    out = {
        "utc": datetime.now(timezone.utc).isoformat(),
        "input_parity": parity,
        "arms": arms,
        "permutation_importance_top20": perm_imp[:20],
        "linear15_logreg_coefficients": lr15_weights,
        "elapsed_s": round(time.time() - t0, 1),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Saved {OUT_JSON} in {out['elapsed_s']}s\n")
    for name, a in arms.items():
        dc, d1, d2 = a["slices"]["DC"]["all"], a["slices"]["D1"]["all"], a["slices"]["D2"]["all"]
        print(
            f"{name:36s} | DC={dc['delta_MRR@25']:+.5f} (v163 {dc['delta_vs_v163_MRR@25']:+.5f}, dmg={dc['rank1_damage']:2d}) "
            f"| D1={d1['delta_MRR@25']:+.5f} (v163 {d1['delta_vs_v163_MRR@25']:+.5f}, dmg={d1['rank1_damage']:2d}) "
            f"| D2={d2['delta_MRR@25']:+.5f} (v163 {d2['delta_vs_v163_MRR@25']:+.5f}, dmg={d2['rank1_damage']:2d})"
        )
    print("\nTop 15 Permutation Importances (52-feat LGBMRanker):")
    for row in perm_imp[:15]:
        print(f"  {row['feature']:22s}: drop_DC={row['drop_DC_mrr']:+.5f}, drop_D2={row['drop_D2_mrr']:+.5f}")


if __name__ == "__main__":
    main()
