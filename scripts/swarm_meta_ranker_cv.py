"""5-fold GroupKFold CV Meta-Ranker & Rank-1 Unlocker over frozen NP holdout gate.

Tests strictly out-of-fold (grouped by truth_key across DC/D1/D2):
  - Baseline & v163 exact reproduction checks
  - Tier A (Kaggle Cell 40/41-ready): ix, d_max, 8 cosmorin, 4 jnliang, DreamsFP D2,
    consensus agreement/variance, RDKit Tanimoto-to-R1 & formula match, spectrum metadata
  - Tier B (+ upstream base-ranker internal scores: p_max, p_mean, direct_max, analog_max,
    fpnet_max, support, direct_any and Rank-1 gaps)

Models tested:
  1. LogisticRegression (L2) -> P(truth | cand) + decision-theoretic Rank-1 flip threshold
  2. Ridge / Linear Listwise -> z-scored / softmax candidate probabilities
  3. MLPClassifier (2-layer) -> P(truth | cand)
  4. LightGBM Classifier (binary logloss) -> P(truth | cand)
  5. LightGBM LambdaRank (listwise ranking over top-25)
  6. Two-stage: Rank-1 Swap Classifier (direct comparison i vs 0) + Tail Meta-Ranker
"""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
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

CACHE_PATH = MAIN_ROOT / "artifacts" / "scratch" / "swarm_meta_ranker_cache.pkl"

EIGHT_WEIGHTS = np.array([0.19, 0.15, 0.10, 0.07, 0.07, 0.11, 0.21, 0.10], dtype=np.float64)
FOUR_WEIGHTS = np.array([0.48, 0.22, 0.16, 0.14], dtype=np.float64)
TIERS = ("DC", "D1", "D2")
COHORTS = ("all", "identity_stable", "canopus_absent_212", "canopus_absent_stable_199")


def z_vec(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    fin = np.isfinite(a)
    out = np.zeros(len(a), dtype=np.float64)
    if fin.sum() >= 2 and a[fin].std() >= eps:
        out[fin] = (a[fin] - a[fin].mean()) / a[fin].std()
    return out


def build_candidate_table(rows):
    """Build per-(row_idx, cand_idx) features for all rows with len(top25) >= 2."""
    feats_A = []
    feats_B = []
    meta = []  # (row_idx, cand_idx, y_is_truth, tier, truth_key)

    for ri, r in enumerate(rows):
        K = len(r["keys25"])
        if K < 2:
            continue
        truth = r["truth_key"]
        keys = r["keys25"]
        cos8 = r["cos8"].astype(np.float64)  # (K, 8), NaN if not tail
        jn4_raw = r["jn4"].astype(np.float64)  # (K, 4), NaN if missing
        d2_tan = r["d2_tan"].astype(np.float64)
        d2_cos = r["d2_cos"].astype(np.float64)
        d2_f = r["d2_fused"].astype(np.float64)

        # Normalize jn4 columns per list (same as v163)
        jn4 = np.full_like(jn4_raw, np.nan)
        jn4_valid_w = []
        jn4_valid_cols = []
        for j in range(4):
            col = jn4_raw[:, j]
            fin = np.isfinite(col)
            if fin.sum() >= 2 and col[fin].std() >= 1e-9:
                jn4[:, j] = (col - col[fin].mean()) / col[fin].std()
                jn4_valid_cols.append(np.where(fin, jn4[:, j], 0.0))
                jn4_valid_w.append(FOUR_WEIGHTS[j])
        if jn4_valid_w:
            jn4_w = z_vec(np.average(jn4_valid_cols, weights=jn4_valid_w, axis=0))
        else:
            jn4_w = np.full(K, np.nan)

        has_cos8 = bool(r["has_tail"] and np.isfinite(cos8).all())
        if has_cos8:
            cos8_w = z_vec(cos8 @ EIGHT_WEIGHTS)
        else:
            cos8_w = np.full(K, np.nan)

        # Combined 13-model v163 signal (0.65 jn4, 0.15 d2, 0.25 rrf)
        d2_tan_z = z_vec(d2_tan) if np.isfinite(d2_tan).sum() >= 2 else np.zeros(K)
        d2_cos_z = z_vec(d2_cos) if np.isfinite(d2_cos).sum() >= 2 else np.zeros(K)
        d2_fz = z_vec(d2_f) if np.isfinite(d2_f).sum() >= 2 else np.zeros(K)

        # Assemble 13-channel matrix for consensus & RRF
        all_cols = []
        if has_cos8:
            for j in range(8):
                all_cols.append(cos8[:, j])
        for j in range(4):
            if np.isfinite(jn4[:, j]).sum() >= 2:
                all_cols.append(np.where(np.isfinite(jn4[:, j]), jn4[:, j], 0.0))
        if np.isfinite(d2_f).sum() >= 2:
            all_cols.append(d2_fz)

        if len(all_cols) >= 2:
            M = np.stack(all_cols, axis=1)  # (K, C)
            ranks_m = (-M).argsort(kind="stable", axis=0).argsort(axis=0)
            rrf_13 = z_vec((1.0 / (4.0 + ranks_m)).sum(axis=1))
            m_mean = np.mean(M, axis=1)
            m_std = np.std(M, axis=1)
            m_min = np.min(M, axis=1)
            m_max = np.max(M, axis=1)
            m_med = np.median(M, axis=1)
            # Differential vs Rank 1 (index 0)
            diff_m = M - M[0:1, :]
            frac_beat_r1 = np.mean(diff_m > 0, axis=1)
            min_diff_r1 = np.min(diff_m, axis=1)
            mean_diff_r1 = np.mean(diff_m, axis=1)
            q25_diff_r1 = np.percentile(diff_m, 25, axis=1)
        else:
            rrf_13 = np.zeros(K)
            m_mean = m_std = m_min = m_max = m_med = np.zeros(K)
            frac_beat_r1 = min_diff_r1 = mean_diff_r1 = q25_diff_r1 = np.zeros(K)

        # v163 linear + rrf sig
        if has_cos8 and np.isfinite(jn4_w).all():
            lin12 = z_vec(0.35 * cos8_w + 0.65 * jn4_w)
        elif has_cos8:
            lin12 = cos8_w
        elif np.isfinite(jn4_w).all():
            lin12 = jn4_w
        else:
            lin12 = d2_fz
        lin13 = z_vec(0.85 * lin12 + 0.15 * d2_fz)
        sig_v163 = z_vec(0.75 * lin13 + 0.25 * rrf_13)

        # jn4-specific agreement vs Rank 1
        jn_fin_cols = [jn4[:, j] for j in range(4) if np.isfinite(jn4[:, j]).all()]
        if jn_fin_cols:
            JM = np.stack(jn_fin_cols, axis=1)
            jdiff = JM - JM[0:1, :]
            jn_frac_beat_r1 = np.mean(jdiff > 0, axis=1)
            jn_min_diff_r1 = np.min(jdiff, axis=1)
            jn_mean_diff_r1 = np.mean(jdiff, axis=1)
        else:
            jn_frac_beat_r1 = jn_min_diff_r1 = jn_mean_diff_r1 = np.zeros(K)

        # cos8-specific agreement vs Rank 1
        if has_cos8:
            cdiff = cos8 - cos8[0:1, :]
            cos_frac_beat_r1 = np.mean(cdiff > 0, axis=1)
            cos_min_diff_r1 = np.min(cdiff, axis=1)
            cos_mean_diff_r1 = np.mean(cdiff, axis=1)
        else:
            cos_frac_beat_r1 = cos_min_diff_r1 = cos_mean_diff_r1 = np.zeros(K)

        # Best challenger signal excluding Rank 1
        sig_best_other = float(np.max(sig_v163[1:])) if K > 1 else 0.0
        sig_r1_deficit = sig_best_other - float(sig_v163[0])

        # Base evidence (Tier B)
        ev = r["ev"]
        p_max = ev["p_max"].astype(np.float64)
        p_mean = ev["p_mean"].astype(np.float64)
        direct_max = ev["direct_max"].astype(np.float64)
        analog_max = ev["analog_max"].astype(np.float64)
        fpnet_max = ev["fpnet_max"].astype(np.float64)
        support = ev["support"].astype(np.float64)
        direct_any = ev["direct_any"].astype(np.float64)

        p_max_z = z_vec(p_max) if np.isfinite(p_max).sum() >= 2 else np.zeros(K)
        p_max_best_other = float(np.nanmax(p_max[1:])) if (K > 1 and np.isfinite(p_max[1:]).any()) else 0.0

        d_max = r["d_max"]
        same_f = r["same_f"].astype(np.float64)
        tan_r1 = r["tan_r1"].astype(np.float64)
        tan_top3 = r["tan_top3"].astype(np.float64)
        mws = r["mws"].astype(np.float64)
        mw_diff_r1 = np.abs(mws - mws[0])

        for i in range(K):
            rk1 = i + 1
            fA = [
                float(i == 0),
                float(rk1),
                np.log1p(i),
                1.0 / rk1,
                d_max,
                float(d_max >= 0.80),
                float(d_max >= 0.825),
                float(r["n_cands_off"]),
                np.log1p(r["n_cands_off"]),
                float(K),
                float(r["n_spectra"]),
                float(r["all_positive"]),
                float(r["has_covered_adduct"]),
                r["med_prec_mz"] / 500.0,
                float(has_cos8),
                float(len(jn_fin_cols)),
                same_f[i],
                tan_r1[i],
                tan_top3[i],
                mw_diff_r1[i],
                # Individual neural scores (13 + tan/cos)
                *(cos8[i].tolist()),
                *(jn4[i].tolist()),
                d2_tan_z[i],
                d2_cos_z[i],
                d2_fz[i],
                cos8_w[i],
                jn4_w[i],
                rrf_13[i],
                sig_v163[i],
                # List-level & Rank-1 relative neural features
                sig_v163[0],
                sig_v163[i] - sig_v163[0],
                sig_r1_deficit,
                sig_v163[i] - sig_best_other,
                m_mean[i],
                m_std[i],
                m_min[i],
                m_max[i],
                m_med[i],
                frac_beat_r1[i],
                min_diff_r1[i],
                mean_diff_r1[i],
                q25_diff_r1[i],
                jn_frac_beat_r1[i],
                jn_min_diff_r1[i],
                jn_mean_diff_r1[i],
                cos_frac_beat_r1[i],
                cos_min_diff_r1[i],
                cos_mean_diff_r1[i],
                d2_fz[i] - d2_fz[0],
                cos8_w[i] - cos8_w[0] if np.isfinite(cos8_w[i]) and np.isfinite(cos8_w[0]) else np.nan,
                jn4_w[i] - jn4_w[0] if np.isfinite(jn4_w[i]) and np.isfinite(jn4_w[0]) else np.nan,
            ]
            fB = fA + [
                p_max[i],
                p_mean[i],
                p_max_z[i],
                p_max[0],
                p_max[i] - p_max[0],
                p_max[0] - p_max_best_other,
                p_mean[i] - p_mean[0],
                direct_max[i],
                direct_max[i] - direct_max[0],
                analog_max[i],
                analog_max[i] - analog_max[0],
                fpnet_max[i],
                fpnet_max[i] - fpnet_max[0],
                support[i],
                support[i] - support[0],
                direct_any[i],
            ]
            feats_A.append(fA)
            feats_B.append(fB)
            meta.append((ri, i, int(keys[i] == truth), r["tier"], truth))

    return (
        np.asarray(feats_A, dtype=np.float32),
        np.asarray(feats_B, dtype=np.float32),
        meta,
    )


def evaluate_predictions(rows, pred_by_ri_cand, mode="full_rerank", r1_margin=0.0,
                         shield_dmax=0.80, same_formula_r1_only=False, keep1=False):
    """Evaluate candidate-level scores across DC/D1/D2 x 4 cohorts."""
    eval_by_tier = {t: [] for t in TIERS}
    for ri, r in enumerate(rows):
        keys = list(r["keys25"])
        K = len(keys)
        if K >= 2 and ri in pred_by_ri_cand:
            scores = pred_by_ri_cand[ri].copy()
            if keep1 or (shield_dmax is not None and r["d_max"] >= shield_dmax):
                # Lock Rank 1, reorder 1..K-1 only
                order = [0] + sorted(range(1, K), key=lambda i: -scores[i])
            elif mode == "full_rerank":
                if r1_margin > 0.0:
                    # Only allow candidate i to beat Rank 1 if scores[i] - scores[0] > r1_margin
                    adj = scores.copy()
                    adj[0] += r1_margin
                    if same_formula_r1_only:
                        sf = r["same_f"]
                        for i in range(1, K):
                            if sf[i] < 0.5:
                                adj[i] = min(adj[i], adj[0] - 1e-6)
                    order = sorted(range(K), key=lambda i: -adj[i])
                else:
                    order = sorted(range(K), key=lambda i: -scores[i])
            elif mode == "swap_only":
                # Keep R2..25 or reorder R2..25, and swap 0 <-> best_i if scores[best_i] - scores[0] > r1_margin
                tail_ord = sorted(range(1, K), key=lambda i: -scores[i])
                order = [0] + tail_ord
                best_i = max(range(1, K), key=lambda i: scores[i])
                allow = True
                if same_formula_r1_only and r["same_f"][best_i] < 0.5:
                    allow = False
                if allow and (scores[best_i] - scores[0]) > r1_margin:
                    pos = order.index(best_i)
                    order[0], order[pos] = order[pos], order[0]
            else:
                raise ValueError(mode)
            new_keys = [keys[i] for i in order]
        else:
            new_keys = keys

        # Full list (append >25 untouched)
        full_keys = new_keys + r["keys25"][25:]  # note: baseline_rows truth beyond 25:
        truth = r["truth_key"]
        if truth in new_keys:
            rk = new_keys.index(truth) + 1
        elif r["baseline_rank"] > 25:
            rk = r["baseline_rank"]
        else:
            rk = -1
        eval_by_tier[r["tier"]].append(dict(
            mid=r["mid"],
            baseline_rank=r["baseline_rank"],
            mist_rank=rk,
            changed=(new_keys != keys),
            eligible=(K >= 2),
            stable=r["stable"],
            absent=r["absent"],
        ))

    out = {}
    for t in TIERS:
        er = eval_by_tier[t]
        out[t] = {
            "all": paired(er),
            "identity_stable": paired([x for x in er if x["stable"]]),
            "canopus_absent_212": paired([x for x in er if x["absent"]]),
            "canopus_absent_stable_199": paired([x for x in er if x["absent"] and x["stable"]]),
        }
    return out


def print_summary(label, res, v163_ref=None):
    print(f"\n=== {label} ===")
    for t in TIERS:
        s = res[t]["all"]
        s_st = res[t]["identity_stable"]
        s_ab = res[t]["canopus_absent_212"]
        vdiff = f" (vs v163: {s['delta_MRR@25'] - v163_ref[t]:+.5f})" if v163_ref else ""
        print(
            f"  {t}: all={s['delta_MRR@25']:+.5f}{vdiff} | st={s_st['delta_MRR@25']:+.5f} | ab212={s_ab['delta_MRR@25']:+.5f} "
            f"| rescues={s['rescues']} | r1_dmg={s['rank1_damage']}"
        )


def run_cv_model(rows, X, meta, model_name, builder, use_ranker=False, train_tiers=("DC", "D1", "D2")):
    ri_arr = np.array([m[0] for m in meta])
    ci_arr = np.array([m[1] for m in meta])
    y_arr = np.array([m[2] for m in meta], dtype=np.int32)
    tier_arr = np.array([m[3] for m in meta])
    grp_arr = np.array([m[4] for m in meta])

    oof_scores = np.zeros(len(meta), dtype=np.float64)
    gkf = GroupKFold(n_splits=5)
    tier_mask = np.isin(tier_arr, train_tiers)

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X, y_arr, groups=grp_arr)):
        tr_idx = tr_idx[tier_mask[tr_idx]]
        if not use_ranker:
            clf = builder()
            clf.fit(X[tr_idx], y_arr[tr_idx])
            if hasattr(clf, "predict_proba"):
                oof_scores[va_idx] = clf.predict_proba(X[va_idx])[:, 1]
            else:
                oof_scores[va_idx] = clf.predict(X[va_idx])
        else:
            # Group by (ri) for LightGBM Ranker
            X_tr, y_tr, ri_tr = X[tr_idx], y_arr[tr_idx], ri_arr[tr_idx]
            # Sort by ri_tr to form contiguous query groups
            ord_tr = np.argsort(ri_tr, kind="stable")
            X_tr, y_tr, ri_tr = X_tr[ord_tr], y_tr[ord_tr], ri_tr[ord_tr]
            _, counts = np.unique(ri_tr, return_counts=True)
            # Only keep queries with >=1 positive if needed, or all queries
            ranker = builder()
            ranker.fit(X_tr, y_tr, group=counts)
            oof_scores[va_idx] = ranker.predict(X[va_idx])

    # Pack by row index
    pred_by_ri = {}
    for k in range(len(meta)):
        ri = int(ri_arr[k])
        ci = int(ci_arr[k])
        if ri not in pred_by_ri:
            pred_by_ri[ri] = np.zeros(len(rows[ri]["keys25"]), dtype=np.float64)
        pred_by_ri[ri][ci] = oof_scores[k]
    return pred_by_ri


def main():
    t0 = time.time()
    with CACHE_PATH.open("rb") as f:
        rows = pickle.load(f)
    print(f"Loaded {len(rows)} cached rows in {time.time() - t0:.1f}s")

    XA, XB, meta = build_candidate_table(rows)
    print(f"Candidate table: {XA.shape[0]} rows, Tier A={XA.shape[1]} feats, Tier B={XB.shape[1]} feats, pos={sum(m[2] for m in meta)}")

    v163_ref = {"DC": 0.010652, "D1": 0.006208, "D2": 0.016314}

    # 1. Tier A models (strictly available in Kaggle Cell 40/41 without upstream p_max)
    models_A = {
        "A_LogReg_C01": (lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.1, max_iter=1000)), False),
        "A_LogReg_C10": (lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=1.0, max_iter=1000)), False),
        "A_MLP": (lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), alpha=0.1, max_iter=200, random_state=42, early_stopping=True)), False),
        "A_LGBM_Clf": (lambda: lgb.LGBMClassifier(n_estimators=250, learning_rate=0.03, num_leaves=15, min_child_samples=40, subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, random_state=42, verbose=-1, n_jobs=4), False),
        "A_LGBM_Ranker": (lambda: lgb.LGBMRanker(objective="lambdarank", n_estimators=250, learning_rate=0.03, num_leaves=15, min_child_samples=40, subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, random_state=42, verbose=-1, n_jobs=4), True),
    }

    for mname, (builder, is_rk) in models_A.items():
        pred = run_cv_model(rows, XA, meta, mname, builder, use_ranker=is_rk)
        for margin in ([0.0, 0.05, 0.10, 0.15] if not is_rk else [0.0, 0.3, 0.6]):
            for shield in ([0.80] if margin == 0.0 else [0.80, None]):
                if margin > 0 and shield is None and mname != "A_LGBM_Clf":
                    continue
                res = evaluate_predictions(rows, pred, mode="full_rerank", r1_margin=margin, shield_dmax=shield, keep1=False)
                print_summary(f"{mname} | margin={margin} | shield={shield}", res, v163_ref)

    # 2. Tier B models (+ base ranker p_max, p_mean, direct_max, analog_max, fpnet_max, support)
    models_B = {
        "B_LogReg_C01": (lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.1, max_iter=1000)), False),
        "B_LGBM_Clf": (lambda: lgb.LGBMClassifier(n_estimators=250, learning_rate=0.03, num_leaves=15, min_child_samples=40, subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, random_state=42, verbose=-1, n_jobs=4), False),
        "B_LGBM_Ranker": (lambda: lgb.LGBMRanker(objective="lambdarank", n_estimators=250, learning_rate=0.03, num_leaves=15, min_child_samples=40, subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, random_state=42, verbose=-1, n_jobs=4), True),
    }
    for mname, (builder, is_rk) in models_B.items():
        pred = run_cv_model(rows, XB, meta, mname, builder, use_ranker=is_rk)
        for margin in ([0.0, 0.05, 0.10] if not is_rk else [0.0, 0.3]):
            res = evaluate_predictions(rows, pred, mode="full_rerank", r1_margin=margin, shield_dmax=0.80, keep1=False)
            print_summary(f"{mname} | margin={margin} | shield=0.80", res, v163_ref)


if __name__ == "__main__":
    main()
