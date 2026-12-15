"""Ablation & Cross-Tier Generalization Audit for Swarm Meta-Ranker (Tier A).

Tests:
1. Domain-invariant Tier A features (no med_prec_mz, n_spectra, n_cands_off, has_covered_adduct)
   vs full Tier A features.
2. Cross-tier generalization (Train on DC+D2 only -> OOF/eval on D1; Train on D2 only -> eval on DC, D1).
3. Decomposition: Meta-Ranker with KEEP1=True vs Rank-1 Unlocked (full 1..25 vs swap-only).
4. Calibrated Ensemble (LGBM_Ranker + LGBM_Clf + LogReg + MLP) & margin sweep.
5. Paired bootstrap 95% CIs vs Baseline and vs v163 across all 12 slices (3 tiers x 4 cohorts).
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
from sklearn.linear_model import LogisticRegression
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


def build_features(rows, domain_invariant: bool = True):
    feats = []
    meta = []
    feat_names = None

    for ri, r in enumerate(rows):
        K = len(r["keys25"])
        if K < 2:
            continue
        truth = r["truth_key"]
        keys = r["keys25"]
        cos8 = r["cos8"].astype(np.float64)
        jn4_raw = r["jn4"].astype(np.float64)
        d2_tan = r["d2_tan"].astype(np.float64)
        d2_cos = r["d2_cos"].astype(np.float64)
        d2_f = r["d2_fused"].astype(np.float64)

        jn4 = np.full_like(jn4_raw, np.nan)
        jn4_valid_w, jn4_valid_cols = [], []
        for j in range(4):
            col = jn4_raw[:, j]
            fin = np.isfinite(col)
            if fin.sum() >= 2 and col[fin].std() >= 1e-9:
                jn4[:, j] = (col - col[fin].mean()) / col[fin].std()
                jn4_valid_cols.append(np.where(fin, jn4[:, j], 0.0))
                jn4_valid_w.append(FOUR_WEIGHTS[j])
        jn4_w = z_vec(np.average(jn4_valid_cols, weights=jn4_valid_w, axis=0)) if jn4_valid_w else np.full(K, np.nan)

        has_cos8 = bool(r["has_tail"] and np.isfinite(cos8).all())
        cos8_w = z_vec(cos8 @ EIGHT_WEIGHTS) if has_cos8 else np.full(K, np.nan)

        d2_tan_z = z_vec(d2_tan) if np.isfinite(d2_tan).sum() >= 2 else np.zeros(K)
        d2_cos_z = z_vec(d2_cos) if np.isfinite(d2_cos).sum() >= 2 else np.zeros(K)
        d2_fz = z_vec(d2_f) if np.isfinite(d2_f).sum() >= 2 else np.zeros(K)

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
            M = np.stack(all_cols, axis=1)
            ranks_m = (-M).argsort(kind="stable", axis=0).argsort(axis=0)
            rrf_13 = z_vec((1.0 / (4.0 + ranks_m)).sum(axis=1))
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
            lin12 = z_vec(0.35 * cos8_w + 0.65 * jn4_w)
        elif has_cos8:
            lin12 = cos8_w
        elif np.isfinite(jn4_w).all():
            lin12 = jn4_w
        else:
            lin12 = d2_fz
        lin13 = z_vec(0.85 * lin12 + 0.15 * d2_fz)
        sig_v163 = z_vec(0.75 * lin13 + 0.25 * rrf_13)

        # Also compute best-of-others gap & second-best gap for candidate vs pool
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

        d_max = r["d_max"]
        same_f = r["same_f"].astype(np.float64)
        tan_r1 = r["tan_r1"].astype(np.float64)
        tan_top3 = r["tan_top3"].astype(np.float64)
        mws = r["mws"].astype(np.float64)
        mw_diff_r1 = np.abs(mws - mws[0])

        if feat_names is None:
            feat_names = [
                "is_r1", "rk1", "log1p_rk0", "inv_rk1", "d_max", "dmax_ge_80", "dmax_ge_825",
                "top25_len", "same_f_r1", "tan_r1", "tan_top3", "mw_diff_r1",
                *[f"cos8_{j}" for j in range(8)],
                *[f"jn4_{j}" for j in range(4)],
                "d2_tan_z", "d2_cos_z", "d2_fz",
                "cos8_w", "jn4_w", "rrf_13", "sig_v163",
                "sig_r1_val", "sig_diff_r1", "sig_r1_deficit", "sig_diff_best_other",
                "sig_gap_top1", "sig_gap_top2",
                "m_mean", "m_std", "m_min", "m_max", "m_med",
                "frac_beat_r1", "min_diff_r1", "mean_diff_r1", "q25_diff_r1",
                "jn_frac_beat_r1", "jn_min_diff_r1", "jn_mean_diff_r1",
                "cos_frac_beat_r1", "cos_min_diff_r1", "cos_mean_diff_r1",
                "d2_diff_r1", "cos8w_diff_r1", "jn4w_diff_r1",
                "has_cos8", "n_jn4",
            ]
            if not domain_invariant:
                feat_names += ["n_cands_off", "log1p_ncands", "n_spectra", "all_positive", "has_covered_adduct", "med_prec_mz"]

        for i in range(K):
            rk1 = i + 1
            row_f = [
                float(i == 0), float(rk1), np.log1p(i), 1.0 / rk1,
                d_max, float(d_max >= 0.80), float(d_max >= 0.825),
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
                float(has_cos8), float(len(jn_fin_cols)),
            ]
            if not domain_invariant:
                row_f += [
                    float(r["n_cands_off"]), np.log1p(r["n_cands_off"]),
                    float(r["n_spectra"]), float(r["all_positive"]),
                    float(r["has_covered_adduct"]), r["med_prec_mz"] / 500.0,
                ]
            feats.append(row_f)
            meta.append((ri, i, int(keys[i] == truth), r["tier"], truth))

    return np.asarray(feats, dtype=np.float32), meta, feat_names


def evaluate(rows, pred_by_ri, r1_margin=0.0, shield_dmax=0.80, keep1=False,
             same_formula_r1_only=False, dmax_r1_lock_only=True):
    eval_by_tier = {t: [] for t in TIERS}
    for ri, r in enumerate(rows):
        keys = list(r["keys25"])
        K = len(keys)
        if K >= 2 and ri in pred_by_ri:
            sc = pred_by_ri[ri].copy()
            if keep1 or (shield_dmax is not None and r["d_max"] >= shield_dmax):
                order = [0] + sorted(range(1, K), key=lambda i: -sc[i])
            else:
                adj = sc.copy()
                if r1_margin != 0.0:
                    adj[0] += r1_margin
                if same_formula_r1_only:
                    for i in range(1, K):
                        if r["same_f"][i] < 0.5:
                            adj[i] = min(adj[i], adj[0] - 1e-6)
                order = sorted(range(K), key=lambda i: -adj[i])
            new_keys = [keys[i] for i in order]
        else:
            new_keys = keys
        truth = r["truth_key"]
        rk = new_keys.index(truth) + 1 if truth in new_keys else (r["baseline_rank"] if r["baseline_rank"] > 25 else -1)
        eval_by_tier[r["tier"]].append(dict(
            mid=r["mid"], baseline_rank=r["baseline_rank"], mist_rank=rk,
            changed=(new_keys != keys), eligible=(K >= 2), stable=r["stable"], absent=r["absent"],
        ))
    out = {}
    for t in TIERS:
        er = eval_by_tier[t]
        out[t] = {c: paired(er if c == "all" else [x for x in er if (
            x["stable"] if c == "identity_stable" else (x["absent"] if c == "canopus_absent_212" else x["absent"] and x["stable"])
        )]) for c in COHORTS}
    return out


def cv_predict(rows, X, meta, builder, use_ranker=False, train_tiers=("DC", "D1", "D2")):
    ri_arr = np.array([m[0] for m in meta])
    ci_arr = np.array([m[1] for m in meta])
    y_arr = np.array([m[2] for m in meta], dtype=np.int32)
    tier_arr = np.array([m[3] for m in meta])
    grp_arr = np.array([m[4] for m in meta])

    oof = np.zeros(len(meta), dtype=np.float64)
    gkf = GroupKFold(n_splits=5)
    tier_mask = np.isin(tier_arr, train_tiers)
    importances = []

    for tr_idx, va_idx in gkf.split(X, y_arr, groups=grp_arr):
        tr_idx = tr_idx[tier_mask[tr_idx]]
        if not use_ranker:
            clf = builder()
            clf.fit(X[tr_idx], y_arr[tr_idx])
            oof[va_idx] = clf.predict_proba(X[va_idx])[:, 1]
            if hasattr(clf, "feature_importances_"):
                importances.append(clf.feature_importances_)
        else:
            X_tr, y_tr, ri_tr = X[tr_idx], y_arr[tr_idx], ri_arr[tr_idx]
            ord_tr = np.argsort(ri_tr, kind="stable")
            X_tr, y_tr, ri_tr = X_tr[ord_tr], y_tr[ord_tr], ri_tr[ord_tr]
            _, counts = np.unique(ri_tr, return_counts=True)
            rk = builder()
            rk.fit(X_tr, y_tr, group=counts)
            oof[va_idx] = rk.predict(X[va_idx])
            importances.append(rk.feature_importances_)

    pred_by_ri = {}
    for k in range(len(meta)):
        ri, ci = int(ri_arr[k]), int(ci_arr[k])
        if ri not in pred_by_ri:
            pred_by_ri[ri] = np.zeros(len(rows[ri]["keys25"]), dtype=np.float64)
        pred_by_ri[ri][ci] = oof[k]
    mean_imp = np.mean(importances, axis=0) if importances else None
    return pred_by_ri, mean_imp


def z_per_list(pred_by_ri):
    return {ri: z_vec(v) for ri, v in pred_by_ri.items()}


def show(label, res, v163_ref):
    print(f"\n[{label}]")
    for t in TIERS:
        s = res[t]["all"]
        st = res[t]["identity_stable"]
        ab = res[t]["canopus_absent_212"]
        abst = res[t]["canopus_absent_stable_199"]
        print(
            f"  {t}: all={s['delta_MRR@25']:+.5f} (vs163 {s['delta_MRR@25']-v163_ref[t]:+.5f}) "
            f"| st={st['delta_MRR@25']:+.5f} | ab212={ab['delta_MRR@25']:+.5f} | ab199={abst['delta_MRR@25']:+.5f} "
            f"| r1_res={s['rescues']} dmg={s['rank1_damage']}"
        )


def main():
    with CACHE_PATH.open("rb") as f:
        rows = pickle.load(f)
    v163_ref = {"DC": 0.010652, "D1": 0.006208, "D2": 0.016314}

    X_inv, meta, fnames = build_features(rows, domain_invariant=True)
    X_full, _, _ = build_features(rows, domain_invariant=False)
    print(f"Domain-invariant feats: {X_inv.shape[1]}, Full Tier A feats: {X_full.shape[1]}")

    lgb_rk_b = lambda: lgb.LGBMRanker(objective="lambdarank", n_estimators=250, learning_rate=0.03, num_leaves=15, min_child_samples=40, subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, random_state=42, verbose=-1, n_jobs=4)
    lgb_clf_b = lambda: lgb.LGBMClassifier(n_estimators=250, learning_rate=0.03, num_leaves=15, min_child_samples=40, subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, random_state=42, verbose=-1, n_jobs=4)
    lr_b = lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.2, max_iter=1000))
    mlp_b = lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), alpha=0.2, max_iter=200, random_state=42, early_stopping=True))

    # 1. Domain-invariant vs Full Tier A
    p_rk_inv, imp_rk = cv_predict(rows, X_inv, meta, lgb_rk_b, use_ranker=True)
    p_clf_inv, imp_clf = cv_predict(rows, X_inv, meta, lgb_clf_b, use_ranker=False)
    p_lr_inv, _ = cv_predict(rows, X_inv, meta, lr_b, use_ranker=False)
    p_mlp_inv, _ = cv_predict(rows, X_inv, meta, mlp_b, use_ranker=False)

    show("Inv LGBM_Ranker | KEEP1=True (tail 2..25 only)", evaluate(rows, p_rk_inv, keep1=True, shield_dmax=0.80), v163_ref)
    show("Inv LGBM_Ranker | margin=0.3 | shield=0.80", evaluate(rows, p_rk_inv, r1_margin=0.3, shield_dmax=0.80), v163_ref)
    show("Inv LGBM_Clf    | margin=0.0 | shield=0.80", evaluate(rows, p_clf_inv, r1_margin=0.0, shield_dmax=0.80), v163_ref)
    show("Inv LogReg      | margin=0.0 | shield=0.80", evaluate(rows, p_lr_inv, r1_margin=0.0, shield_dmax=0.80), v163_ref)

    # 2. Ensemble (z-scored per list across LGBM_Ranker + LGBM_Clf + LogReg + MLP)
    p_rk_z, p_clf_z, p_lr_z, p_mlp_z = z_per_list(p_rk_inv), z_per_list(p_clf_inv), z_per_list(p_lr_inv), z_per_list(p_mlp_inv)
    p_ens = {ri: 0.35 * p_rk_z[ri] + 0.35 * p_clf_z[ri] + 0.15 * p_lr_z[ri] + 0.15 * p_mlp_z[ri] for ri in p_rk_z}
    for m in [0.0, 0.2, 0.4, 0.6, 0.8]:
        show(f"Inv Ensemble (z) | margin={m} | shield=0.80", evaluate(rows, p_ens, r1_margin=m, shield_dmax=0.80), v163_ref)
    show("Inv Ensemble (z) | margin=0.4 | shield=0.80 | same_formula_r1_only=True", evaluate(rows, p_ens, r1_margin=0.4, shield_dmax=0.80, same_formula_r1_only=True), v163_ref)

    # 3. Cross-tier generalization checks (NO D1 in training -> evaluate D1, DC, D2!)
    p_noD1_rk, _ = cv_predict(rows, X_inv, meta, lgb_rk_b, use_ranker=True, train_tiers=("DC", "D2"))
    p_noD1_clf, _ = cv_predict(rows, X_inv, meta, lgb_clf_b, use_ranker=False, train_tiers=("DC", "D2"))
    p_noD1_ens = {ri: 0.5 * z_vec(p_noD1_rk[ri]) + 0.5 * z_vec(p_noD1_clf[ri]) for ri in p_noD1_rk}
    show("CROSS-TIER Train=(DC,D2) -> Eval All | margin=0.4 | shield=0.80", evaluate(rows, p_noD1_ens, r1_margin=0.4, shield_dmax=0.80), v163_ref)

    p_D2only_rk, _ = cv_predict(rows, X_inv, meta, lgb_rk_b, use_ranker=True, train_tiers=("D2",))
    p_D2only_clf, _ = cv_predict(rows, X_inv, meta, lgb_clf_b, use_ranker=False, train_tiers=("D2",))
    p_D2only_ens = {ri: 0.5 * z_vec(p_D2only_rk[ri]) + 0.5 * z_vec(p_D2only_clf[ri]) for ri in p_D2only_rk}
    show("CROSS-TIER Train=(D2 only) -> Eval All | margin=0.4 | shield=0.80", evaluate(rows, p_D2only_ens, r1_margin=0.4, shield_dmax=0.80), v163_ref)

    p_DConly_rk, _ = cv_predict(rows, X_inv, meta, lgb_rk_b, use_ranker=True, train_tiers=("DC",))
    p_DConly_clf, _ = cv_predict(rows, X_inv, meta, lgb_clf_b, use_ranker=False, train_tiers=("DC",))
    p_DConly_ens = {ri: 0.5 * z_vec(p_DConly_rk[ri]) + 0.5 * z_vec(p_DConly_clf[ri]) for ri in p_DConly_rk}
    show("CROSS-TIER Train=(DC only) -> Eval All | margin=0.4 | shield=0.80", evaluate(rows, p_DConly_ens, r1_margin=0.4, shield_dmax=0.80), v163_ref)

    print("\nTop 20 Feature Importances (LGBM_Ranker):")
    for idx in np.argsort(-imp_rk)[:20]:
        print(f"  {fnames[idx]:22s}: {imp_rk[idx]:.1f}")


if __name__ == "__main__":
    main()
