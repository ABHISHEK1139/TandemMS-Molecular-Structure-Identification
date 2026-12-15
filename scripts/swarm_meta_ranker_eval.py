"""Complete 5-fold GroupKFold CV evaluation for Rank-1 Unlock & Meta-Ranker.

Saves full paired metrics (vs frozen baseline AND vs v163) across all 12 slices
(DC, D1, D2 x all, identity_stable, canopus_absent_212, canopus_absent_stable_199)
to MAIN_ROOT/artifacts/validation/swarm_meta_ranker_20261214.json.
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

_abl_spec = importlib.util.spec_from_file_location(
    "swarm_meta_ranker_ablation",
    WORKTREE_ROOT / "scripts" / "swarm_meta_ranker_ablation.py",
)
_abl = importlib.util.module_from_spec(_abl_spec)
_abl_spec.loader.exec_module(_abl)
COHORTS = _abl.COHORTS
EIGHT_WEIGHTS = _abl.EIGHT_WEIGHTS
FOUR_WEIGHTS = _abl.FOUR_WEIGHTS
TIERS = _abl.TIERS
build_features = _abl.build_features
cv_predict = _abl.cv_predict
z_vec = _abl.z_vec

CACHE_PATH = MAIN_ROOT / "artifacts" / "scratch" / "swarm_meta_ranker_cache.pkl"
V163_GATE_PATH = MAIN_ROOT / "artifacts" / "validation" / "v163_d2_swap_gate_20261214.json"
OUT_JSON = MAIN_ROOT / "artifacts" / "validation" / "swarm_meta_ranker_20261214.json"


def build_tier_b_extra(rows):
    """Extract Tier B upstream base-ranker features aligned with build_features()."""
    extra = []
    for r in rows:
        K = len(r["keys25"])
        if K < 2:
            continue
        ev = r["ev"]
        p_max = ev["p_max"].astype(np.float64)
        p_mean = ev["p_mean"].astype(np.float64)
        direct_max = ev["direct_max"].astype(np.float64)
        analog_max = ev["analog_max"].astype(np.float64)
        fpnet_max = ev["fpnet_max"].astype(np.float64)
        support = ev["support"].astype(np.float64)
        direct_any = ev["direct_any"].astype(np.float64)
        p_max_z = z_vec(p_max) if np.isfinite(p_max).sum() >= 2 else np.zeros(K)
        p_best_other = float(np.nanmax(p_max[1:])) if np.isfinite(p_max[1:]).any() else 0.0
        for i in range(K):
            extra.append([
                p_max[i], p_mean[i], p_max_z[i],
                p_max[0], p_max[i] - p_max[0], p_max[0] - p_best_other,
                p_mean[i] - p_mean[0],
                direct_max[i], direct_max[i] - direct_max[0],
                analog_max[i], analog_max[i] - analog_max[0],
                fpnet_max[i], fpnet_max[i] - fpnet_max[0],
                support[i], support[i] - support[0], direct_any[i],
            ])
    return np.asarray(extra, dtype=np.float32)


def cv_pairwise_swap_prob(rows, X, meta):
    """Train a 5-fold GroupKFold pairwise Rank-1 swap classifier on (0 vs i) pairs."""
    ri_arr = np.array([m[0] for m in meta])
    ci_arr = np.array([m[1] for m in meta])
    y_arr = np.array([m[2] for m in meta], dtype=np.int32)
    grp_arr = np.array([m[4] for m in meta])

    r0_truth_by_ri = {}
    for k in range(len(meta)):
        if ci_arr[k] == 0:
            r0_truth_by_ri[int(ri_arr[k])] = int(y_arr[k])

    non_r1_mask = ci_arr >= 1
    y_swap = np.array([
        1 if (y_arr[k] == 1 and r0_truth_by_ri[int(ri_arr[k])] == 0) else 0
        for k in range(len(meta))
    ], dtype=np.int32)

    oof_swap = np.zeros(len(meta), dtype=np.float64)
    gkf = GroupKFold(n_splits=5)
    for tr_idx, va_idx in gkf.split(X, y_arr, groups=grp_arr):
        tr_sub = tr_idx[non_r1_mask[tr_idx]]
        va_sub = va_idx[non_r1_mask[va_idx]]
        clf = lgb.LGBMClassifier(
            n_estimators=250, learning_rate=0.03, num_leaves=15,
            min_child_samples=40, subsample=0.8, colsample_bytree=0.8,
            reg_lambda=2.0, random_state=101, verbose=-1, n_jobs=4,
        )
        clf.fit(X[tr_sub], y_swap[tr_sub])
        oof_swap[va_sub] = clf.predict_proba(X[va_sub])[:, 1]

    swap_by_ri = {}
    for k in range(len(meta)):
        ri, ci = int(ri_arr[k]), int(ci_arr[k])
        if ri not in swap_by_ri:
            swap_by_ri[ri] = np.zeros(len(rows[ri]["keys25"]), dtype=np.float64)
        swap_by_ri[ri][ci] = oof_swap[k]
    return swap_by_ri


def compute_v163_signals(rows):
    """Exact reproduction of v163 signal per row (with DreamsFP D2)."""
    sig_by_ri = {}
    for ri, r in enumerate(rows):
        K = len(r["keys25"])
        if K < 2:
            continue
        cos8 = r["cos8"].astype(np.float64)
        jn4_raw = r["jn4"].astype(np.float64)
        d2_f = r["d2_fused"].astype(np.float64)
        has_cos8 = bool(r["has_tail"] and np.isfinite(cos8).all())
        if not has_cos8:
            continue
        first_z = z_vec(cos8 @ EIGHT_WEIGHTS)
        norm4, w4 = [], []
        for j in range(4):
            col = jn4_raw[:, j]
            fin = np.isfinite(col)
            if fin.sum() >= 2 and col[fin].std() >= 1e-9:
                zc = np.zeros_like(col)
                zc[fin] = (col[fin] - col[fin].mean()) / col[fin].std()
                norm4.append(zc)
                w4.append(FOUR_WEIGHTS[j])
        sec_z = z_vec(np.average(norm4, weights=w4, axis=0)) if w4 else first_z
        lin_12 = z_vec(0.35 * first_z + 0.65 * sec_z)
        d2_fz = z_vec(d2_f) if np.isfinite(d2_f).sum() >= 2 else np.zeros(K)
        lin = z_vec(0.85 * lin_12 + 0.15 * d2_fz)
        full_mat = np.vstack([cos8.T] + ([norm4] if w4 else []) + [d2_fz[None, :]])
        ranks = (-full_mat).argsort(kind="stable", axis=1).argsort(axis=1)
        rrf_z = z_vec((1.0 / (4.0 + ranks)).sum(axis=0))
        sig_by_ri[ri] = z_vec(0.75 * lin + 0.25 * rrf_z)
    return sig_by_ri


def evaluate_orders(rows, orders_by_ri, v163_ranks_by_mid=None):
    """Evaluate exact candidate orders across all 12 slices + paired CIs vs baseline and vs v163."""
    eval_by_tier = {t: [] for t in TIERS}
    ranks_by_mid = {}
    for ri, r in enumerate(rows):
        keys = list(r["keys25"])
        K = len(keys)
        if K >= 2 and ri in orders_by_ri:
            ord_ix = orders_by_ri[ri]
            assert len(ord_ix) == K and sorted(ord_ix) == list(range(K))
            new_keys = [keys[i] for i in ord_ix]
        else:
            new_keys = keys
        truth = r["truth_key"]
        rk = new_keys.index(truth) + 1 if truth in new_keys else (r["baseline_rank"] if r["baseline_rank"] > 25 else -1)
        ranks_by_mid[r["mid"]] = rk
        eval_by_tier[r["tier"]].append(dict(
            mid=r["mid"], baseline_rank=r["baseline_rank"], mist_rank=rk,
            changed=(new_keys != keys), eligible=(K >= 2), stable=r["stable"], absent=r["absent"],
        ))

    out = {}
    for t in TIERS:
        er = eval_by_tier[t]
        out[t] = {}
        for c in COHORTS:
            sub = (
                er if c == "all" else
                [x for x in er if (x["stable"] if c == "identity_stable" else (x["absent"] if c == "canopus_absent_212" else x["absent"] and x["stable"]))]
            )
            st = paired(sub)
            st["rescues_6_25_to_1"] = int(sum(6 <= x["baseline_rank"] <= 25 and x["mist_rank"] == 1 for x in sub))
            st["rescues_total_to_1"] = int(sum(x["baseline_rank"] != 1 and x["mist_rank"] == 1 for x in sub))
            if v163_ranks_by_mid is not None:
                v_rr = np.array([1.0 / v163_ranks_by_mid[x["mid"]] if 1 <= v163_ranks_by_mid[x["mid"]] <= 25 else 0.0 for x in sub])
                m_rr = np.array([1.0 / x["mist_rank"] if 1 <= x["mist_rank"] <= 25 else 0.0 for x in sub])
                diff = m_rr - v_rr
                rng = np.random.default_rng(20261214)
                boot = np.array([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(2000)])
                st["delta_vs_v163_MRR@25"] = float(diff.mean())
                st["paired_bootstrap_95pct_vs_v163"] = np.quantile(boot, [0.025, 0.975]).tolist()
            out[t][c] = st
    return out, ranks_by_mid


def v163_reference_orders(rows):
    """Compute exact v163 ranks on our rows to verify exact match with v163_d2_swap_gate_20261214.json."""
    v163_json = json.loads(V163_GATE_PATH.read_bytes())
    sig_map = compute_v163_signals(rows)
    four_orig = json.loads((MAIN_ROOT / "artifacts/iter17_local_20261214/scores.json").read_bytes())
    COVERED = {"[M+H]+", "[M+Na]+", "[M+NH4]+", "[M-H2O+H]+"}
    from scripts.evaluate_iter17_np import challenger  # noqa: E402
    from scripts.evaluate_iter17_swap import swap  # noqa: E402
    specs_raw = json.loads((MAIN_ROOT / "artifacts/mist_np_gate_20261212/primary_queries.json").read_bytes())["rows"]
    spectra = {r["raw_key14"]: r["spectra"] for r in specs_raw if r["included_in_primary_metrics"]}

    orders = {}
    for t in TIERS:
        contenders = []
        for ri, r in enumerate(rows):
            if r["tier"] != t or r["mid"] not in four_orig["mapping"]:
                continue
            idx = four_orig["mapping"][r["mid"]]
            if not any(sp["adduct"] in COVERED for sp in spectra[r["mid"].rsplit("_", 1)[0]]):
                pick = challenger(four_orig["slates"][idx], r["keys25"], four_orig["scores"][idx])
                if pick is not None:
                    contenders.append((pick[0], pick[1], r["mid"], pick[2]))
        contenders.sort(key=lambda x: (-x[0], -x[1], x[2]))
        chosen = {mid: ci for _, _, mid, ci in contenders[:15]}

        for ri, r in enumerate(rows):
            if r["tier"] != t:
                continue
            K = len(r["keys25"])
            if K < 2:
                continue
            ord_ix = list(range(K))
            if r["mid"] in chosen:
                ord_ix = swap(ord_ix, chosen[r["mid"]])
            if ri in sig_map:
                sig_cur = np.array([sig_map[ri][i] for i in ord_ix], dtype=float)
                sc = 0.45 * sig_cur - np.log(np.arange(1, K + 1))
                ord_ix = [ord_ix[0]] + [ord_ix[i] for i in sorted(range(1, K), key=lambda ii: -sc[ii])]
            orders[ri] = ord_ix

    v163_eval, v163_ranks = evaluate_orders(rows, orders)
    for t in TIERS:
        for c in COHORTS:
            got = v163_eval[t][c]["delta_MRR@25"]
            exp = v163_json["v163_variant"][t][c]["delta_MRR@25"]
            assert abs(got - exp) < 1e-6, f"v163 mismatch {t}/{c}: {got} vs {exp}"
    print("Verified exact v163 reproduction across all 12 slices (max diff < 1e-6)!")
    return v163_eval, v163_ranks


def orders_from_scores(rows, scores_by_ri, r1_margin=0.0, shield_dmax=0.80, keep1=False):
    orders = {}
    for ri, r in enumerate(rows):
        K = len(r["keys25"])
        if K < 2 or ri not in scores_by_ri:
            continue
        sc = scores_by_ri[ri].copy()
        if keep1 or (shield_dmax is not None and r["d_max"] >= shield_dmax):
            orders[ri] = [0] + sorted(range(1, K), key=lambda i: -sc[i])
        else:
            adj = sc.copy()
            adj[0] += r1_margin
            orders[ri] = sorted(range(K), key=lambda i: -adj[i])
    return orders


def orders_with_pairwise_swap_gate(rows, tail_scores_by_ri, swap_prob_by_ri, swap_tau=0.30, shield_dmax=0.80):
    """Use tail_scores for ranks 2..25, and unlock Rank 1 only via pairwise swap classifier >= swap_tau."""
    orders = {}
    for ri, r in enumerate(rows):
        K = len(r["keys25"])
        if K < 2 or ri not in tail_scores_by_ri:
            continue
        sc = tail_scores_by_ri[ri]
        ord_ix = [0] + sorted(range(1, K), key=lambda i: -sc[i])
        if shield_dmax is None or r["d_max"] < shield_dmax:
            sp = swap_prob_by_ri[ri]
            best_i = int(max(range(1, K), key=lambda i: sp[i]))
            if sp[best_i] >= swap_tau:
                pos = ord_ix.index(best_i)
                ord_ix[0], ord_ix[pos] = ord_ix[pos], ord_ix[0]
        orders[ri] = ord_ix
    return orders


def main():
    t0 = time.time()
    with CACHE_PATH.open("rb") as f:
        rows = pickle.load(f)

    v163_eval, v163_ranks = v163_reference_orders(rows)

    v163_sig = compute_v163_signals(rows)
    v163_naive_scores = {ri: 0.45 * v163_sig[ri] - np.log(np.arange(1, len(v163_sig[ri]) + 1)) for ri in v163_sig}
    res_naive_unshielded, _ = evaluate_orders(rows, orders_from_scores(rows, v163_naive_scores, r1_margin=0.0, shield_dmax=None), v163_ranks)
    res_naive_shielded, _ = evaluate_orders(rows, orders_from_scores(rows, v163_naive_scores, r1_margin=0.0, shield_dmax=0.80), v163_ranks)

    XA, meta, fnames_A = build_features(rows, domain_invariant=True)
    XB_extra = build_tier_b_extra(rows)
    XB = np.hstack([XA, XB_extra])

    lgb_rk_b = lambda: lgb.LGBMRanker(objective="lambdarank", n_estimators=250, learning_rate=0.03, num_leaves=15, min_child_samples=40, subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, random_state=42, verbose=-1, n_jobs=4)
    lgb_clf_b = lambda: lgb.LGBMClassifier(n_estimators=250, learning_rate=0.03, num_leaves=15, min_child_samples=40, subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, random_state=42, verbose=-1, n_jobs=4)
    lr_b = lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.2, max_iter=1000))
    mlp_b = lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), alpha=0.2, max_iter=200, random_state=42, early_stopping=True))

    print("Training 5-fold GroupKFold CV models (Tier A domain-invariant)...")
    pA_rk, impA_rk = cv_predict(rows, XA, meta, lgb_rk_b, use_ranker=True)
    pA_clf, impA_clf = cv_predict(rows, XA, meta, lgb_clf_b, use_ranker=False)
    pA_lr, _ = cv_predict(rows, XA, meta, lr_b, use_ranker=False)
    pA_mlp, _ = cv_predict(rows, XA, meta, mlp_b, use_ranker=False)
    pA_swap = cv_pairwise_swap_prob(rows, XA, meta)

    pA_ens_z = {
        ri: 0.35 * z_vec(pA_rk[ri]) + 0.35 * z_vec(pA_clf[ri]) + 0.15 * z_vec(pA_lr[ri]) + 0.15 * z_vec(pA_mlp[ri])
        for ri in pA_rk
    }
    pA_hybrid = {
        ri: pA_ens_z[ri] + 0.35 * z_vec(pA_swap[ri]) * (np.arange(len(pA_ens_z[ri])) > 0)
        for ri in pA_ens_z
    }

    print("Training 5-fold GroupKFold CV models (Tier B + upstream p_max)...")
    pB_rk, _ = cv_predict(rows, XB, meta, lgb_rk_b, use_ranker=True)
    pB_clf, _ = cv_predict(rows, XB, meta, lgb_clf_b, use_ranker=False)
    pB_lr, _ = cv_predict(rows, XB, meta, lr_b, use_ranker=False)
    pB_ens_z = {ri: 0.40 * z_vec(pB_rk[ri]) + 0.40 * z_vec(pB_clf[ri]) + 0.20 * z_vec(pB_lr[ri]) for ri in pB_rk}

    p_noD1_rk, _ = cv_predict(rows, XA, meta, lgb_rk_b, use_ranker=True, train_tiers=("DC", "D2"))
    p_noD1_clf, _ = cv_predict(rows, XA, meta, lgb_clf_b, use_ranker=False, train_tiers=("DC", "D2"))
    p_noD1_ens = {ri: 0.50 * z_vec(p_noD1_rk[ri]) + 0.50 * z_vec(p_noD1_clf[ri]) for ri in p_noD1_rk}

    arms = {
        "v163_naive_keep1_false_unshielded": res_naive_unshielded,
        "v163_naive_keep1_false_shield_080": res_naive_shielded,
        "tierA_lgbm_ranker_keep1_true": evaluate_orders(rows, orders_from_scores(rows, pA_rk, keep1=True, shield_dmax=0.80), v163_ranks)[0],
        "tierA_lgbm_ranker_margin_03": evaluate_orders(rows, orders_from_scores(rows, pA_rk, r1_margin=0.3, shield_dmax=0.80), v163_ranks)[0],
        "tierA_lgbm_clf_margin_00": evaluate_orders(rows, orders_from_scores(rows, pA_clf, r1_margin=0.0, shield_dmax=0.80), v163_ranks)[0],
        "tierA_logreg_margin_00": evaluate_orders(rows, orders_from_scores(rows, pA_lr, r1_margin=0.0, shield_dmax=0.80), v163_ranks)[0],
        "tierA_ensemble_margin_00": evaluate_orders(rows, orders_from_scores(rows, pA_ens_z, r1_margin=0.0, shield_dmax=0.80), v163_ranks)[0],
        "tierA_ensemble_margin_02": evaluate_orders(rows, orders_from_scores(rows, pA_ens_z, r1_margin=0.2, shield_dmax=0.80), v163_ranks)[0],
        "tierA_ensemble_margin_04": evaluate_orders(rows, orders_from_scores(rows, pA_ens_z, r1_margin=0.4, shield_dmax=0.80), v163_ranks)[0],
        "tierA_pairwise_swap_tau_025": evaluate_orders(rows, orders_with_pairwise_swap_gate(rows, pA_ens_z, pA_swap, swap_tau=0.25, shield_dmax=0.80), v163_ranks)[0],
        "tierA_pairwise_swap_tau_035": evaluate_orders(rows, orders_with_pairwise_swap_gate(rows, pA_ens_z, pA_swap, swap_tau=0.35, shield_dmax=0.80), v163_ranks)[0],
        "tierA_hybrid_ens_swap_margin_02": evaluate_orders(rows, orders_from_scores(rows, pA_hybrid, r1_margin=0.2, shield_dmax=0.80), v163_ranks)[0],
        "tierB_ensemble_margin_02": evaluate_orders(rows, orders_from_scores(rows, pB_ens_z, r1_margin=0.2, shield_dmax=0.80), v163_ranks)[0],
        "cross_tier_train_DC_D2_eval_all": evaluate_orders(rows, orders_from_scores(rows, p_noD1_ens, r1_margin=0.2, shield_dmax=0.80), v163_ranks)[0],
    }

    ri_arr = np.array([m[0] for m in meta])
    y_arr = np.array([m[2] for m in meta], dtype=np.int32)
    ord_tr = np.argsort(ri_arr, kind="stable")
    _, counts = np.unique(ri_arr[ord_tr], return_counts=True)
    m_rk = lgb_rk_b().fit(XA[ord_tr], y_arr[ord_tr], group=counts)
    m_clf = lgb_clf_b().fit(XA, y_arr)
    m_lr = lr_b().fit(XA, y_arr)
    m_mlp = mlp_b().fit(XA, y_arr)
    X_10k = XA[:10000]
    t_inf0 = time.perf_counter()
    _ = m_rk.predict(X_10k)
    _ = m_clf.predict_proba(X_10k)
    _ = m_lr.predict_proba(X_10k)
    _ = m_mlp.predict_proba(X_10k)
    cpu_inf_10k_sec = time.perf_counter() - t_inf0

    oracle = {}
    for t in TIERS:
        tr = [r for r in rows if r["tier"] == t]
        r2_25 = [r for r in tr if 2 <= r["baseline_rank"] <= 25]
        gt25 = [r for r in tr if r["baseline_rank"] > 25]
        oracle[t] = {
            "n": len(tr),
            "r1_count": sum(r["baseline_rank"] == 1 for r in tr),
            "r2_25_count": len(r2_25),
            "r2_25_unlock_mrr_ceiling": float(sum(1.0 - 1.0 / r["baseline_rank"] for r in r2_25) / len(tr)),
            "r2_25_dmax_lt_080_count": sum(r["d_max"] < 0.80 for r in r2_25),
            "r2_25_dmax_lt_080_mrr_ceiling": float(sum(1.0 - 1.0 / r["baseline_rank"] for r in r2_25 if r["d_max"] < 0.80) / len(tr)),
            "gt25_count": len(gt25),
            "gt25_ranks": [r["baseline_rank"] for r in gt25],
            "gt25_max_r1_mrr_ceiling": float(len(gt25) / len(tr)),
        }

    top_feats = [
        {"feature": fnames_A[int(i)], "lgbm_ranker_imp": float(impA_rk[i]), "lgbm_clf_imp": float(impA_clf[i])}
        for i in np.argsort(-impA_rk)[:20]
    ]

    report = {
        "utc": datetime.now(timezone.utc).isoformat(),
        "experiment": "swarm_rank1_unlock_and_meta_ranker_5fold_cv",
        "cv_protocol": "5-fold GroupKFold grouped by truth_official_key14 (zero molecule overlap across DC/D1/D2 folds)",
        "baseline_mrr25": {"DC": 0.372394, "D1": 0.858770, "D2": 0.773712},
        "v163_reference_delta_mrr25": {t: {c: v163_eval[t][c]["delta_MRR@25"] for c in COHORTS} for t in TIERS},
        "oracle_ceilings": oracle,
        "cpu_inference_10k_cands_seconds": round(cpu_inf_10k_sec, 4),
        "top20_features_tierA": top_feats,
        "arms": arms,
        "limitations": [
            "Frozen local baseline (0.372394 DC) differs from live V66AG+STRAT Kaggle stack (0.524).",
            "8 cosmorin + 4 jnliang training overlap with NP identities cannot be excluded; DreamsFP D2 is self-supervised on GeMS.",
            "Meta-ranker trained on frozen NP baseline Rank-1 may need conservative Rank-1 margin when transferred to stronger V66AG Rank-1.",
            "scorer_x1full excluded from primary meta-ranker because config_used.json shows full-data refit on train.parquet.",
        ],
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"\nSaved {OUT_JSON} in {time.time() - t0:.1f}s (10k-row CPU inference = {cpu_inf_10k_sec:.4f}s)")

    for name, res in arms.items():
        dc, d1, d2 = res["DC"]["all"], res["D1"]["all"], res["D2"]["all"]
        print(
            f"{name:36s} | DC={dc['delta_MRR@25']:+.5f} (v163 {dc['delta_vs_v163_MRR@25']:+.5f}, dmg={dc['rank1_damage']:2d}) "
            f"| D1={d1['delta_MRR@25']:+.5f} (v163 {d1['delta_vs_v163_MRR@25']:+.5f}, dmg={d1['rank1_damage']:2d}) "
            f"| D2={d2['delta_MRR@25']:+.5f} (v163 {d2['delta_vs_v163_MRR@25']:+.5f}, dmg={d2['rank1_damage']:2d})"
        )


if __name__ == "__main__":
    main()
