"""Independent Adversarial Verification of @rank1-unlocker (#22) & Kaggle Cell 37/40/41 Parity."""
from __future__ import annotations

import base64
import importlib.util
import json
import pickle
import re
import sys
import time
import zlib
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MAIN_ROOT = Path(__file__).resolve().parents[2]
WORKTREE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MAIN_ROOT))

from scripts.evaluate_mist_np_pair import paired  # noqa: E402

_abl_spec = importlib.util.spec_from_file_location(
    "swarm_meta_ranker_ablation",
    WORKTREE_ROOT / "scripts" / "swarm_meta_ranker_ablation.py",
)
_abl = importlib.util.module_from_spec(_abl_spec)
_abl_spec.loader.exec_module(_abl)

_eval_spec = importlib.util.spec_from_file_location(
    "swarm_meta_ranker_eval",
    WORKTREE_ROOT / "scripts" / "swarm_meta_ranker_eval.py",
)
_ev = importlib.util.module_from_spec(_eval_spec)
_eval_spec.loader.exec_module(_ev)

TIERS = ("DC", "D1", "D2")
COHORTS = ("all", "identity_stable", "canopus_absent_212", "canopus_absent_stable_199")


def check_kaggle_nb_parity():
    print("\n=== 1. KAGGLE NOTEBOOK CELL 37 / 40 / 41 PARITY CHECK ===")
    nb = json.loads((MAIN_ROOT / "artifacts/ref_kernels/casmi_20261214/3/how-to-reach-silver-casmi26-0-532-reproduction.ipynb").read_text(encoding="utf-8"))
    c37 = "".join(nb["cells"][37]["source"])
    m = re.search(r"_E160_CELL35_Z = '([^']+)'", c37)
    src37 = zlib.decompress(base64.b64decode(m.group(1))).decode("utf-8")
    print("Cell 37 decoded lines:", len(src37.splitlines()))
    for i, line in enumerate(src37.splitlines()):
        if any(k in line for k in ["_C2_E160_STATE", "_LIB_GUARD", "_v10_out", "_cp_out", "lib_max", "library_max", "score_e160"]):
            print(f"  37:{i}: {line}")

    c41 = "".join(nb["cells"][41]["source"]).splitlines()
    for i, line in enumerate(c41):
        if any(k in line for k in ["active_mids", "lib_shield", "library_max", "NEON17_"]):
            if i < 1300 or "active_mids" in line or "lib_shield" in line:
                print(f"  41:{i}: {line}")


def check_cache_integrity(rows):
    print("\n=== 2. CACHE INTEGRITY & LEAKAGE CHECK ===")
    raw_rows = json.loads((MAIN_ROOT / "artifacts/mist_np_gate_20261212/baseline_rows.json").read_bytes())["rows"]
    assert len(rows) == len(raw_rows) == 1836, f"Unexpected row count: {len(rows)}"
    dup_keys = 0
    mismatch_br = 0
    for r, rr in zip(rows, raw_rows):
        assert r["mid"] == rr["mid"]
        assert r["truth_key"] == rr["truth_official_key14"]
        assert r["keys25"] == rr["ordered_official_keys"][:25]
        if len(set(r["keys25"])) != len(r["keys25"]):
            dup_keys += 1
        truth = r["truth_key"]
        in_25 = truth in r["keys25"]
        br = r["baseline_rank"]
        if in_25 != (1 <= br <= 25):
            mismatch_br += 1
    print(f"Rows verified: {len(rows)} | dup_keys_in_top25: {dup_keys} | baseline_rank_vs_top25_mismatch: {mismatch_br}")

    # Check feature NaN rates and missingness across tiers
    for t in TIERS:
        tr = [r for r in rows if r["tier"] == t]
        n_tail = sum(r["has_tail"] for r in tr)
        n_jn4 = sum(r["has_jn4"] for r in tr)
        n_jn4_orig = sum(r["jn4_in_orig"] for r in tr)
        n_dmax_ge80 = sum(r["d_max"] >= 0.80 for r in tr)
        n_dmax_ge825 = sum(r["d_max"] >= 0.825 for r in tr)
        print(f"  Tier {t}: n={len(tr)} | has_tail={n_tail} | has_jn4={n_jn4} (orig={n_jn4_orig}) | dmax>=0.80={n_dmax_ge80} | dmax>=0.825={n_dmax_ge825}")


def eval_with_v163(rows, orders_by_ri, v163_ranks):
    res, _ = _ev.evaluate_orders(rows, orders_by_ri, v163_ranks)
    return res


def run_adversarial_cv(rows):
    print("\n=== 3. ADVERSARIAL OOF CV, CROSS-TIER, SEED STABILITY & D2-ONLY CHECKS ===")
    v163_eval, v163_ranks = _ev.v163_reference_orders(rows)
    XA, meta, fnames_A = _abl.build_features(rows, domain_invariant=True)
    print(f"XA shape: {XA.shape}, n_feats: {len(fnames_A)}")

    # Verify zero group overlap across folds
    gkf = GroupKFold(n_splits=5)
    y_arr = np.array([m[2] for m in meta], dtype=np.int32)
    grp_arr = np.array([m[4] for m in meta])
    for f_i, (tr, va) in enumerate(gkf.split(XA, y_arr, groups=grp_arr)):
        tr_g = set(grp_arr[tr])
        va_g = set(grp_arr[va])
        assert not (tr_g & va_g), f"Leakage in fold {f_i}!"
    print("Verified: 5-fold GroupKFold has ZERO truth_official_key14 overlap across DC/D1/D2.")

    # Check raw_key overlap across folds
    ri_arr = np.array([m[0] for m in meta])
    raw_arr = np.array([rows[ri]["raw_key"] for ri in ri_arr])
    raw_overlap = 0
    for f_i, (tr, va) in enumerate(gkf.split(XA, y_arr, groups=grp_arr)):
        ov = set(raw_arr[tr]) & set(raw_arr[va])
        raw_overlap += len(ov)
    print(f"raw_key overlap across folds (when grouped by official_key14): {raw_overlap}")

    lgb_rk_b = lambda seed=42: lgb.LGBMRanker(objective="lambdarank", n_estimators=250, learning_rate=0.03, num_leaves=15, min_child_samples=40, subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, random_state=seed, verbose=-1, n_jobs=4)
    lgb_clf_b = lambda seed=42: lgb.LGBMClassifier(n_estimators=250, learning_rate=0.03, num_leaves=15, min_child_samples=40, subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, random_state=seed, verbose=-1, n_jobs=4)
    lr_b = lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.2, max_iter=1000))
    mlp_b = lambda seed=42: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), alpha=0.2, max_iter=200, random_state=seed, early_stopping=True))

    # A. Reproduce #22 tierA_ensemble_margin_02
    p_rk, _ = _abl.cv_predict(rows, XA, meta, lambda: lgb_rk_b(42), use_ranker=True)
    p_clf, _ = _abl.cv_predict(rows, XA, meta, lambda: lgb_clf_b(42), use_ranker=False)
    p_lr, _ = _abl.cv_predict(rows, XA, meta, lr_b, use_ranker=False)
    p_mlp, _ = _abl.cv_predict(rows, XA, meta, lambda: mlp_b(42), use_ranker=False)
    p_ens = {ri: 0.35 * _abl.z_vec(p_rk[ri]) + 0.35 * _abl.z_vec(p_clf[ri]) + 0.15 * _abl.z_vec(p_lr[ri]) + 0.15 * _abl.z_vec(p_mlp[ri]) for ri in p_rk}
    res_repro = eval_with_v163(rows, _ev.orders_from_scores(rows, p_ens, r1_margin=0.2, shield_dmax=0.80), v163_ranks)

    # Check exact match to saved JSON
    saved = json.loads((MAIN_ROOT / "artifacts/validation/swarm_meta_ranker_20261214.json").read_bytes())["arms"]["tierA_ensemble_margin_02"]
    max_diff = max(
        abs(res_repro[t][c]["delta_MRR@25"] - saved[t][c]["delta_MRR@25"])
        for t in TIERS for c in COHORTS
    )
    print(f"Exact reproduction of tierA_ensemble_margin_02 across all 12 slices: max_diff={max_diff:.2e}")

    # B. Different random seed (seed=777) & equal weights (0.25 each)
    p_rk2, _ = _abl.cv_predict(rows, XA, meta, lambda: lgb_rk_b(777), use_ranker=True)
    p_clf2, _ = _abl.cv_predict(rows, XA, meta, lambda: lgb_clf_b(777), use_ranker=False)
    p_mlp2, _ = _abl.cv_predict(rows, XA, meta, lambda: mlp_b(777), use_ranker=False)
    p_ens_eq = {ri: 0.25 * _abl.z_vec(p_rk2[ri]) + 0.25 * _abl.z_vec(p_clf2[ri]) + 0.25 * _abl.z_vec(p_lr[ri]) + 0.25 * _abl.z_vec(p_mlp2[ri]) for ri in p_rk2}
    res_eq_seed777 = eval_with_v163(rows, _ev.orders_from_scores(rows, p_ens_eq, r1_margin=0.2, shield_dmax=0.80), v163_ranks)

    # C. PURE train_D2_only -> OOF on D2, zero-shot on DC and D1!
    p_d2_rk, _ = _abl.cv_predict(rows, XA, meta, lambda: lgb_rk_b(42), use_ranker=True, train_tiers=("D2",))
    p_d2_clf, _ = _abl.cv_predict(rows, XA, meta, lambda: lgb_clf_b(42), use_ranker=False, train_tiers=("D2",))
    p_d2_lr, _ = _abl.cv_predict(rows, XA, meta, lr_b, use_ranker=False, train_tiers=("D2",))
    p_d2_mlp, _ = _abl.cv_predict(rows, XA, meta, lambda: mlp_b(42), use_ranker=False, train_tiers=("D2",))
    p_d2_ens = {ri: 0.35 * _abl.z_vec(p_d2_rk[ri]) + 0.35 * _abl.z_vec(p_d2_clf[ri]) + 0.15 * _abl.z_vec(p_d2_lr[ri]) + 0.15 * _abl.z_vec(p_d2_mlp[ri]) for ri in p_d2_rk}
    res_d2_only = eval_with_v163(rows, _ev.orders_from_scores(rows, p_d2_ens, r1_margin=0.2, shield_dmax=0.80), v163_ranks)

    # D. Pure train_DC_only
    p_dc_rk, _ = _abl.cv_predict(rows, XA, meta, lambda: lgb_rk_b(42), use_ranker=True, train_tiers=("DC",))
    p_dc_clf, _ = _abl.cv_predict(rows, XA, meta, lambda: lgb_clf_b(42), use_ranker=False, train_tiers=("DC",))
    p_dc_ens = {ri: 0.50 * _abl.z_vec(p_dc_rk[ri]) + 0.50 * _abl.z_vec(p_dc_clf[ri]) for ri in p_dc_rk}
    res_dc_only = eval_with_v163(rows, _ev.orders_from_scores(rows, p_dc_ens, r1_margin=0.2, shield_dmax=0.80), v163_ranks)

    # E. Ablation: remove rk1/is_r1/log1p_rk0/inv_rk1 vs keep; remove d_max features from X
    drop_rk_idx = [i for i, n in enumerate(fnames_A) if n in ("is_r1", "rk1", "log1p_rk0", "inv_rk1")]
    drop_dmax_idx = [i for i, n in enumerate(fnames_A) if n in ("d_max", "dmax_ge_80", "dmax_ge_825")]
    keep_no_dmax = [i for i in range(len(fnames_A)) if i not in drop_dmax_idx]
    keep_no_jn4 = [i for i, n in enumerate(fnames_A) if not n.startswith("jn4") and not n.startswith("jn_") and n != "n_jn4"]

    p_nodmax_rk, _ = _abl.cv_predict(rows, XA[:, keep_no_dmax], meta, lambda: lgb_rk_b(42), use_ranker=True)
    p_nodmax_clf, _ = _abl.cv_predict(rows, XA[:, keep_no_dmax], meta, lambda: lgb_clf_b(42), use_ranker=False)
    p_nodmax_ens = {ri: 0.50 * _abl.z_vec(p_nodmax_rk[ri]) + 0.50 * _abl.z_vec(p_nodmax_clf[ri]) for ri in p_nodmax_rk}
    res_nodmax = eval_with_v163(rows, _ev.orders_from_scores(rows, p_nodmax_ens, r1_margin=0.2, shield_dmax=0.80), v163_ranks)

    # F. Ablation: NO jn4 (in case jn4 isn't populated on weak/all molecules on Kaggle!)
    p_nojn_rk, _ = _abl.cv_predict(rows, XA[:, keep_no_jn4], meta, lambda: lgb_rk_b(42), use_ranker=True)
    p_nojn_clf, _ = _abl.cv_predict(rows, XA[:, keep_no_jn4], meta, lambda: lgb_clf_b(42), use_ranker=False)
    p_nojn_ens = {ri: 0.50 * _abl.z_vec(p_nojn_rk[ri]) + 0.50 * _abl.z_vec(p_nojn_clf[ri]) for ri in p_nojn_rk}
    res_nojn = eval_with_v163(rows, _ev.orders_from_scores(rows, p_nojn_ens, r1_margin=0.2, shield_dmax=0.80), v163_ranks)

    # G. Pure 12-feature LogReg (no trees, no MLP)
    p_lr_only = res_lr = eval_with_v163(rows, _ev.orders_from_scores(rows, {ri: _abl.z_vec(p_lr[ri]) for ri in p_lr}, r1_margin=0.2, shield_dmax=0.80), v163_ranks)

    for label, res in [
        ("tierA_ens_m02 (repro)", res_repro),
        ("tierA_ens_eq_seed777_m02", res_eq_seed777),
        ("train_D2_only_ens_m02", res_d2_only),
        ("train_DC_only_rk_clf_m02", res_dc_only),
        ("no_dmax_in_X_m02", res_nodmax),
        ("no_jn4_in_X_m02", res_nojn),
        ("logreg_only_z_m02", res_lr),
    ]:
        print(f"\n[{label}]")
        for t in TIERS:
            a = res[t]["all"]
            ab = res[t]["canopus_absent_212"]
            print(f"  {t:2s} all: dBase={a['delta_MRR@25']:+.5f} dV163={a['delta_vs_v163_MRR@25']:+.5f} CI={a['paired_bootstrap_95pct_vs_v163']} res={a['rescues']} totR1={a['rescues_total_to_1']} dmg={a['rank1_damage']} | ab212: dBase={ab['delta_MRR@25']:+.5f} dV163={ab['delta_vs_v163_MRR@25']:+.5f}")

    # H. Check d_max bin breakdown & polarity breakdown for tierA_ensemble_margin_02
    print("\n=== 4. D_MAX BIN & POLARITY BREAKDOWN (tierA_ensemble_margin_02 vs v163) ===")
    orders_m02 = _ev.orders_from_scores(rows, p_ens, r1_margin=0.2, shield_dmax=0.80)
    _, ranks_m02 = _ev.evaluate_orders(rows, orders_m02, v163_ranks)
    for t in TIERS:
        tr = [r for r in rows if r["tier"] == t]
        print(f"\n  -- Tier {t} --")
        for bname, pred_fn in [
            ("d_max < 0.30", lambda r: r["d_max"] < 0.30),
            ("0.30 <= d_max < 0.60", lambda r: 0.30 <= r["d_max"] < 0.60),
            ("0.60 <= d_max < 0.80", lambda r: 0.60 <= r["d_max"] < 0.80),
            ("d_max >= 0.80 (shielded)", lambda r: r["d_max"] >= 0.80),
            ("has_covered_adduct=True", lambda r: r["has_covered_adduct"]),
            ("has_covered_adduct=False (neg/blind)", lambda r: not r["has_covered_adduct"]),
        ]:
            sub = [r for r in tr if pred_fn(r)]
            base_mrr = np.mean([1.0 / r["baseline_rank"] if 1 <= r["baseline_rank"] <= 25 else 0.0 for r in sub])
            v163_mrr = np.mean([1.0 / v163_ranks[r["mid"]] if 1 <= v163_ranks[r["mid"]] <= 25 else 0.0 for r in sub])
            m02_mrr = np.mean([1.0 / ranks_m02[r["mid"]] if 1 <= ranks_m02[r["mid"]] <= 25 else 0.0 for r in sub])
            res_1 = sum(r["baseline_rank"] != 1 and ranks_m02[r["mid"]] == 1 for r in sub)
            dmg_1 = sum(r["baseline_rank"] == 1 and ranks_m02[r["mid"]] != 1 for r in sub)
            print(f"    {bname:36s} (n={len(sub):3d}): base={base_mrr:.4f} v163={v163_mrr:.4f} m02={m02_mrr:.4f} (dBase={m02_mrr-base_mrr:+.4f}, dV163={m02_mrr-v163_mrr:+.4f}, r1={res_1}/dmg={dmg_1})")


def main():
    check_kaggle_nb_parity()
    with (MAIN_ROOT / "artifacts/scratch/swarm_meta_ranker_cache.pkl").open("rb") as f:
        rows = pickle.load(f)
    check_cache_integrity(rows)
    run_adversarial_cv(rows)


if __name__ == "__main__":
    main()
