"""Quick adversarial check:
1. Exact Kaggle Cell 41 parity: leave d_max >= 0.80 untouched (ranks 1..25 unchanged).
2. Post-C2a / Post-v163 slate stress test: what happens when Rank-1 already includes C2a (or full v163) and ens52 runs on top?
3. Verify ens52_no_dmax_meta_margin_02 & linear15_logreg_margin_02 from swarm_meta_ranker_stress_20261214.json.
"""
from __future__ import annotations

import importlib.util
import json
import pickle
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MAIN_ROOT = Path(__file__).resolve().parents[2]
WORKTREE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MAIN_ROOT))

_abl_spec = importlib.util.spec_from_file_location("abl", WORKTREE_ROOT / "scripts" / "swarm_meta_ranker_ablation.py")
_abl = importlib.util.module_from_spec(_abl_spec)
_abl_spec.loader.exec_module(_abl)

_ev_spec = importlib.util.spec_from_file_location("ev", WORKTREE_ROOT / "scripts" / "swarm_meta_ranker_eval.py")
_ev = importlib.util.module_from_spec(_ev_spec)
_ev_spec.loader.exec_module(_ev)

TIERS = ("DC", "D1", "D2")
COHORTS = ("all", "identity_stable", "canopus_absent_212", "canopus_absent_stable_199")


def main():
    with (MAIN_ROOT / "artifacts/scratch/swarm_meta_ranker_cache.pkl").open("rb") as f:
        rows = pickle.load(f)

    v163_eval, v163_ranks = _ev.v163_reference_orders(rows)
    XA, meta, fnames_A = _abl.build_features(rows, domain_invariant=True)
    drop_cols = {"d_max", "dmax_ge_80", "dmax_ge_825", "has_cos8", "n_jn4"}
    keep_52 = [i for i, n in enumerate(fnames_A) if n not in drop_cols]
    X52 = XA[:, keep_52]

    lgb_rk_b = lambda: lgb.LGBMRanker(objective="lambdarank", n_estimators=250, learning_rate=0.03, num_leaves=15, min_child_samples=40, subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, random_state=42, verbose=-1, n_jobs=4)
    lgb_clf_b = lambda: lgb.LGBMClassifier(n_estimators=250, learning_rate=0.03, num_leaves=15, min_child_samples=40, subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, random_state=42, verbose=-1, n_jobs=4)
    lr_b = lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.2, max_iter=1000))
    mlp_b = lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), alpha=0.2, max_iter=200, random_state=42, early_stopping=True))

    p_rk, _ = _abl.cv_predict(rows, X52, meta, lgb_rk_b, use_ranker=True)
    p_clf, _ = _abl.cv_predict(rows, X52, meta, lgb_clf_b, use_ranker=False)
    p_lr, _ = _abl.cv_predict(rows, X52, meta, lr_b, use_ranker=False)
    p_mlp, _ = _abl.cv_predict(rows, X52, meta, mlp_b, use_ranker=False)
    p52 = {ri: 0.35 * _abl.z_vec(p_rk[ri]) + 0.35 * _abl.z_vec(p_clf[ri]) + 0.15 * _abl.z_vec(p_lr[ri]) + 0.15 * _abl.z_vec(p_mlp[ri]) for ri in p_rk}

    # Exact Cell 41 shield: skip d_max >= 0.80 completely (leave 1..25 untouched)
    orders_cell41_parity = {}
    for ri, r in enumerate(rows):
        K = len(r["keys25"])
        if K < 3 or r["d_max"] >= 0.80 or ri not in p52:
            continue
        adj = p52[ri].copy()
        adj[0] += 0.2
        orders_cell41_parity[ri] = sorted(range(K), key=lambda i: -adj[i])

    res_c41, ranks_c41 = _ev.evaluate_orders(rows, orders_cell41_parity, v163_ranks)

    # Also test: apply C2a chosen swaps FIRST, or keep C2a on blind (has_covered_adduct=False) + ens52 on covered
    four_orig = json.loads((MAIN_ROOT / "artifacts/iter17_local_20261214/scores.json").read_bytes())
    from scripts.evaluate_iter17_np import challenger
    from scripts.evaluate_iter17_swap import swap
    specs_raw = json.loads((MAIN_ROOT / "artifacts/mist_np_gate_20261212/primary_queries.json").read_bytes())["rows"]
    spectra = {r["raw_key14"]: r["spectra"] for r in specs_raw if r["included_in_primary_metrics"]}
    COVERED = {"[M+H]+", "[M+Na]+", "[M+NH4]+", "[M-H2O+H]+"}

    c2a_chosen = {}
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
        for _, _, mid, ci in contenders[:15]:
            c2a_chosen[mid] = ci

    # Hybrid: if mid in c2a_chosen, apply C2a swap (fix R1 as C2a winner) and rerank R2-25 with p52; else unlock R1 with p52
    orders_c2a_plus_p52 = {}
    for ri, r in enumerate(rows):
        K = len(r["keys25"])
        if K < 3 or r["d_max"] >= 0.80 or ri not in p52:
            continue
        if r["mid"] in c2a_chosen:
            ord_ix = swap(list(range(K)), c2a_chosen[r["mid"]])
            sc = p52[ri]
            ord_ix = [ord_ix[0]] + sorted(ord_ix[1:], key=lambda i: -sc[i])
            orders_c2a_plus_p52[ri] = ord_ix
        else:
            adj = p52[ri].copy()
            adj[0] += 0.2
            orders_c2a_plus_p52[ri] = sorted(range(K), key=lambda i: -adj[i])

    res_c2a_p52, ranks_c2a_p52 = _ev.evaluate_orders(rows, orders_c2a_plus_p52, v163_ranks)

    for lbl, res, rks in [
        ("ens52_cell41_parity (skip dmax>=0.80 or K<3)", res_c41, ranks_c41),
        ("ens52_cell41_parity + C2a_R1_shield_on_blind", res_c2a_p52, ranks_c2a_p52),
    ]:
        print(f"\n[{lbl}]")
        for t in TIERS:
            a = res[t]["all"]
            ab = res[t]["canopus_absent_212"]
            blind = [r for r in rows if r["tier"] == t and not r["has_covered_adduct"]]
            b_v163 = np.mean([1.0 / v163_ranks[r["mid"]] if 1 <= v163_ranks[r["mid"]] <= 25 else 0.0 for r in blind])
            b_new = np.mean([1.0 / rks[r["mid"]] if 1 <= rks[r["mid"]] <= 25 else 0.0 for r in blind])
            print(
                f"  {t:2s} all: dBase={a['delta_MRR@25']:+.5f} dV163={a['delta_vs_v163_MRR@25']:+.5f} "
                f"CI={a['paired_bootstrap_95pct_vs_v163']} res={a['rescues']} totR1={a['rescues_total_to_1']} dmg={a['rank1_damage']} "
                f"| ab212={ab['delta_MRR@25']:+.5f} | blind_n42 dV163={b_new - b_v163:+.5f}"
            )


if __name__ == "__main__":
    main()
