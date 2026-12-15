"""Independent end-to-end verification of artifacts/swarm_v164_bundle (zero-pickle bundle)."""
from __future__ import annotations

import importlib.util
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

MAIN_ROOT = Path(__file__).resolve().parents[2]
BUNDLE_DIR = MAIN_ROOT / "artifacts" / "swarm_v164_bundle"
WORKTREE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MAIN_ROOT))
sys.path.insert(0, str(BUNDLE_DIR))

import meta_ranker_infer as mri  # noqa: E402

_abl_spec = importlib.util.spec_from_file_location("abl", WORKTREE_ROOT / "scripts" / "swarm_meta_ranker_ablation.py")
_abl = importlib.util.module_from_spec(_abl_spec)
_abl_spec.loader.exec_module(_abl)

_ev_spec = importlib.util.spec_from_file_location("ev", WORKTREE_ROOT / "scripts" / "swarm_meta_ranker_eval.py")
_ev = importlib.util.module_from_spec(_ev_spec)
_ev_spec.loader.exec_module(_ev)

TIERS = ("DC", "D1", "D2")
COHORTS = ("all", "identity_stable", "canopus_absent_212", "canopus_absent_stable_199")


def main():
    # 1. Verify zero .pkl and size <= 2.5 MB
    files = [p for p in BUNDLE_DIR.iterdir() if p.is_file()]
    pkl_files = [p for p in files if p.suffix.lower() in (".pkl", ".pickle", ".joblib")]
    total_bytes = sum(p.stat().st_size for p in files)
    assert not pkl_files, f"Found forbidden pickle files: {pkl_files}"
    assert total_bytes <= 2.5 * 1024 * 1024, f"Bundle too large: {total_bytes}"
    print(f"Bundle files OK: {len(files)} files, {total_bytes} bytes ({total_bytes/1024/1024:.3f} MB), 0 pickles.")

    # 2. Load bundle and check metadata
    t0 = time.perf_counter()
    ranker = mri.Ens52MetaRanker(BUNDLE_DIR)
    t_load = time.perf_counter() - t0
    assert ranker.n_folds == 5, f"Expected 5 folds, got {ranker.n_folds}"
    assert len(ranker.feature_names) == 52, f"Expected 52 features, got {len(ranker.feature_names)}"
    print(f"Loaded Ens52MetaRanker in {t_load:.3f}s | weights={ranker.weights} | default_r1_margin={ranker.default_r1_margin}")

    # 3. Load cache & verify feature parity + OOF fold predictions via meta_ranker_infer
    with (MAIN_ROOT / "artifacts/scratch/swarm_meta_ranker_cache.pkl").open("rb") as f:
        rows = pickle.load(f)
    v163_eval, v163_ranks = _ev.v163_reference_orders(rows)

    X57, meta, fnames57 = _abl.build_features(rows, domain_invariant=True)
    drop_cols = {"d_max", "dmax_ge_80", "dmax_ge_825", "has_cos8", "n_jn4"}
    keep_52 = [i for i, n in enumerate(fnames57) if n not in drop_cols]
    X52_ref = X57[:, keep_52]
    assert [fnames57[i] for i in keep_52] == ranker.feature_names, "Feature name/order mismatch!"

    ri_arr = np.array([m[0] for m in meta])
    y_arr = np.array([m[2] for m in meta], dtype=np.int32)
    grp_arr = np.array([m[4] for m in meta])

    # Map each ri -> its GroupKFold validation fold
    gkf = GroupKFold(n_splits=5)
    fold_by_ri = {}
    for fold_idx, (_, va_idx) in enumerate(gkf.split(X52_ref, y_arr, groups=grp_arr)):
        for k in va_idx:
            fold_by_ri[int(ri_arr[k])] = fold_idx

    # Compute features & OOF predictions via meta_ranker_infer on all active rows (d_max < 0.80 & K >= 3)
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

    max_feat_diff = 0.0
    oof_scores = {}
    active_X_list = []
    pos = 0
    for ri, r in enumerate(rows):
        K = len(r["keys25"])
        if K < 2:
            continue
        X_ref_ri = X52_ref[pos:pos + K]
        pos += K
        if r["d_max"] >= 0.80 or K < 3:
            continue
        X_inf = mri.build_ens52_features(
            r["raw_ordered_smiles"][:25] if "raw_ordered_smiles" in r else
            json.loads((MAIN_ROOT / "artifacts/mist_np_gate_20261212/baseline_rows.json").read_bytes())["rows"][ri]["ordered_smiles"][:25]
            if False else [],
            r["cos8"], r["jn4"], r["d2_tan"], r["d2_cos"]
        ) if False else None
        # Note: get top25 SMILES from baseline_rows.json once
    raw_rows = json.loads((MAIN_ROOT / "artifacts/mist_np_gate_20261212/baseline_rows.json").read_bytes())["rows"]

    pos = 0
    for ri, r in enumerate(rows):
        K = len(r["keys25"])
        if K < 2:
            continue
        X_ref_ri = X52_ref[pos:pos + K]
        pos += K
        if r["d_max"] >= 0.80 or K < 3:
            continue
        top25_smi = raw_rows[ri]["ordered_smiles"][:25]
        X_inf = mri.build_ens52_features(top25_smi, r["cos8"], r["jn4"], r["d2_tan"], r["d2_cos"])
        diff = np.nanmax(np.abs(np.nan_to_num(X_inf, nan=-999.0) - np.nan_to_num(X_ref_ri, nan=-999.0)))
        max_feat_diff = max(max_feat_diff, float(diff))
        active_X_list.append((ri, top25_smi, X_inf, r["d_max"], r["mid"] in c2a_chosen))
        oof_scores[ri] = ranker.predict_fold(X_inf, fold_by_ri[ri])

    print(f"Verified 1,380 active rows feature parity: max_feat_diff={max_feat_diff:.2e}")
    assert max_feat_diff < 1e-4, f"Feature mismatch: {max_feat_diff}"

    # 4. Evaluate fix1_ens52_m0.35 and fix1_ens52_m0.45 using OOF predictions
    for margin in (0.35, 0.45):
        orders = {}
        for ri, r in enumerate(rows):
            K = len(r["keys25"])
            if K < 3 or r["d_max"] >= 0.80 or ri not in oof_scores:
                continue
            sc = oof_scores[ri]
            if r["mid"] in c2a_chosen:
                ord_ix = swap(list(range(K)), c2a_chosen[r["mid"]])
                orders[ri] = [ord_ix[0]] + sorted(ord_ix[1:], key=lambda i: -sc[i])
            else:
                adj = sc.copy()
                adj[0] += margin
                orders[ri] = sorted(range(K), key=lambda i: -adj[i])

        res, _ = _ev.evaluate_orders(rows, orders, v163_ranks)
        print(f"\n[Bundle OOF verify: fix1_ens52_m{margin:.2f}]")
        for t in TIERS:
            a = res[t]["all"]
            st = res[t]["identity_stable"]
            ab = res[t]["canopus_absent_212"]
            abst = res[t]["canopus_absent_stable_199"]
            print(
                f"  {t:2s}: all={a['delta_MRR@25']:+.5f} (v163 {a['delta_vs_v163_MRR@25']:+.5f}, CI={a['paired_bootstrap_95pct_vs_v163']}) "
                f"| st={st['delta_MRR@25']:+.5f} | ab212={ab['delta_MRR@25']:+.5f} | ab199={abst['delta_MRR@25']:+.5f} "
                f"| res={a['rescues']} 6_25={a['rescues_6_25_to_1']} totR1={a['rescues_total_to_1']} dmg={a['rank1_damage']}"
            )

    # 5. Benchmark full 5-fold ensemble runtime on 400 molecules via rerank_top25
    sample_400 = active_X_list[:400]
    t_inf0 = time.perf_counter()
    for _, top25_smi, X_inf, d_max, is_c2a in sample_400:
        _ = ranker.rerank_top25(top25_smi, X_inf, lib_max=d_max, c2a_locked_r1=is_c2a, r1_margin=0.35)
    t_400 = time.perf_counter() - t_inf0
    print(f"\n400-molecule full 5-fold rerank_top25 CPU time: {t_400:.2f}s")


if __name__ == "__main__":
    main()
