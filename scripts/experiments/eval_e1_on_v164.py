"""Test E1 multi-spectrum adjudication stacked on top of v164 (fix1_ens52_m0.35 OOF)."""
import importlib.util, json, pickle, sys
from pathlib import Path
import numpy as np
from sklearn.model_selection import GroupKFold

MAIN_ROOT = Path(__file__).resolve().parents[2]
BUNDLE_DIR = MAIN_ROOT / "artifacts" / "swarm_v164_bundle"
WORKTREE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MAIN_ROOT))
sys.path.insert(0, str(BUNDLE_DIR))

import meta_ranker_infer as mri
from scripts.evaluate_iter17_np import COVERED, TIERS, challenger
from scripts.evaluate_iter17_swap import swap
from scripts.evaluate_mist_np_pair import paired
from scripts.experiments.eval_e1_adjudication import adjudicate_pair

_abl_spec = importlib.util.spec_from_file_location("abl", WORKTREE_ROOT / "scripts" / "swarm_meta_ranker_ablation.py")
_abl = importlib.util.module_from_spec(_abl_spec)
_abl_spec.loader.exec_module(_abl)

def main():
    ranker = mri.Ens52MetaRanker(BUNDLE_DIR)
    with (MAIN_ROOT / "artifacts/scratch/swarm_meta_ranker_cache.pkl").open("rb") as f:
        rows = pickle.load(f)
    raw_rows = json.loads((MAIN_ROOT / "artifacts/mist_np_gate_20261212/baseline_rows.json").read_bytes())["rows"]
    ov = json.loads((MAIN_ROOT / "artifacts/validation/mist2026_20261212_canopus_np_training_overlap.json").read_bytes())
    absent_212 = set(ov["canopus_all_source_no_overlap_official_keys"])
    meta_ps = json.loads((MAIN_ROOT / "artifacts/scratch/np_gate_per_spec_meta.json").read_bytes())["by_raw_key14"]
    e1_cached = json.loads((MAIN_ROOT / "artifacts/scratch/e1_per_spec_neural_scores.json").read_bytes())
    tok_by_mid = e1_cached["tok_by_mid"]
    neural_ps = {uid: {int(si): d for si, d in ps.items()} for uid, ps in e1_cached["neural_ps"].items()}

    X57, meta, fnames57 = _abl.build_features(rows, domain_invariant=True)
    drop_cols = {"d_max", "dmax_ge_80", "dmax_ge_825", "has_cos8", "n_jn4"}
    keep_52 = [i for i, n in enumerate(fnames57) if n not in drop_cols]
    X52_ref = X57[:, keep_52]
    ri_arr = np.array([m[0] for m in meta])
    y_arr = np.array([m[2] for m in meta], dtype=np.int32)
    grp_arr = np.array([m[4] for m in meta])
    gkf = GroupKFold(n_splits=5)
    fold_by_ri = {}
    for fold_idx, (_, va_idx) in enumerate(gkf.split(X52_ref, y_arr, groups=grp_arr)):
        for k in va_idx:
            fold_by_ri[int(ri_arr[k])] = fold_idx

    four_orig = json.loads((MAIN_ROOT / "artifacts/iter17_local_20261214/scores.json").read_bytes())
    specs_raw = json.loads((MAIN_ROOT / "artifacts/mist_np_gate_20261212/primary_queries.json").read_bytes())["rows"]
    spectra = {r["raw_key14"]: r["spectra"] for r in specs_raw if r["included_in_primary_metrics"]}
    c2a_chosen = {}
    for t in TIERS:
        contenders = []
        for ri, r in enumerate(rows):
            if r["tier"] != t or r["mid"] not in four_orig["mapping"]: continue
            idx = four_orig["mapping"][r["mid"]]
            if not any(sp["adduct"] in COVERED for sp in spectra[r["mid"].rsplit("_", 1)[0]]):
                pick = challenger(four_orig["slates"][idx], r["keys25"], four_orig["scores"][idx])
                if pick is not None: contenders.append((pick[0], pick[1], r["mid"], pick[2]))
        contenders.sort(key=lambda x: (-x[0], -x[1], x[2]))
        for _, _, mid, ci in contenders[:15]:
            c2a_chosen[mid] = ci

    # Compute exact v164 fix1_ens52_m0.35 top-25 order per row
    v164_orders = {}
    pos = 0
    for ri, r in enumerate(rows):
        K = len(r["keys25"])
        if K < 2:
            v164_orders[ri] = list(range(K))
            continue
        pos += K
        if r["d_max"] >= 0.80 or K < 3:
            v164_orders[ri] = list(range(K))
            continue
        top25_smi = raw_rows[ri]["ordered_smiles"][:25]
        X_inf = mri.build_ens52_features(top25_smi, r["cos8"], r["jn4"], r["d2_tan"], r["d2_cos"])
        sc = ranker.predict_fold(X_inf, fold_by_ri[ri])
        if r["mid"] in c2a_chosen:
            ci = c2a_chosen[r["mid"]]
            # First apply C2a swap on 0..K-1, then KEEP1 on 1..K-1 (or match verify_v164_bundle lines 140+)
            # Wait: let's match exact C2a + KEEP1 order:
            base_ord = swap(list(range(K)), ci)
            v164_orders[ri] = [base_ord[0]] + sorted(base_ord[1:], key=lambda i: -sc[i])
        else:
            adj = sc.copy()
            adj[0] += 0.35
            v164_orders[ri] = sorted(range(K), key=lambda i: -adj[i])

    # Now test E1 on top of v164_orders
    def run_e1(apply_e1: bool, na_safe: bool, lib_shield: float, skip_c2a_blind: bool):
        res_t = {}
        for t in TIERS:
            ev = []
            for ri, r in enumerate(rows):
                if r["tier"] != t: continue
                mid = r["mid"]
                rr = raw_rows[ri]
                rk = rr["raw_truth_key14"]
                keys = list(rr["ordered_official_keys"])
                top25_smi = rr["ordered_smiles"][:25]
                ord_v164 = v164_orders[ri]
                keys_v164 = [keys[i] for i in ord_v164] + keys[len(ord_v164):]
                smis_v164 = [top25_smi[i] for i in ord_v164]
                v164_rank = keys_v164.index(rr["truth_official_key14"]) + 1 if rr["truth_official_key14"] in keys_v164 else -1

                changed = False
                eligible = False
                keys_after = list(keys_v164)
                if apply_e1 and len(smis_v164) >= 2 and keys_after[0] != keys_after[1] and r["d_max"] < lib_shield and not (skip_c2a_blind and mid in c2a_chosen):
                    uid = tok_by_mid.get(mid)
                    if uid:
                        eligible = True
                        ps = neural_ps.get(uid, {})
                        a_smi, b_smi = smis_v164[0], smis_v164[1]
                        sa_map = {si: d.get(a_smi) for si, d in ps.items()}
                        sb_map = {si: d.get(b_smi) for si, d in ps.items()}
                        do_swap, _ = adjudicate_pair(sa_map, sb_map, meta_ps[rk]["spectra"], min_groups=2, group_win_frac=2/3, na_safe=na_safe)
                        if do_swap:
                            keys_after[0], keys_after[1] = keys_after[1], keys_after[0]
                            changed = True
                after_rank = keys_after.index(rr["truth_official_key14"]) + 1 if rr["truth_official_key14"] in keys_after else -1
                ev.append(dict(
                    mid=mid, baseline_rank=v164_rank, mist_rank=after_rank,
                    changed=changed, eligible=eligible,
                    stable=not rr["raw_identity_changed"], absent=rr["truth_official_key14"] in absent_212,
                ))
            res_t[t] = {
                "all": paired(ev),
                "canopus_absent_212": paired([x for x in ev if x["absent"]]),
            }
        return res_t

    base_check = run_e1(False, False, 0.80, False)
    print("Check v164 vs baseline_rank=v164 (should be 0.0):", base_check["DC"]["all"]["delta_MRR@25"])
    for na_safe in (False, True):
        for sh in (0.80, 0.825):
            for sk in (True, False):
                out = run_e1(True, na_safe, sh, sk)
                dc, d1, d2 = out["DC"]["all"], out["D1"]["all"], out["D2"]["all"]
                print(f"E1 on v164 (nasafe={int(na_safe)}, sh={sh}, skipC2={int(sk)}) | DC={dc['delta_MRR@25']:+.5f} (dmg={dc['rank1_damage']}, 2->1={dc['rescues']['2->1']}, chg={dc['changed']}) | D1={d1['delta_MRR@25']:+.5f} (dmg={d1['rank1_damage']}, 2->1={d1['rescues']['2->1']}) | D2={d2['delta_MRR@25']:+.5f} (dmg={d2['rank1_damage']}, 2->1={d2['rescues']['2->1']})")

if __name__ == "__main__":
    main()
