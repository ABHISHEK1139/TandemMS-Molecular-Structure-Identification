"""Evaluate FIORA OS v1 with d_max<0.80 shield, negative-mode gating, and stacking on v164 (fix1_ens52_m0.35)."""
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

_abl_spec = importlib.util.spec_from_file_location("abl", WORKTREE_ROOT / "scripts" / "swarm_meta_ranker_ablation.py")
_abl = importlib.util.module_from_spec(_abl_spec)
_abl_spec.loader.exec_module(_abl)

def z(x):
    a = np.asarray(x, dtype=float)
    fin = np.isfinite(a)
    out = np.zeros(len(a))
    if fin.sum() >= 2 and a[fin].std() >= 1e-8:
        out[fin] = (a[fin] - a[fin].mean()) / a[fin].std()
    return out

def main():
    ranker = mri.Ens52MetaRanker(BUNDLE_DIR)
    with (MAIN_ROOT / "artifacts/scratch/swarm_meta_ranker_cache.pkl").open("rb") as f:
        rows = pickle.load(f)
    raw_rows = json.loads((MAIN_ROOT / "artifacts/mist_np_gate_20261212/baseline_rows.json").read_bytes())["rows"]
    ov = json.loads((MAIN_ROOT / "artifacts/validation/mist2026_20261212_canopus_np_training_overlap.json").read_bytes())
    absent_212 = set(ov["canopus_all_source_no_overlap_official_keys"])
    meta_ps = json.loads((MAIN_ROOT / "artifacts/scratch/np_gate_per_spec_meta.json").read_bytes())["by_raw_key14"]
    fiora_data = json.loads((MAIN_ROOT / "artifacts/scratch/fiora_np_per_spec_scores.json").read_bytes())
    fiora_mean = fiora_data["mean"]
    fiora_ps = fiora_data["per_spec"]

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

    # Identify FIORA-covered and negative-mode covered molecules
    cov_rks = set()
    neg_rks = set()
    ice_blind_rks = set()
    for rk, entry in meta_ps.items():
        sps = entry["spectra"]
        if not any(sp["ionization_mode"].lower().startswith("pos") and sp["adduct"] in ("[M+H]+", "[M+Na]+") for sp in sps):
            ice_blind_rks.add(rk)
        for sp in sps:
            if sp["adduct"] in ("[M+H]+", "[M-H]-", "[M]+", "[M]-") and sp["ce_mean"] and 1.0 < sp["ce_mean"] <= 100.0:
                cov_rks.add(rk)
                if sp["adduct"] in ("[M-H]-", "[M]-"):
                    neg_rks.add(rk)

    # Compute exact v164 OOF scores & orders
    v164_scores = {}
    v164_orders = {}
    for ri, r in enumerate(rows):
        K = len(r["keys25"])
        if K < 2 or r["d_max"] >= 0.80 or K < 3:
            v164_orders[ri] = list(range(K))
            continue
        top25_smi = raw_rows[ri]["ordered_smiles"][:25]
        X_inf = mri.build_ens52_features(top25_smi, r["cos8"], r["jn4"], r["d2_tan"], r["d2_cos"])
        sc = ranker.predict_fold(X_inf, fold_by_ri[ri])
        v164_scores[ri] = sc
        if r["mid"] in c2a_chosen:
            base_ord = swap(list(range(K)), c2a_chosen[r["mid"]])
            v164_orders[ri] = [base_ord[0]] + sorted(base_ord[1:], key=lambda i: -sc[i])
        else:
            adj = sc.copy(); adj[0] += 0.35
            v164_orders[ri] = sorted(range(K), key=lambda i: -adj[i])

    # Evaluate FIORA (1) standalone with d_max<0.80 shield, (2) stacked on v164
    def eval_fiora_shielded(base_on_v164: bool, w_f: float, keep1: bool, max_pos: int, neg_only: bool, lib_shield: float = 0.80, subset_filter=None):
        tiers_out = {}
        for t in TIERS:
            ev = []
            for ri, r in enumerate(rows):
                if r["tier"] != t: continue
                rr = raw_rows[ri]
                rk = rr["raw_truth_key14"]
                if subset_filter is not None and not subset_filter(rk):
                    continue
                mid = r["mid"]
                keys_orig = list(rr["ordered_official_keys"])
                top25_orig = list(rr["ordered_smiles"][:25])
                if base_on_v164:
                    ord_b = v164_orders[ri]
                    keys = [keys_orig[i] for i in ord_b] + keys_orig[len(ord_b):]
                    top25 = [top25_orig[i] for i in ord_b]
                else:
                    keys = list(keys_orig)
                    top25 = list(top25_orig)
                base_rk = keys.index(rr["truth_official_key14"]) + 1 if rr["truth_official_key14"] in keys else -1

                changed = False
                eligible = False
                if r["d_max"] < lib_shield and len(top25) >= 2 and (not neg_only or rk in neg_rks):
                    # Optionally use ONLY negative spectra if neg_only=True, else mean over all FIORA specs
                    if neg_only and mid in fiora_ps:
                        neg_sis = [str(si) for si, sp in enumerate(meta_ps[rk]["spectra"]) if sp["adduct"] in ("[M-H]-", "[M]-") and str(si) in fiora_ps[mid]]
                        ms = {}
                        for s in top25[:max_pos]:
                            vals = [fiora_ps[mid][si].get(s) for si in neg_sis if fiora_ps[mid][si].get(s) is not None]
                            if vals: ms[s] = float(np.mean(vals))
                    else:
                        ms = fiora_mean.get(mid, {})

                    arr = np.array([ms.get(s, np.nan) for s in top25[:max_pos]], float)
                    if np.isfinite(arr).sum() >= 2 and np.nanstd(arr) >= 1e-8:
                        eligible = True
                        zf = z(arr)
                        if base_on_v164 and ri in v164_scores:
                            # Combine v164 OOF score (reindexed to top25) + w_f * zf
                            s2i = {s: idx for idx, s in enumerate(top25_orig)}
                            base_sc = np.array([v164_scores[ri][s2i[s]] for s in top25[:max_pos]], float)
                            base_sc = z(base_sc)
                            if not keep1:
                                # Preserve same margin 0.35 on original v164 rank 0 if no C2a lock
                                pass
                            sc = base_sc + w_f * zf
                            if not keep1:
                                # Apply 0.35 margin to current leader unless blind C2a? Keep simple: check both keep1=True and free/margin
                                sc[0] += 0.35
                        else:
                            sc = w_f * zf - np.log(np.arange(1, len(top25[:max_pos]) + 1))

                        if keep1 or (base_on_v164 and mid in c2a_chosen):
                            ord_idx = [0] + sorted(range(1, len(top25[:max_pos])), key=lambda i: -sc[i])
                        else:
                            ord_idx = sorted(range(len(top25[:max_pos])), key=lambda i: -sc[i])
                        new_k = [keys[i] for i in ord_idx]
                        changed = (new_k != keys[:len(top25[:max_pos])])
                        keys[:len(top25[:max_pos])] = new_k

                after_rk = keys.index(rr["truth_official_key14"]) + 1 if rr["truth_official_key14"] in keys else -1
                ev.append(dict(
                    mid=mid, baseline_rank=base_rk, mist_rank=after_rk,
                    changed=changed, eligible=eligible,
                    stable=not rr["raw_identity_changed"], absent=rr["truth_official_key14"] in absent_212,
                ))
            tiers_out[t] = {
                "all": paired(ev),
                "identity_stable": paired([x for x in ev if x["stable"]]),
                "canopus_absent_212": paired([x for x in ev if x["absent"]]),
            }
        return tiers_out

    results = {}
    print("=== FIORA WITH d_max < 0.80 SHIELD (vs 0.372 baseline) ===")
    for neg_only in (False, True):
        for keep1 in (True, False):
            for w_f in (0.15, 0.30, 0.50):
                for max_pos in (10, 25):
                    tag = f"base_dmax80_negonly{int(neg_only)}_k1_{int(keep1)}_w{w_f}_top{max_pos}"
                    r_all = eval_fiora_shielded(False, w_f, keep1, max_pos, neg_only)
                    r_neg = eval_fiora_shielded(False, w_f, keep1, max_pos, neg_only, subset_filter=lambda rk: rk in neg_rks)
                    results[tag] = {"all": r_all, "neg_subset": r_neg}
                    dc, d1, d2 = r_all["DC"]["all"], r_all["D1"]["all"], r_all["D2"]["all"]
                    nd2 = r_neg["D2"]["all"]
                    print(f"  {tag:48s} | DC={dc['delta_MRR@25']:+.5f} (dmg={dc['rank1_damage']},2->1={dc['rescues']['2->1']}) | D1={d1['delta_MRR@25']:+.5f} (dmg={d1['rank1_damage']}) | D2={d2['delta_MRR@25']:+.5f} | negD2={nd2['delta_MRR@25']:+.5f}")

    print("\n=== FIORA STACKED ON TOP OF v164 (fix1_ens52_m0.35, delta vs v164) ===")
    for neg_only in (False, True):
        for keep1 in (True, False):
            for w_f in (0.15, 0.30, 0.50):
                for max_pos in (10, 25):
                    tag = f"v164_dmax80_negonly{int(neg_only)}_k1_{int(keep1)}_w{w_f}_top{max_pos}"
                    r_all = eval_fiora_shielded(True, w_f, keep1, max_pos, neg_only)
                    r_neg = eval_fiora_shielded(True, w_f, keep1, max_pos, neg_only, subset_filter=lambda rk: rk in neg_rks)
                    results[tag] = {"all": r_all, "neg_subset": r_neg}
                    dc, d1, d2 = r_all["DC"]["all"], r_all["D1"]["all"], r_all["D2"]["all"]
                    nd2 = r_neg["D2"]["all"]
                    print(f"  {tag:48s} | DC={dc['delta_MRR@25']:+.5f} (dmg={dc['rank1_damage']},2->1={dc['rescues']['2->1']}) | D1={d1['delta_MRR@25']:+.5f} (dmg={d1['rank1_damage']}) | D2={d2['delta_MRR@25']:+.5f} | negD2={nd2['delta_MRR@25']:+.5f}")

    (MAIN_ROOT / "artifacts/scratch/fiora_stacked_eval_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

if __name__ == "__main__":
    main()
