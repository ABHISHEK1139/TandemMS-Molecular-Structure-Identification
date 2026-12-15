"""Backtest true multi-spectrum (polarity, adduct, CE-bin) group adjudication on the 230 multi-group NP molecules."""
import json, math, statistics, sys, time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.score_iter17_np import ASSETS, ROWS_SHA, SPEC_SHA, checked, inference_function, inputs
from scripts.evaluate_iter17_np import COVERED, TIERS, challenger, moves
from scripts.evaluate_iter17_swap import swap
from scripts.evaluate_iter17_tail import EIGHT, FOUR, reproduce, z
from scripts.evaluate_mist_np_pair import paired

def spec_record_with_ce(s_raw, s_meta):
    ad = str(s_raw["adduct"])
    ce = s_meta["collision_energy_ev"]
    return SimpleNamespace(
        precursor_mz=float(s_raw["precursor_mz"]),
        ms2_mzs=s_raw["mz"],
        ms2_normalized_intensities=s_raw["intensity"],
        adduct=ad,
        ionization_mode="positive" if ad.endswith("+") else "negative",
        collision_energy_ev=ce if ce else None,
    )

def cond_key(s_meta, na_safe=False):
    pol = str(s_meta["ionization_mode"]).lower()
    ad = str(s_meta["adduct"])
    cb = s_meta["ce_bins10"]
    if cb is None:
        return (pol, ad, (-1,)) if na_safe else None
    return (pol, ad, tuple(int(x) for x in cb))

def adjudicate_pair(sa_by_si, sb_by_si, specs_meta, *, min_groups=2, group_win_frac=2/3, na_safe=False):
    grouped = {}
    for si, sp in enumerate(specs_meta):
        ck = cond_key(sp, na_safe=na_safe)
        if ck is None:
            continue
        sa = sa_by_si.get(si)
        sb = sb_by_si.get(si)
        if sa is not None and sb is not None and math.isfinite(sa) and math.isfinite(sb):
            grouped.setdefault(ck, []).append(sb - sa)
    n_valid = n_wins = 0
    for ck, deltas in sorted(grouped.items()):
        med = statistics.median(deltas)
        n_valid += 1
        if med > 0:
            n_wins += 1
    if n_valid < min_groups:
        return False, {"n_valid": n_valid, "n_wins": n_wins, "reason": "too_few_groups"}
    if n_wins / n_valid < group_win_frac:
        return False, {"n_valid": n_valid, "n_wins": n_wins, "reason": "below_win_fraction"}
    return True, {"n_valid": n_valid, "n_wins": n_wins, "reason": "swapped"}

def main():
    t0 = time.perf_counter()
    rows, spectra = inputs()
    meta = json.loads((ROOT / "artifacts/scratch/np_gate_per_spec_meta.json").read_text(encoding="utf-8"))["by_raw_key14"]
    ov = json.loads((ROOT / "artifacts/validation/mist2026_20261212_canopus_np_training_overlap.json").read_text(encoding="utf-8"))
    absent_212 = set(ov["canopus_all_source_no_overlap_official_keys"])
    four_orig = checked(ASSETS / "scores.json", "bc8a2fd9775f68e827c1527c6156b3b7a8a491611d3e9a6a3b860943613cc3b4")
    tail_res = json.loads((ROOT / "artifacts/iter17_tail_20261214/full/result.json").read_text(encoding="utf-8"))
    fiora_ps = {}
    fiora_p = ROOT / "artifacts/scratch/fiora_np_per_spec_scores.json"
    if fiora_p.exists():
        fiora_ps = json.loads(fiora_p.read_text(encoding="utf-8"))["per_spec"]

    # Identify all 230 NA-safe multi-group primary molecules
    e1_rks = set()
    e1_strict_rks = set()
    for rk, entry in meta.items():
        gs = {cond_key(sp, na_safe=False) for sp in entry["spectra"]} - {None}
        gn = {cond_key(sp, na_safe=True) for sp in entry["spectra"]} - {None}
        if len(gs) >= 2: e1_strict_rks.add(rk)
        if len(gn) >= 2: e1_rks.add(rk)

    # Deduplicate (raw_key14, top25) for all multi-group rows across DC/D1/D2
    slates_by_tok = {}
    qrows_by_tok_si = {}
    tok_by_mid = {}
    for r in rows:
        rk = r["raw_truth_key14"]
        if rk not in e1_rks:
            continue
        top = tuple(r["ordered_smiles"][:25])
        if len(top) < 2:
            continue
        tok = (rk, top)
        if tok not in slates_by_tok:
            uid = f"e{len(slates_by_tok)}"
            slates_by_tok[tok] = uid
            raw_sps = spectra[rk]
            meta_sps = meta[rk]["spectra"]
            for si, (sr, sm) in enumerate(zip(raw_sps, meta_sps)):
                sid = f"{uid}__{si}"
                qrows_by_tok_si[sid] = (list(top), [spec_record_with_ce(sr, sm)])
        tok_by_mid[r["mid"]] = slates_by_tok[tok]

    cache_file = ROOT / "artifacts/scratch/e1_per_spec_neural_scores.json"
    if cache_file.exists() and "--recompute" not in sys.argv:
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        tok_by_mid = cached["tok_by_mid"]
        neural_ps = {uid: {int(si): d for si, d in ps.items()} for uid, ps in cached["neural_ps"].items()}
        print(f"Loaded cached per-spectrum neural scores for {len(tok_by_mid)} rows", flush=True)
    else:
        print(f"E1 multi-group unique slates: {len(slates_by_tok)}, per-spectrum jobs: {len(qrows_by_tok_si)}", flush=True)
        fn, sha = inference_function()
        top25_map = {sid: v[0] for sid, v in qrows_by_tok_si.items()}
        q_map = {sid: v[1] for sid, v in qrows_by_tok_si.items()}
        v10_out, v9_out, cp_out, v11_out = fn(top25_map, q_map)

        # Combine per-spectrum 4-neural z-score per (uid, si, smi)
        W4 = (0.48, 0.22, 0.16, 0.14)
        neural_ps = {}  # uid -> {si: {smi: fused_z}}
        for sid, top in top25_map.items():
            uid, si_s = sid.split("__")
            si = int(si_s)
            mats = []
            ws = []
            for ch_dict, w in zip((v10_out, v9_out, cp_out, v11_out), W4):
                d = ch_dict.get(sid, {})
                arr = np.array([d.get(s, np.nan) if d.get(s) is not None else np.nan for s in top], float)
                fin = np.isfinite(arr)
                if fin.sum() >= 2 and arr[fin].std() >= 1e-9:
                    mats.append(z(arr))
                    ws.append(w)
            if ws:
                fused = np.average(mats, weights=ws, axis=0)
                neural_ps.setdefault(uid, {})[si] = {s: float(fused[i]) for i, s in enumerate(top)}

        cache_file.write_text(json.dumps({"tok_by_mid": tok_by_mid, "neural_ps": neural_ps}), encoding="utf-8")

    # Precompute C2 challenger picks (per tier) so we can test E1 guarding C2, E1 on baseline, E1 on Iter17
    c2_picks_by_tier = {}
    for t in TIERS:
        contenders = []
        for r in rows:
            if r["tier"] != t:
                continue
            mid = r["mid"]
            if mid not in four_orig["mapping"]:
                continue
            idx = four_orig["mapping"][mid]
            if not any(sp["adduct"] in COVERED for sp in spectra[mid.rsplit("_", 1)[0]]):
                pick = challenger(four_orig["slates"][idx], r["ordered_official_keys"][:25], four_orig["scores"][idx])
                if pick is not None:
                    contenders.append((pick[0], pick[1], mid, pick[2]))
        contenders.sort(key=lambda x: (-x[0], -x[1], x[2]))
        c2_picks_by_tier[t] = {mid: ci for _, _, mid, ci in contenders[:15]}

    def eval_e1_arm(mode: str, na_safe: bool, use_fiora: bool = False, min_groups: int = 2, win_frac: float = 2/3, filter_multigrp_only: bool = False, lib_shield: float = 0.80):
        out_tiers = {}
        for t in TIERS:
            eval_rows = []
            c2_chosen = c2_picks_by_tier[t]
            for r in rows:
                if r["tier"] != t:
                    continue
                rk = r["raw_truth_key14"]
                if filter_multigrp_only and rk not in (e1_rks if na_safe else e1_strict_rks):
                    continue
                mid = r["mid"]
                keys = list(r["ordered_official_keys"])
                top = list(r["ordered_smiles"][:25])
                base_rk = r["baseline_rank"]
                changed = False
                eligible = False

                # Base ordering if testing post-Iter17/C2
                if mode in ("post_c2_adjudicate_top2", "c2_guarded_by_e1"):
                    if mid in c2_chosen:
                        ci = c2_chosen[mid]
                        keys[:25] = swap(keys[:25], ci); top = swap(top, ci)
                if mode == "post_iter17_adjudicate_top2":
                    if mid in c2_chosen:
                        ci = c2_chosen[mid]
                        keys[:25] = swap(keys[:25], ci); top = swap(top, ci)
                    if mid in tail_res["mapping"]:
                        uid_t = tail_res["mapping"][mid]
                        orig_top = r["ordered_smiles"][:25]
                        s2i = {s: ii for ii, s in enumerate(orig_top)}
                        sig_cur = np.asarray([tail_res["recorded"][uid_t]["signal"][s2i[s]] for s in top], float)
                        sc = 0.31 * sig_cur - np.log(np.arange(1, len(top) + 1))
                        new_ord = [0] + sorted(range(1, len(top)), key=lambda ii: -sc[ii])
                        keys[:len(top)] = [keys[ii] for ii in new_ord]
                        top = [top[ii] for ii in new_ord]

                # Reference rank before E1 (for c2_guarded_by_e1 we compare against baseline with C2 unguarded vs C2 guarded)
                ref_rank = r["baseline_rank"] if mode == "baseline_adjudicate_top2" else (keys.index(r["truth_official_key14"]) + 1 if r["truth_official_key14"] in keys else -1)

                uid = tok_by_mid.get(mid)
                if uid and len(top) >= 2 and keys[0] != keys[1] and (lib_shield is None or r["d_max"] < lib_shield):
                    eligible = True
                    ps = neural_ps.get(uid, {})
                    fps = fiora_ps.get(mid, {})
                    a_smi, b_smi = top[0], top[1]
                    sa_map, sb_map = {}, {}
                    for si, d in ps.items():
                        va = d.get(a_smi); vb = d.get(b_smi)
                        if use_fiora and str(si) in fps:
                            fa = fps[str(si)].get(a_smi); fb = fps[str(si)].get(b_smi)
                            if fa is not None and fb is not None:
                                # z-normalize FIORA within top25 for that spectrum
                                vals = [v for v in fps[str(si)].values() if v is not None]
                                if len(vals) >= 2 and np.std(vals) >= 1e-8:
                                    m_f, sd_f = np.mean(vals), np.std(vals)
                                    va = (0.7 * va + 0.3 * (fa - m_f) / sd_f) if va is not None else None
                                    vb = (0.7 * vb + 0.3 * (fb - m_f) / sd_f) if vb is not None else None
                        sa_map[si] = va
                        sb_map[si] = vb
                    do_swap, info = adjudicate_pair(sa_map, sb_map, meta[rk]["spectra"], min_groups=min_groups, group_win_frac=win_frac, na_safe=na_safe)
                    if do_swap:
                        keys[0], keys[1] = keys[1], keys[0]
                        changed = True

                truth = r["truth_official_key14"]
                after_rk = keys.index(truth) + 1 if truth in keys else -1
                eval_rows.append(dict(
                    mid=mid, baseline_rank=ref_rank, mist_rank=after_rk,
                    changed=changed, eligible=eligible,
                    stable=not r["raw_identity_changed"], absent=truth in absent_212,
                ))
            out_tiers[t] = {
                "all": paired(eval_rows),
                "identity_stable": paired([x for x in eval_rows if x["stable"]]),
                "canopus_absent_212": paired([x for x in eval_rows if x["absent"]]),
            }
        return out_tiers

    arms = {}
    modes = ("baseline_adjudicate_top2", "post_iter17_adjudicate_top2")
    for mode in modes:
        for lib_shield in (None, 0.825, 0.80):
            for na_safe in (False, True):
                for use_fiora in ((False, True) if fiora_ps else (False,)):
                    sh_lbl = "noshield" if lib_shield is None else f"dmax{lib_shield}"
                    tag = f"{mode}_{sh_lbl}_nasafe{int(na_safe)}_fiora{int(use_fiora)}"
                    arms[tag] = {
                        "full_cohort": eval_e1_arm(mode, na_safe=na_safe, use_fiora=use_fiora, filter_multigrp_only=False, lib_shield=lib_shield),
                        "multigrp_only": eval_e1_arm(mode, na_safe=na_safe, use_fiora=use_fiora, filter_multigrp_only=True, lib_shield=lib_shield),
                    }

    out = {"elapsed_s": round(time.perf_counter() - t0, 1), "arms": arms}
    (ROOT / "artifacts/scratch/e1_np_eval_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\n=== E1 MULTISPECTRUM ADJUDICATION SUMMARY ===")
    for tag, res in arms.items():
        dc = res["full_cohort"]["DC"]["all"]
        d1 = res["full_cohort"]["D1"]["all"]
        d2 = res["full_cohort"]["D2"]["all"]
        ab = res["full_cohort"]["DC"]["canopus_absent_212"]
        mg = res["multigrp_only"]["D2"]["all"]
        print(f"  {tag:55s} | DC={dc['delta_MRR@25']:+.5f} (ab212={ab['delta_MRR@25']:+.5f}, dmg={dc['rank1_damage']}, 2->1={dc['rescues']['2->1']}) | D1={d1['delta_MRR@25']:+.5f} (dmg={d1['rank1_damage']}, 2->1={d1['rescues']['2->1']}) | D2={d2['delta_MRR@25']:+.5f} (dmg={d2['rank1_damage']}, 2->1={d2['rescues']['2->1']}) | mg_D2={mg['delta_MRR@25']:+.5f}")

if __name__ == "__main__":
    main()
