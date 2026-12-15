"""Comprehensive Error & Oracle-Ceiling Audit for CASMI 2026.

Covers:
1. Frozen NP holdout cohorts (DC, D1, D2; all n=612, identity_stable n=580,
   canopus_absent_212 n=212, canopus_absent_stable_199 n=199, canopus_present_400 n=400).
   - MRR@25 lost to pool absence, rank >25, ranks 6..25, ranks 2..5
   - KEEP1=True block quantification (both raw baseline and post-v163 tail)
   - Rank-1 displacement & decoy collision audit (d_max bins, same-formula vs diff-formula)
   - Splits by d_max (<0.30, 0.30-0.60, 0.60-0.80, >=0.80), polarity/adduct, canopus_absent_212
   - Exact oracle ceilings (top-25 R1-unlocked, R1-locked, same-formula R1-unlocked, full-pool >25 rescue)
   - Multi-signal evaluation (12 neural + DreamsFP D2 + x1full + scorer_v2 + scorer_v80 + fpnet_fold0
     + spec2mol_np + NP/pop priors) with Rank-1 locked vs unlocked vs gated consensus
2. Local timsTOF holdout (artifacts/timstoof_holdout/cand_top50_cache.pkl, n=400 Enveda-180)
   with explicit provenance/overlap caveats.

Writes artifacts/validation/swarm_gap_audit_20261214.json.
Run with venv\\Scripts\\python.exe (RDKit 2026.03.3).
"""
from __future__ import annotations

import json
import pickle
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from rdkit import rdBase

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.evaluate_iter17_np import COVERED, TIERS, challenger  # noqa: E402
from scripts.evaluate_iter17_swap import swap  # noqa: E402
from scripts.evaluate_iter17_tail import EIGHT, FOUR  # noqa: E402
from scripts.evaluate_mist_np_pair import paired  # noqa: E402
from scripts.score_iter17_np import ASSETS, ROWS_SHA, SPEC_SHA, checked, formula, inputs  # noqa: E402


def z(x):
    a = np.asarray(x, dtype=float)
    fin = np.isfinite(a)
    out = np.zeros(len(a), dtype=float)
    if fin.sum() >= 2 and a[fin].std() >= 1e-8:
        out[fin] = (a[fin] - a[fin].mean()) / a[fin].std()
    return out


def mrr_at_25(ranks: list[int]) -> float:
    return float(np.mean([1.0 / r if 1 <= r <= 25 else 0.0 for r in ranks]))


def summarize_ranks(ranks: list[int]) -> dict:
    n = len(ranks)
    if n == 0:
        return {"n": 0}
    arr = np.asarray(ranks, dtype=int)
    valid = arr > 0
    rr = np.where(valid & (arr <= 25), 1.0 / np.maximum(arr, 1), 0.0)
    return {
        "n": int(n),
        "MRR@25": float(rr.mean()),
        "pool_coverage": float(valid.mean()),
        "Recall@1": float((valid & (arr == 1)).mean()),
        "Recall@5": float((valid & (arr <= 5)).mean()),
        "Recall@10": float((valid & (arr <= 10)).mean()),
        "Recall@25": float((valid & (arr <= 25)).mean()),
        "Recall@100": float((valid & (arr <= 100)).mean()),
        "n_absent": int((~valid).sum()),
        "n_r1": int((arr == 1).sum()),
        "n_r2_5": int(((arr >= 2) & (arr <= 5)).sum()),
        "n_r6_25": int(((arr >= 6) & (arr <= 25)).sum()),
        "n_gt25": int((arr > 25).sum()),
        "mrr_lost_absent": float((~valid).sum() / n),
        "mrr_lost_gt25": float((arr > 25).sum() / n),
        "mrr_lost_r6_25": float(np.sum(np.where((arr >= 6) & (arr <= 25), 1.0 - 1.0 / np.maximum(arr, 1), 0.0)) / n),
        "mrr_lost_r2_5": float(np.sum(np.where((arr >= 2) & (arr <= 5), 1.0 - 1.0 / np.maximum(arr, 1), 0.0)) / n),
        "mrr_lost_in_top25_total": float(np.sum(np.where((arr >= 2) & (arr <= 25), 1.0 - 1.0 / np.maximum(arr, 1), 0.0)) / n),
    }


def eval_pair_summary(base_ranks: list[int], new_ranks: list[int]) -> dict:
    b = np.asarray(base_ranks, dtype=int)
    a = np.asarray(new_ranks, dtype=int)
    n = len(b)
    base_rr = np.where((b > 0) & (b <= 25), 1.0 / np.maximum(b, 1), 0.0)
    new_rr = np.where((a > 0) & (a <= 25), 1.0 / np.maximum(a, 1), 0.0)
    delta = new_rr - base_rr
    rng = np.random.default_rng(20261212)
    boot = np.array([delta[rng.integers(0, n, n)].mean() for _ in range(2000)])
    return {
        "n": int(n),
        "base_mrr25": float(base_rr.mean()),
        "new_mrr25": float(new_rr.mean()),
        "delta_mrr25": float(delta.mean()),
        "ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
        "base_r1": float((b == 1).mean()),
        "new_r1": float((a == 1).mean()),
        "new_r5": float(((a > 0) & (a <= 5)).mean()),
        "new_r25": float(((a > 0) & (a <= 25)).mean()),
        "rescues_total": int(((b > 1) & (a == 1)).sum()),
        "rescues_gt25_to_1": int((((b > 25) | (b <= 0)) & (a == 1)).sum()),
        "rescues_2_to_1": int(((b == 2) & (a == 1)).sum()),
        "rescues_3_to_1": int(((b == 3) & (a == 1)).sum()),
        "rescues_4_to_1": int(((b == 4) & (a == 1)).sum()),
        "rescues_5_to_1": int(((b == 5) & (a == 1)).sum()),
        "rescues_6_25_to_1": int(((b >= 6) & (b <= 25) & (a == 1)).sum()),
        "rank1_damage": int(((b == 1) & (a != 1)).sum()),
        "truth_improved": int(((a > 0) & ((b <= 0) | (a < b))).sum()),
        "truth_worsened": int(((b > 0) & ((a <= 0) | (a > b))).sum()),
    }


def compute_rank_from_perm(keys: list[str], perm: list[int], truth: str) -> int:
    # perm reorders a prefix (e.g. top-25 or full pool)
    k = len(perm)
    new_keys = [keys[i] for i in perm] + keys[k:]
    return new_keys.index(truth) + 1 if truth in new_keys else -1


def dmax_bin(d: float) -> str:
    if d < 0.30:
        return "<0.30"
    if d < 0.60:
        return "0.30-0.60"
    if d < 0.80:
        return "0.60-0.80"
    return ">=0.80"


def dmax_subbin(d: float) -> str:
    if d < 0.30:
        return "<0.30"
    if d < 0.60:
        return "0.30-0.60"
    if d < 0.80:
        return "0.60-0.80"
    if d < 0.825:
        return "0.80-0.825"
    return ">=0.825"


def run_np_audit() -> dict:
    assert rdBase.rdkitVersion == "2026.03.3"
    rows, spectra = inputs()
    tail_res = json.loads((ROOT / "artifacts/iter17_tail_20261214/full/result.json").read_text(encoding="utf-8"))
    four_orig = checked(ASSETS / "scores.json", "bc8a2fd9775f68e827c1527c6156b3b7a8a491611d3e9a6a3b860943613cc3b4")
    four_ext = checked(ASSETS / "tail_extension.json", "845caed5fa8c4b6b4438ed859ebba1c7ffcf06f382ad4e59be1113543bf73927")
    ov = json.loads((ROOT / "artifacts/validation/mist2026_20261212_canopus_np_training_overlap.json").read_text(encoding="utf-8"))
    absent_212 = set(ov["canopus_all_source_no_overlap_official_keys"])

    with (ROOT / "artifacts/scratch/np_extra_scores_20261214.pkl").open("rb") as f:
        extra_pkl = pickle.load(f)

    uid_by_mid = extra_pkl["uid_by_mid"]
    sc_models = extra_pkl["scores_by_model"]
    np_prior = extra_pkl["np_prior"]
    pop_prior = extra_pkl["pop_prior"]

    # Precompute D2 tan+cos score on top-25 and full-pool per mid
    # Note: validate_v163_gate computes 0.5*z(tan)+0.5*z(cos) over top-25, then z().
    def get_extra_sig(mid: str, model_name: str, top_n: int | None = 25) -> np.ndarray | None:
        uid = uid_by_mid[mid]
        raw = sc_models[model_name][uid]
        if model_name in ("dreamsfp_d2", "fpnet_fold0"):
            tan, cos = raw
            if top_n is not None:
                tan = tan[:top_n]
                cos = cos[:top_n]
            if len(tan) == 0:
                return np.zeros(0, dtype=float)
            return z(0.5 * z(tan) + 0.5 * z(cos))
        else:
            arr = raw[:top_n] if top_n is not None else raw
            if len(arr) == 0:
                return np.zeros(0, dtype=float)
            return z(arr)

    # Precompute Iter17 12-model linear + rrf components (for tail_res rows)
    def build_v163_signal(alpha_jn: float = 0.65, w_d2: float = 0.15, rrf_alpha: float = 0.25):
        out = {}
        for uid, rec in tail_res["recorded"].items():
            ch = rec["channels"]
            mat = np.asarray([ch[m] for m in EIGHT], dtype=float)
            first_z = z((mat.T @ np.array(list(EIGHT.values()))).ravel())
            mid_ex = next(m for m, u in tail_res["mapping"].items() if u == uid)
            src = four_orig if mid_ex in four_orig["mapping"] else four_ext
            raw4 = src["scores"][src["mapping"][mid_ex]]
            norm4, w4 = [], []
            for wt, col in zip(FOUR, np.asarray(raw4, float).T):
                fin = np.isfinite(col)
                if fin.sum() >= 2 and col[fin].std() >= 1e-9:
                    zc = np.zeros_like(col)
                    zc[fin] = (col[fin] - col[fin].mean()) / col[fin].std()
                    norm4.append(zc)
                    w4.append(wt)
            sec_z = z(np.average(norm4, weights=w4, axis=0)) if w4 else first_z
            lin_12 = z((1.0 - alpha_jn) * first_z + alpha_jn * sec_z)
            d2_s = get_extra_sig(mid_ex, "dreamsfp_d2", 25)
            lin = z((1.0 - w_d2) * lin_12 + w_d2 * d2_s) if w_d2 > 0 else lin_12
            extra = [d2_s] if w_d2 > 0 else []
            full_mat = np.vstack([mat] + ([norm4] if w4 else []) + ([np.asarray(extra)] if extra else []))
            ranks = (-full_mat).argsort(kind="stable", axis=1).argsort(axis=1)
            rrf_z = z((1.0 / (4.0 + ranks)).sum(axis=0))
            out[uid] = z((1.0 - rrf_alpha) * lin + rrf_alpha * rrf_z)
        return out

    v162_sig = build_v163_signal(0.45, 0.0, 0.25)
    v163_sig = build_v163_signal(0.65, 0.15, 0.25)

    # Also compute per-row metadata (adduct class, polarity, formula relation, v163 rank, etc.)
    row_meta = {}
    for tier in TIERS:
        cohort = [r for r in rows if r["tier"] == tier]
        # Cell 40 blind_proxy challengers
        contenders_blind = []
        contenders_all_weak = []
        for r in cohort:
            mid = r["mid"]
            if mid not in four_orig["mapping"]:
                continue
            idx = four_orig["mapping"][mid]
            qk = mid.rsplit("_", 1)[0]
            blind = not any(sp["adduct"] in COVERED for sp in spectra[qk])
            pick = challenger(four_orig["slates"][idx], r["ordered_official_keys"][:25], four_orig["scores"][idx])
            if pick is not None:
                contenders_all_weak.append((pick[0], pick[1], mid, pick[2]))
                if blind:
                    contenders_blind.append((pick[0], pick[1], mid, pick[2]))
        contenders_blind.sort(key=lambda x: (-x[0], -x[1], x[2]))
        contenders_all_weak.sort(key=lambda x: (-x[0], -x[1], x[2]))
        chosen_blind_15 = {mid: ci for _, _, mid, ci in contenders_blind[:15]}
        chosen_all_weak_15 = {mid: ci for _, _, mid, ci in contenders_all_weak[:15]}
        chosen_all_weak_uncap = {mid: ci for _, _, mid, ci in contenders_all_weak}

        for r in cohort:
            mid = r["mid"]
            qk = mid.rsplit("_", 1)[0]
            sps = spectra[qk]
            adducts = sorted({sp["adduct"] for sp in sps})
            is_blind = not any(sp["adduct"] in COVERED for sp in sps)
            has_pos = any(sp["adduct"].endswith("+") for sp in sps)
            has_neg = any(sp["adduct"].endswith("-") for sp in sps)
            pol_group = "pos_only" if (has_pos and not has_neg) else ("neg_only" if (has_neg and not has_pos) else "dual_pos_neg")
            # Primary adduct (most frequent, tie-break [M+H]+ then [M-H]-)
            ad_cnt = Counter(sp["adduct"] for sp in sps)
            prim_ad = max(adducts, key=lambda a: (ad_cnt[a], a == "[M+H]+", a == "[M-H]-"))

            keys = list(r["ordered_official_keys"])
            smis = list(r["ordered_smiles"])
            top25_smis = smis[:25]
            truth = r["truth_official_key14"]
            br = r["baseline_rank"]
            assert br == (keys.index(truth) + 1 if truth in keys else -1)

            same_formula_r1 = None
            if br >= 2 and len(smis) >= 1:
                same_formula_r1 = (formula(smis[br - 1]) == formula(smis[0]))
            has_same_formula_in_top25 = len(top25_smis) >= 2 and any(formula(s) == formula(top25_smis[0]) for s in top25_smis[1:])

            # Evaluate v162, v163, tail_only, c2_swap_all_weak_uncap
            def _apply(sig_map, r1_mode, w_log, chosen_map):
                k_cur = list(keys)
                t_cur = list(top25_smis)
                if mid in chosen_map:
                    ci = chosen_map[mid]
                    if r1_mode == "swap":
                        k_cur[:25] = swap(k_cur[:25], ci)
                        t_cur = swap(t_cur, ci)
                    elif r1_mode == "move_to_front":
                        k_cur = [k_cur[ci], *k_cur[:ci], *k_cur[ci + 1:]]
                        t_cur = [t_cur[ci], *t_cur[:ci], *t_cur[ci + 1:]]
                if sig_map is not None and mid in tail_res["mapping"]:
                    uid = tail_res["mapping"][mid]
                    s2i = {s: ii for ii, s in enumerate(top25_smis)}
                    sig_cur = np.asarray([sig_map[uid][s2i[s]] for s in t_cur], float)
                    sc = w_log * sig_cur - np.log(np.arange(1, len(t_cur) + 1))
                    new_ord = [0] + sorted(range(1, len(t_cur)), key=lambda ii: -sc[ii])
                    k_cur[:len(t_cur)] = [k_cur[ii] for ii in new_ord]
                return k_cur.index(truth) + 1 if truth in k_cur else -1

            rk_v162 = _apply(v162_sig, "move_to_front", 0.31, chosen_blind_15)
            rk_v163 = _apply(v163_sig, "swap", 0.45, chosen_blind_15)
            rk_tail12 = _apply(v162_sig, "none", 0.31, {})
            rk_c2_all_uncap = _apply(None, "swap", 0.0, chosen_all_weak_uncap)
            rk_c2_all_15 = _apply(None, "swap", 0.0, chosen_all_weak_15)

            row_meta[mid] = {
                "mid": mid,
                "tier": tier,
                "qk": qk,
                "d_max": float(r["d_max"]),
                "d_bin": dmax_bin(r["d_max"]),
                "d_subbin": dmax_subbin(r["d_max"]),
                "stable": not r["raw_identity_changed"],
                "absent": truth in absent_212,
                "blind_adduct": is_blind,
                "pol_group": pol_group,
                "prim_adduct": prim_ad,
                "n_cands": len(keys),
                "br": br,
                "same_formula_r1": same_formula_r1,
                "has_same_formula_top25": has_same_formula_in_top25,
                "in_tail": mid in tail_res["mapping"],
                "in_four_orig": mid in four_orig["mapping"],
                "rk_v162": rk_v162,
                "rk_v163": rk_v163,
                "rk_tail12": rk_tail12,
                "rk_c2_all15": rk_c2_all_15,
                "rk_c2_all_uncap": rk_c2_all_uncap,
                "truth": truth,
            }

    # Build cohort selectors
    def get_cohorts(tier: str):
        sub = [r for r in rows if r["tier"] == tier]
        return {
            "all": sub,
            "identity_stable": [r for r in sub if row_meta[r["mid"]]["stable"]],
            "canopus_absent_212": [r for r in sub if row_meta[r["mid"]]["absent"]],
            "canopus_absent_stable_199": [r for r in sub if row_meta[r["mid"]]["absent"] and row_meta[r["mid"]]["stable"]],
            "canopus_present_400": [r for r in sub if not row_meta[r["mid"]]["absent"]],
        }

    # 1. Decomposition & Oracles per tier x cohort
    decomposition = {}
    oracles = {}
    keep1_audit = {}
    splits = {}

    for tier in TIERS:
        decomposition[tier] = {}
        oracles[tier] = {}
        keep1_audit[tier] = {}
        cohorts = get_cohorts(tier)
        for cname, sub in cohorts.items():
            n = len(sub)
            metas = [row_meta[r["mid"]] for r in sub]
            brs = [m["br"] for m in metas]
            v163_rks = [m["rk_v163"] for m in metas]
            v162_rks = [m["rk_v162"] for m in metas]

            # Baseline breakdown
            base_sum = summarize_ranks(brs)
            # Same-formula vs diff-formula among ranks 2..25
            r2_25 = [m for m in metas if 2 <= m["br"] <= 25]
            r2_25_sf = [m for m in r2_25 if m["same_formula_r1"] is True]
            r2_25_df = [m for m in r2_25 if m["same_formula_r1"] is False]
            r2_25_tail = [m for m in r2_25 if m["in_tail"]]
            r2_25_ge80 = [m for m in r2_25 if m["d_max"] >= 0.80]
            r2_25_d30_80 = [m for m in r2_25 if 0.30 <= m["d_max"] < 0.80]
            r2_25_lt30 = [m for m in r2_25 if m["d_max"] < 0.30]

            # After v163, how many truths sit at Rank 2 (or 2..25) blocked solely by KEEP1?
            v163_r2 = [m for m in metas if m["rk_v163"] == 2]
            v163_r2_25 = [m for m in metas if 2 <= m["rk_v163"] <= 25]

            decomposition[tier][cname] = {
                "baseline": base_sum,
                "v162_vs_baseline": eval_pair_summary(brs, v162_rks),
                "v163_vs_baseline": eval_pair_summary(brs, v163_rks),
                "r2_25_formula_split": {
                    "total_r2_25": len(r2_25),
                    "same_formula_r1_count": len(r2_25_sf),
                    "diff_formula_r1_count": len(r2_25_df),
                    "same_formula_mrr_lost_to_r1": float(sum(1.0 - 1.0 / m["br"] for m in r2_25_sf) / n),
                    "diff_formula_mrr_lost_to_r1": float(sum(1.0 - 1.0 / m["br"] for m in r2_25_df) / n),
                    "by_dmax": {
                        "lt_0.30": len(r2_25_lt30),
                        "0.30_to_0.80": len(r2_25_d30_80),
                        "ge_0.80": len(r2_25_ge80),
                    },
                },
                "c2a_all_weak_15_vs_baseline": eval_pair_summary(brs, [m["rk_c2_all15"] for m in metas]),
                "c2a_all_weak_uncapped_vs_baseline": eval_pair_summary(brs, [m["rk_c2_all_uncap"] for m in metas]),
            }

            keep1_audit[tier][cname] = {
                "baseline_r2_25_count": len(r2_25),
                "baseline_r2_25_mrr_lost_to_r1": float(sum(1.0 - 1.0 / m["br"] for m in r2_25) / n),
                "baseline_r2_25_tail_eligible_count": len(r2_25_tail),
                "baseline_r2_25_tail_mrr_lost_to_r1": float(sum(1.0 - 1.0 / m["br"] for m in r2_25_tail) / n),
                "post_v163_at_rank2_count": len(v163_r2),
                "post_v163_at_rank2_mrr_left_on_table": float(0.5 * len(v163_r2) / n),
                "post_v163_r2_25_count": len(v163_r2_25),
                "post_v163_r2_25_mrr_left_on_table": float(sum(1.0 - 1.0 / m["rk_v163"] for m in v163_r2_25) / n),
                "post_v163_r2_25_in_tail_mrr_left": float(
                    sum(1.0 - 1.0 / m["rk_v163"] for m in v163_r2_25 if m["in_tail"]) / n
                ),
            }

            # Oracle ceilings
            def _oracle_mrr(cond_fn, locked_r1: bool = False, include_gt25: bool = False) -> dict:
                new_rks = []
                for m in metas:
                    r = m["br"]
                    if r <= 0:
                        new_rks.append(-1)
                    elif r == 1:
                        new_rks.append(1)
                    elif r <= 25:
                        if cond_fn(m):
                            new_rks.append(2 if locked_r1 else 1)
                        else:
                            new_rks.append(r)
                    else:
                        if include_gt25 and cond_fn(m):
                            new_rks.append(2 if locked_r1 else 1)
                        else:
                            new_rks.append(r)
                return eval_pair_summary(brs, new_rks)

            oracles[tier][cname] = {
                "top25_R1_unlocked_all": _oracle_mrr(lambda m: True, locked_r1=False, include_gt25=False),
                "top25_R1_unlocked_dmax_lt_0.825": _oracle_mrr(lambda m: m["d_max"] < 0.825, locked_r1=False, include_gt25=False),
                "top25_R1_unlocked_dmax_lt_0.80": _oracle_mrr(lambda m: m["d_max"] < 0.80, locked_r1=False, include_gt25=False),
                "top25_R1_unlocked_same_formula": _oracle_mrr(lambda m: m["same_formula_r1"] is True, locked_r1=False, include_gt25=False),
                "top25_R1_unlocked_same_formula_dmax_lt_0.825": _oracle_mrr(
                    lambda m: (m["same_formula_r1"] is True) and m["d_max"] < 0.825, locked_r1=False, include_gt25=False
                ),
                "top25_R1_locked_KEEP1": _oracle_mrr(lambda m: True, locked_r1=True, include_gt25=False),
                "full_pool_rescue_gt25_to_R1": _oracle_mrr(lambda m: True, locked_r1=False, include_gt25=True),
                "full_pool_rescue_gt25_ONLY_to_R1": eval_pair_summary(
                    brs, [1 if m["br"] > 25 else m["br"] for m in metas]
                ),
                "full_pool_rescue_gt25_ONLY_to_R2": eval_pair_summary(
                    brs, [2 if m["br"] > 25 else m["br"] for m in metas]
                ),
            }

        # Splits on full cohort (n=612) for this tier
        full_metas = [row_meta[r["mid"]] for r in cohorts["all"]]
        splits[tier] = {"by_dmax": {}, "by_dmax_subbin": {}, "by_polarity": {}, "by_adduct_blind": {}, "by_primary_adduct": {}}
        for b in ("<0.30", "0.30-0.60", "0.60-0.80", ">=0.80"):
            grp = [m for m in full_metas if m["d_bin"] == b]
            splits[tier]["by_dmax"][b] = {
                "baseline": summarize_ranks([m["br"] for m in grp]),
                "v163": summarize_ranks([m["rk_v163"] for m in grp]),
                "delta_v163": mrr_at_25([m["rk_v163"] for m in grp]) - mrr_at_25([m["br"] for m in grp]),
                "oracle_top25_r1_unlocked_mrr": float(np.mean([1.0 if 1 <= m["br"] <= 25 else 0.0 for m in grp])) if grp else 0.0,
            }
        for b in ("<0.30", "0.30-0.60", "0.60-0.80", "0.80-0.825", ">=0.825"):
            grp = [m for m in full_metas if m["d_subbin"] == b]
            splits[tier]["by_dmax_subbin"][b] = {
                "baseline": summarize_ranks([m["br"] for m in grp]),
                "v163": summarize_ranks([m["rk_v163"] for m in grp]),
            }
        for p in ("pos_only", "neg_only", "dual_pos_neg"):
            grp = [m for m in full_metas if m["pol_group"] == p]
            splits[tier]["by_polarity"][p] = {
                "baseline": summarize_ranks([m["br"] for m in grp]),
                "v163": summarize_ranks([m["rk_v163"] for m in grp]),
                "delta_v163": (mrr_at_25([m["rk_v163"] for m in grp]) - mrr_at_25([m["br"] for m in grp])) if grp else 0.0,
            }
        for bname, cond in [("blind_no_covered_adduct", True), ("has_covered_adduct", False)]:
            grp = [m for m in full_metas if m["blind_adduct"] is cond]
            splits[tier]["by_adduct_blind"][bname] = {
                "baseline": summarize_ranks([m["br"] for m in grp]),
                "v163": summarize_ranks([m["rk_v163"] for m in grp]),
                "delta_v163": (mrr_at_25([m["rk_v163"] for m in grp]) - mrr_at_25([m["br"] for m in grp])) if grp else 0.0,
            }
        ad_counts = Counter(m["prim_adduct"] for m in full_metas)
        for ad, cnt in ad_counts.most_common():
            grp = [m for m in full_metas if m["prim_adduct"] == ad]
            splits[tier]["by_primary_adduct"][ad] = {
                "baseline": summarize_ranks([m["br"] for m in grp]),
                "v163": summarize_ranks([m["rk_v163"] for m in grp]),
            }

    # 2. Multi-signal Evaluation (Task 2(iii)):
    # Build per-row signal dictionary over top-25 AND full pool!
    # Also evaluate standalone signals on top-25 and full-pool.
    def get_12_signal(mid: str) -> np.ndarray | None:
        if mid not in tail_res["mapping"]:
            return None
        uid = tail_res["mapping"][mid]
        rec = tail_res["recorded"][uid]
        ch = rec["channels"]
        mat = np.asarray([ch[m] for m in EIGHT], dtype=float)
        first_z = z((mat.T @ np.array(list(EIGHT.values()))).ravel())
        src = four_orig if mid in four_orig["mapping"] else four_ext
        raw4 = src["scores"][src["mapping"][mid]]
        norm4, w4 = [], []
        for wt, col in zip(FOUR, np.asarray(raw4, float).T):
            fin = np.isfinite(col)
            if fin.sum() >= 2 and col[fin].std() >= 1e-9:
                zc = np.zeros_like(col)
                zc[fin] = (col[fin] - col[fin].mean()) / col[fin].std()
                norm4.append(zc)
                w4.append(wt)
        sec_z = z(np.average(norm4, weights=w4, axis=0)) if w4 else first_z
        return first_z, sec_z, mat, norm4, w4

    # Check standalone signals on top-25 and full-pool
    standalone_signals = {}
    model_names_extra = ["dreamsfp_d2", "scorer_x1full", "scorer_v2", "scorer_v80", "fpnet_fold0", "spec2mol_fp", "spec2mol_ct"]

    def _eval_signal_fn(score_fn, scope_top25: bool = True, keep1: bool = True, gate_dmax: float = 0.80,
                        w_log: float = 0.0, r1_margin: float | None = None, same_formula_r1_only: bool = False):
        res_tiers = {}
        for tier in TIERS:
            cohorts = get_cohorts(tier)
            res_tiers[tier] = {}
            for cname, sub in cohorts.items():
                brs = []
                nrs = []
                for r in sub:
                    mid = r["mid"]
                    keys = r["ordered_official_keys"]
                    smis = r["ordered_smiles"]
                    truth = r["truth_official_key14"]
                    br = r["baseline_rank"]
                    brs.append(br)
                    k_lim = min(25, len(keys)) if scope_top25 else len(keys)
                    if k_lim <= 1 or r["d_max"] >= gate_dmax:
                        nrs.append(br)
                        continue
                    sig = score_fn(r, k_lim)
                    if sig is None or len(sig) != k_lim or not np.isfinite(sig).any():
                        nrs.append(br)
                        continue
                    sig = np.nan_to_num(sig, nan=0.0)
                    sc = sig - w_log * np.log(np.arange(1, k_lim + 1)) if w_log > 0 else sig
                    if keep1:
                        ord_idx = [0] + sorted(range(1, k_lim), key=lambda i: -sc[i])
                    else:
                        if r1_margin is None and not same_formula_r1_only:
                            ord_idx = sorted(range(k_lim), key=lambda i: -sc[i])
                        else:
                            # Gated Rank-1 unlock: rank 1 can be dethroned only if challenger meets formula & margin gate
                            cands = []
                            for i in range(1, k_lim):
                                if same_formula_r1_only and formula(smis[i]) != formula(smis[0]):
                                    continue
                                if keys[i] == keys[0]:
                                    continue
                                diff = float(sc[i] - sc[0])
                                if (r1_margin is None and diff > 0) or (r1_margin is not None and diff >= r1_margin):
                                    cands.append((diff, i))
                            if cands:
                                best_i = max(cands, key=lambda x: (x[0], -x[1]))[1]
                                rest = sorted([i for i in range(k_lim) if i != best_i], key=lambda i: -sc[i])
                                ord_idx = [best_i] + rest
                            else:
                                ord_idx = [0] + sorted(range(1, k_lim), key=lambda i: -sc[i])
                    nrs.append(compute_rank_from_perm(keys, ord_idx, truth))
                res_tiers[tier][cname] = eval_pair_summary(brs, nrs)
        return res_tiers

    # Standalone models (pure ranking, w_log=0, R1 unlocked on d_max < 0.80, top25 and full_pool)
    for mname in model_names_extra:
        standalone_signals[f"{mname}_top25_d80_R1free"] = _eval_signal_fn(
            lambda r, k, mn=mname: get_extra_sig(r["mid"], mn, k),
            scope_top25=True, keep1=False, gate_dmax=0.80, w_log=0.0,
        )
        standalone_signals[f"{mname}_fullpool_d80_R1free"] = _eval_signal_fn(
            lambda r, k, mn=mname: get_extra_sig(r["mid"], mn, k),
            scope_top25=False, keep1=False, gate_dmax=0.80, w_log=0.0,
        )

    # Also standalone priors (NP table in_lotus / in_npatlas / log1p_n_org, popularity)
    def _np_prior_sig(r, k):
        keys = r["ordered_official_keys"][:k]
        vals = []
        for ky in keys:
            p = np_prior.get(ky)
            if p is None:
                vals.append(0.0)
            else:
                vals.append(1.0 * (p["in_lotus"] or p["in_npatlas"]) + 0.25 * np.log1p(p["n_organisms"]))
        return z(vals)

    def _pop_prior_sig(r, k):
        keys = r["ordered_official_keys"][:k]
        return z([pop_prior.get(ky, 0.0) for ky in keys])

    standalone_signals["np_prior_top25_wlog1.0_KEEP1"] = _eval_signal_fn(
        _np_prior_sig, scope_top25=True, keep1=True, gate_dmax=0.80, w_log=1.0
    )
    standalone_signals["pop_prior_top25_wlog1.0_KEEP1"] = _eval_signal_fn(
        _pop_prior_sig, scope_top25=True, keep1=True, gate_dmax=0.80, w_log=1.0
    )

    # Multi-signal combinations: 12 neural + DreamsFP D2 + x1full (+ others)
    def _combo_sig(r, k, mode: str = "12+d2+x1"):
        mid = r["mid"]
        k25 = min(25, k)
        # D2 & x1full exist for all rows and all k
        d2 = get_extra_sig(mid, "dreamsfp_d2", k)
        x1 = get_extra_sig(mid, "scorer_x1full", k)
        v2 = get_extra_sig(mid, "scorer_v2", k)
        s2m_c = z(0.5 * get_extra_sig(mid, "spec2mol_fp", k) + 0.5 * get_extra_sig(mid, "spec2mol_ct", k))
        f0 = get_extra_sig(mid, "fpnet_fold0", k)
        np_p = _np_prior_sig(r, k)

        if k == k25 and mid in tail_res["mapping"]:
            uid = tail_res["mapping"][mid]
            sig12 = v162_sig[uid]
            sig13_v163 = v163_sig[uid]
        else:
            sig12 = None
            sig13_v163 = None

        if mode == "12_only":
            return sig12
        if mode == "12+d2_v163":
            return sig13_v163
        if mode == "12+d2+x1":
            if sig12 is None:
                return z(0.60 * d2 + 0.40 * x1)
            return z(0.65 * sig12 + 0.15 * d2 + 0.20 * x1)
        if mode == "12+d2+x1+s2m+f0":
            if sig12 is None:
                return z(0.45 * d2 + 0.30 * x1 + 0.15 * s2m_c + 0.10 * f0)
            return z(0.55 * sig12 + 0.15 * d2 + 0.15 * x1 + 0.08 * s2m_c + 0.07 * f0)
        if mode == "12+d2+x1+np":
            if sig12 is None:
                return z(0.55 * d2 + 0.35 * x1 + 0.10 * np_p)
            return z(0.60 * sig12 + 0.15 * d2 + 0.18 * x1 + 0.07 * np_p)
        if mode == "12+d2+np":
            if sig12 is None:
                return z(0.80 * d2 + 0.20 * np_p)
            return z(0.75 * sig12 + 0.15 * d2 + 0.10 * np_p)
        if mode == "d2+x1_only":
            return z(0.60 * d2 + 0.40 * x1)
        if mode == "d2+s2m+f0_disjoint":
            return z(0.55 * d2 + 0.25 * s2m_c + 0.20 * f0)
        if mode == "12+d2+s2m+f0_no_x1":
            if sig12 is None:
                return z(0.55 * d2 + 0.25 * s2m_c + 0.20 * f0)
            return z(0.62 * sig12 + 0.18 * d2 + 0.10 * s2m_c + 0.10 * f0)
        raise ValueError(mode)

    combos = {}
    # Test KEEP1=True vs KEEP1=False across key w_log and gating regimes
    combo_configs = [
        ("12+d2_v163_KEEP1_wlog2.22", "12+d2_v163", True, 0.80, 1.0 / 0.45, None, False),
        ("12+d2_v163_R1FREE_wlog2.22", "12+d2_v163", False, 0.80, 1.0 / 0.45, None, False),
        ("12+d2_v163_R1FREE_wlog1.00", "12+d2_v163", False, 0.80, 1.00, None, False),
        ("12+d2_v163_R1FREE_wlog0.50", "12+d2_v163", False, 0.80, 0.50, None, False),
        ("12+d2_v163_R1FREE_pure_wlog0.00", "12+d2_v163", False, 0.80, 0.0, None, False),
        ("12+d2+x1_KEEP1_wlog2.00", "12+d2+x1", True, 0.80, 2.00, None, False),
        ("12+d2+x1_KEEP1_wlog1.50", "12+d2+x1", True, 0.80, 1.50, None, False),
        ("12+d2+x1_R1FREE_wlog2.00", "12+d2+x1", False, 0.80, 2.00, None, False),
        ("12+d2+x1_R1FREE_wlog1.50", "12+d2+x1", False, 0.80, 1.50, None, False),
        ("12+d2+x1_R1FREE_wlog1.00", "12+d2+x1", False, 0.80, 1.00, None, False),
        ("12+d2+x1_R1FREE_wlog0.50", "12+d2+x1", False, 0.80, 0.50, None, False),
        ("12+d2+x1_R1FREE_pure_wlog0.00", "12+d2+x1", False, 0.80, 0.0, None, False),
        ("12+d2+x1_R1GATED_sf_margin0.5_wlog1.5", "12+d2+x1", False, 0.80, 1.50, 0.5, True),
        ("12+d2+x1_R1GATED_any_margin0.5_wlog1.5", "12+d2+x1", False, 0.80, 1.50, 0.5, False),
        ("12+d2+x1+s2m+f0_KEEP1_wlog1.50", "12+d2+x1+s2m+f0", True, 0.80, 1.50, None, False),
        ("12+d2+x1+s2m+f0_R1FREE_wlog1.50", "12+d2+x1+s2m+f0", False, 0.80, 1.50, None, False),
        ("12+d2+x1+s2m+f0_R1FREE_wlog1.00", "12+d2+x1+s2m+f0", False, 0.80, 1.00, None, False),
        ("12+d2+x1+np_KEEP1_wlog1.50", "12+d2+x1+np", True, 0.80, 1.50, None, False),
        ("12+d2+x1+np_R1FREE_wlog1.50", "12+d2+x1+np", False, 0.80, 1.50, None, False),
        ("12+d2+s2m+f0_no_x1_KEEP1_wlog1.50", "12+d2+s2m+f0_no_x1", True, 0.80, 1.50, None, False),
        ("12+d2+s2m+f0_no_x1_R1FREE_wlog1.50", "12+d2+s2m+f0_no_x1", False, 0.80, 1.50, None, False),
        ("12+d2+np_KEEP1_wlog2.00", "12+d2+np", True, 0.80, 2.00, None, False),
        ("12+d2+np_R1FREE_wlog2.00", "12+d2+np", False, 0.80, 2.00, None, False),
    ]
    for label, mode, k1, gd, wl, marg, sf_only in combo_configs:
        combos[label] = _eval_signal_fn(
            lambda r, k, md=mode: _combo_sig(r, k, md),
            scope_top25=True, keep1=k1, gate_dmax=gd, w_log=wl, r1_margin=marg, same_formula_r1_only=sf_only,
        )

    # Also test full-pool rescue using 12+d2+x1 (or d2+x1) for candidates at rank > 25!
    # Specifically: keep top-25 ordering from 12+d2+x1_KEEP1, OR allow rank >25 candidates with high score to enter top-25!
    fullpool_gt25_test = {}
    for label, w_log_fp, k1_fp in [("d2+x1_fullpool_R1FREE_wlog1.0", 1.0, False),
                                    ("d2+x1_fullpool_KEEP1_wlog1.0", 1.0, True),
                                    ("d2+x1_fullpool_R1FREE_wlog0.0", 0.0, False)]:
        fullpool_gt25_test[label] = _eval_signal_fn(
            lambda r, k: _combo_sig(r, k, "d2+x1_only"),
            scope_top25=False, keep1=k1_fp, gate_dmax=0.80, w_log=w_log_fp,
        )

    # Also test multi-channel unanimous Rank-1 swap WITH our extra channels (e.g. 12-model + D2 + x1full)!
    # Check what happens when we replace/augment the 4-e160 unanimous challenger rule on d_max < 0.825 with:
    # (a) ALL 12 models + D2 agree c > rank1 (or >=K of 13 channels agree + z-margin > tau)
    # (b) 12 models + D2 + x1full (>=K of 14 agree)
    consensus_r1_tests = {}
    for k_req, use_x1, sf_only, cap, dmax_lim in [
        (10, False, True, 999, 0.825),
        (11, False, True, 999, 0.825),
        (12, False, True, 999, 0.825),
        (13, False, True, 999, 0.825),
        (11, False, False, 999, 0.825),
        (12, False, False, 999, 0.825),
        (13, False, False, 999, 0.825),
        (12, True, True, 999, 0.825),
        (13, True, True, 999, 0.825),
        (14, True, True, 999, 0.825),
        (12, True, False, 999, 0.825),
        (13, True, False, 999, 0.825),
        (14, True, False, 999, 0.825),
        (12, True, False, 999, 0.60),
        (11, False, False, 999, 0.60),
    ]:
        tag = f"consensus_k{k_req}_x1{int(use_x1)}_sf{int(sf_only)}_d{dmax_lim}"
        consensus_r1_tests[tag] = {}
        for tier in TIERS:
            cohorts = get_cohorts(tier)
            # Pick contenders across full tier cohort first (no leakage)
            contenders = []
            for r in cohorts["all"]:
                mid = r["mid"]
                if r["d_max"] >= dmax_lim or mid not in tail_res["mapping"]:
                    continue
                uid = tail_res["mapping"][mid]
                ch = tail_res["recorded"][uid]["channels"]
                cols = [z(ch[m]) for m in EIGHT]
                src = four_orig if mid in four_orig["mapping"] else four_ext
                raw4 = np.asarray(src["scores"][src["mapping"][mid]], float)
                for col in raw4.T:
                    fin = np.isfinite(col)
                    if fin.sum() >= 2 and col[fin].std() >= 1e-9:
                        cols.append(z(col))
                cols.append(get_extra_sig(mid, "dreamsfp_d2", 25))
                if use_x1:
                    cols.append(get_extra_sig(mid, "scorer_x1full", 25))
                mat = np.asarray(cols, dtype=float)
                top = r["ordered_smiles"][:25]
                keys25 = r["ordered_official_keys"][:25]
                best = None
                for i in range(1, len(top)):
                    if keys25[i] == keys25[0]:
                        continue
                    if sf_only and formula(top[i]) != formula(top[0]):
                        continue
                    diffs = mat[:, i] - mat[:, 0]
                    n_agree = int((diffs > 0).sum())
                    if n_agree >= k_req:
                        cand = (n_agree, float(diffs.mean()), -i, i)
                        if best is None or cand > best:
                            best = cand
                if best is not None:
                    contenders.append((best[0], best[1], mid, best[3]))
            contenders.sort(key=lambda x: (-x[0], -x[1], x[2]))
            chosen = {mid: ci for _, _, mid, ci in contenders[:cap]}

            consensus_r1_tests[tag][tier] = {}
            for cname, sub in cohorts.items():
                brs, nrs = [], []
                for r in sub:
                    mid = r["mid"]
                    brs.append(r["baseline_rank"])
                    keys = list(r["ordered_official_keys"])
                    if mid in chosen:
                        keys[:25] = swap(keys[:25], chosen[mid])
                    truth = r["truth_official_key14"]
                    nrs.append(keys.index(truth) + 1 if truth in keys else -1)
                consensus_r1_tests[tag][tier][cname] = eval_pair_summary(brs, nrs)

    return {
        "decomposition": decomposition,
        "keep1_audit": keep1_audit,
        "oracles": oracles,
        "splits": splits,
        "standalone_signals": standalone_signals,
        "multi_signal_combos": combos,
        "fullpool_gt25_tests": fullpool_gt25_test,
        "consensus_r1_tests": consensus_r1_tests,
    }


def run_timstof_audit() -> dict:
    holdout_dir = ROOT / "artifacts" / "timstoof_holdout"
    with (holdout_dir / "cand_top50_cache.pkl").open("rb") as f:
        rows = pickle.load(f)
    recs = [json.loads(l) for l in (holdout_dir / "records.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    import pandas as pd
    q_df = pd.read_parquet(holdout_dir / "queries.parquet")

    pol_by_mid = {}
    ad_by_mid = {}
    for mid, grp in q_df.groupby("molecule_id"):
        pols = {str(p).lower() for p in grp["ionization_mode"]}
        ads = [str(a) for a in grp["adduct"]]
        has_pos = any("pos" in p for p in pols)
        has_neg = any("neg" in p for p in pols)
        pol_by_mid[str(mid)] = "pos_only" if (has_pos and not has_neg) else ("neg_only" if (has_neg and not has_pos) else "dual_pos_neg")
        ad_by_mid[str(mid)] = max(set(ads), key=ads.count)

    rec_by_key = {r["key14"]: r for r in recs}

    brs = []
    metas = []
    for r in rows:
        keys = r["keys"]
        tk = r["tk"]
        br = keys.index(tk) + 1 if tk in keys else -1
        brs.append(br)
        mid = r["mid"]
        rec = rec_by_key.get(tk, {})
        metas.append({
            "mid": mid,
            "tk": tk,
            "d_max": float(r["d_max"]),
            "d_bin": dmax_bin(float(r["d_max"])),
            "pol": pol_by_mid.get(mid, "unknown"),
            "prim_adduct": ad_by_mid.get(mid, "unknown"),
            "is_dual": bool(r.get("is_dual", False)),
            "n_cands_pool": int(rec.get("n_cands", -1)),
            "br": br,
            "r": r,
        })

    base_sum = summarize_ranks(brs)
    # Note: cand_top50_cache only holds top 50, so br == -1 means rank > 50 (truth_in_pool is True for all 400 in records.jsonl!)
    oracles = {
        "top25_R1_unlocked": eval_pair_summary(brs, [1 if 1 <= b <= 25 else b for b in brs]),
        "top25_R1_locked": eval_pair_summary(brs, [2 if 2 <= b <= 25 else b for b in brs]),
        "top50_R1_unlocked": eval_pair_summary(brs, [1 if 1 <= b <= 50 else b for b in brs]),
        "rescue_26_50_only_to_R1": eval_pair_summary(brs, [1 if 26 <= b <= 50 else b for b in brs]),
        "rescue_gt50_only_to_R1": eval_pair_summary(brs, [1 if b <= 0 else b for b in brs]),
        "full_pool_perfect_1.0": eval_pair_summary(brs, [1] * len(brs)),
    }

    splits = {"by_dmax": {}, "by_polarity": {}, "by_is_dual": {}}
    for b in ("<0.30", "0.30-0.60", "0.60-0.80", ">=0.80"):
        grp = [m["br"] for m in metas if m["d_bin"] == b]
        splits["by_dmax"][b] = summarize_ranks(grp)
    for p in ("pos_only", "neg_only", "dual_pos_neg"):
        grp = [m["br"] for m in metas if m["pol"] == p]
        splits["by_polarity"][p] = summarize_ranks(grp)
    for dv in (False, True):
        grp = [m["br"] for m in metas if m["is_dual"] is dv]
        splits["by_is_dual"][str(dv)] = summarize_ranks(grp)

    # Cached signal combinations on timstoof_holdout (top25 & top50, R1 locked vs unlocked)
    cached_signals = {}
    for sig_name in ("fpnet", "lv", "ap", "frag25", "mass_ch"):
        for r1_free in (False, True):
            for topk in (25, 50):
                if sig_name == "frag25" and topk == 50:
                    continue
                nrs = []
                for m in metas:
                    r = m["r"]
                    keys = r["keys"]
                    k_lim = min(topk, len(keys))
                    if k_lim <= 1 or r["d_max"] >= 0.80:
                        nrs.append(m["br"])
                        continue
                    raw = np.asarray(r[sig_name][:k_lim], dtype=float)
                    if not np.isfinite(raw).any():
                        nrs.append(m["br"])
                        continue
                    zs = z(np.nan_to_num(raw, nan=np.nanmean(raw)))
                    sc = zs - 0.5 * np.log(np.arange(1, k_lim + 1))
                    ord_idx = sorted(range(k_lim), key=lambda i: -sc[i]) if r1_free else ([0] + sorted(range(1, k_lim), key=lambda i: -sc[i]))
                    nrs.append(compute_rank_from_perm(keys, ord_idx, m["tk"]))
                cached_signals[f"{sig_name}_top{topk}_{'R1free' if r1_free else 'KEEP1'}_wlog0.5"] = eval_pair_summary(brs, nrs)

    return {
        "provenance_warning": (
            "All 400 records in artifacts/timstoof_holdout are measured spectra of manufactured drug-like "
            "compounds from Enveda-180 (not unseen natural products), with truth_in_pool=1.0 by construction "
            "and 33-35 overlapping legacy FT training."
        ),
        "n": len(rows),
        "truth_in_pool_count": sum(1 for r in recs if r["truth_in_pool"]),
        "baseline_top50_cache": base_sum,
        "oracles": oracles,
        "splits": splits,
        "cached_signals": cached_signals,
    }


def main():
    print("Running frozen NP gate audit...", flush=True)
    np_res = run_np_audit()
    print("Running timstoof_holdout audit...", flush=True)
    tt_res = run_timstof_audit()

    out = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "rdkit_version": rdBase.rdkitVersion,
        "provenance_notes": {
            "np_gate": "612 official tautomer-canonical identities per tier (DC/D1/D2), 580 identity_stable, 212 canopus_absent_212, 199 canopus_absent_stable_199.",
            "training_overlap_warnings": {
                "12_published_neural": "Training manifests of 8 cosmorin + 4 jnliang checkpoints are unknown; cannot certify NP disjointness.",
                "dreamsfp_d2": "SSL on GeMS spectra (neg mode unseen).",
                "scorer_x1full_and_scorer_v2": "Trained on full train.parquet (includes masaryk and enveda-np-examples)! Treat x1full/v2 NP-gate numbers as upper-bound / potentially leaked diagnostics, NOT leak-free proof.",
                "spec2mol_np": "Explicitly excludes all enveda-np-examples and fold_scaffold==0 (check masaryk separately).",
                "timstoof_holdout": "400/400 Enveda-180 drug-like compounds, 33-35 overlap legacy FT.",
            },
        },
        "np_gate": np_res,
        "timstoof_holdout": tt_res,
    }
    out_p = ROOT / "artifacts/validation/swarm_gap_audit_20261214.json"
    out_p.write_text(json.dumps(out, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Wrote {out_p}", flush=True)


if __name__ == "__main__":
    main()
