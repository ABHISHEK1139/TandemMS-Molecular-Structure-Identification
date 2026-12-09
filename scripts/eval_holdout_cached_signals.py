"""Instant (<5s) evaluation of orthogonal Class-2 signals on `cand_top50_cache.pkl`.

Evaluates with exact rescue/damage accounting (`2->1`, `3->1`, `R1_damaged`):
1. Oracle coverage ceiling: Recall@1, Recall@5, Recall@25, Recall@50
2. LOTUS Natural Product Prior augmentation on `COCONUT/TRAIN/BIO`
3. Dual-Mode Neutral Mass Synchronization (MOHIT rule + mass consistency)
4. MetFrag-lite (`frag25`) soft fusion & Rank 2-25 / gated Rank-1 re-ranking
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def eval_orders(rows: list[dict], get_order_fn, label: str) -> dict:
    ranks, base_ranks = [], []
    r1_res, r1_dmg, r2to1, r3to1 = 0, 0, 0, 0
    for r in rows:
        keys = r["keys"]
        tk = r["tk"]
        if not keys:
            ranks.append(-1)
            base_ranks.append(-1)
            continue
        br = keys.index(tk) + 1 if tk in keys else -1
        perm = get_order_fn(r)
        new_keys = [keys[i] for i in perm] + [k for j, k in enumerate(keys) if j not in set(perm)]
        nr = new_keys.index(tk) + 1 if tk in new_keys else -1
        base_ranks.append(br)
        ranks.append(nr)
        if br > 1 and nr == 1:
            r1_res += 1
            if br == 2:
                r2to1 += 1
            elif br == 3:
                r3to1 += 1
        elif br == 1 and nr > 1:
            r1_dmg += 1

    mrr = float(np.mean([1.0 / r if 1 <= r <= 25 else 0.0 for r in ranks]))
    r1 = float(np.mean([1.0 if r == 1 else 0.0 for r in ranks]))
    r5 = float(np.mean([1.0 if 1 <= r <= 5 else 0.0 for r in ranks]))
    r25 = float(np.mean([1.0 if 1 <= r <= 25 else 0.0 for r in ranks]))
    return {
        "label": label,
        "mrr25": round(mrr, 4),
        "r1": round(r1, 4),
        "r5": round(r5, 4),
        "r25": round(r25, 4),
        "rescues_1": r1_res,
        "rescues_2to1": r2to1,
        "rescues_3to1": r3to1,
        "damages_1": r1_dmg,
    }


def main():
    cache_path = ROOT / "artifacts" / "timstoof_holdout" / "cand_top50_cache.pkl"
    with open(cache_path, "rb") as f:
        rows = pickle.load(f)

    # 1. Coverage & baseline stats
    cov25 = np.mean([1.0 if r["tk"] in r["keys"][:25] else 0.0 for r in rows])
    cov50 = np.mean([1.0 if r["tk"] in r["keys"][:50] else 0.0 for r in rows])
    base = eval_orders(rows, lambda r: list(range(min(25, len(r["keys"])))), "Baseline (top-25)")
    oracle50 = eval_orders(
        rows,
        lambda r: ([r["keys"].index(r["tk"])] + [i for i in range(len(r["keys"])) if i != r["keys"].index(r["tk"])])[:25]
        if r["tk"] in r["keys"]
        else list(range(min(25, len(r["keys"])))),
        "Oracle ceiling (top-50)",
    )
    print(f"Molecules={len(rows)} | Recall@25={cov25:.4f} | Recall@50={cov50:.4f}")
    print("BASE:", base)
    print("ORACLE50:", oracle50)

    results = {"n": len(rows), "recall25": float(cov25), "recall50": float(cov50), "arms": [base]}

    # 2. LOTUS Natural Product Prior on Class-2
    for w_lotus in [0.04, 0.08, 0.12, 0.16, 0.25]:
        def _lotus_fn(r, wl=w_lotus):
            n = min(25, len(r["keys"]))
            if n <= 1:
                return list(range(n))
            # Only non-direct hits; apply LOTUS boost if not already COCONUT
            if r["d_max"] >= 0.825:
                return list(range(n))
            is_new_np = np.array(
                [1.0 if (r["lotus_hit"][i] and r["sources"][i] != "COCONUT") else 0.0 for i in range(n)],
                dtype=np.float32,
            )
            sc = 1.0 / (3.0 + np.arange(n, dtype=np.float32)) + wl * is_new_np
            return list(np.argsort(-sc, kind="mergesort"))

        arm = eval_orders(rows, _lotus_fn, f"LOTUS_newNP_w{w_lotus}")
        arm["delta"] = round(arm["mrr25"] - base["mrr25"], 4)
        print("LOTUS:", arm)
        results["arms"].append(arm)

    # 3. Dual-Mode Mass Filter (MOHIT rule)
    for err_hi, err_lo in [(4.0, 2.0), (5.0, 2.5), (3.0, 1.5)]:
        def _dual_fn(r, ehi=err_hi, elo=err_lo):
            n = min(25, len(r["keys"]))
            if not r.get("dual_target") or n <= 1:
                return list(range(n))
            t_m = r["dual_target"]
            ppms = [abs(float(r["masses"][i]) - t_m) / t_m * 1e6 for i in range(n)]
            if ppms[0] > ehi:
                valid = [i for i in range(1, min(10, n)) if ppms[i] < elo]
                if valid:
                    return [valid[0]] + [i for i in range(n) if i != valid[0]]
            return list(range(n))

        arm = eval_orders(rows, _dual_fn, f"DualMode_hi{err_hi}_lo{err_lo}")
        arm["delta"] = round(arm["mrr25"] - base["mrr25"], 4)
        print("DUAL_MODE:", arm)
        results["arms"].append(arm)

    # 4. MetFrag-lite (frag25) fusion: Ranks 2-25 only vs Unshielded full
    for rank1_free in (False, True):
        for w_f in [0.15, 0.30, 0.50, 0.75, 1.00, 1.50]:
            def _frag_fn(r, wf=w_f, r1=rank1_free):
                n = min(25, len(r["keys"]))
                if n <= 1:
                    return list(range(n))
                f = np.asarray(r["frag25"][:n], dtype=np.float32)
                ok = np.isfinite(f)
                if ok.sum() < 2 or float(np.nanstd(f)) < 1e-6:
                    return list(range(n))
                f_fill = np.where(ok, f, float(np.nanmean(f)))
                z_f = (f_fill - float(np.mean(f_fill))) / max(float(np.std(f_fill)), 1e-6)
                b_s = np.array([1.0 / (3.0 + i) for i in range(n)], dtype=np.float32)
                z_b = (b_s - float(np.mean(b_s))) / max(float(np.std(b_s)), 1e-6)
                fused = z_b + wf * z_f
                if not r1 or r["d_max"] >= 0.825:
                    return [0] + list(1 + np.argsort(-fused[1:], kind="mergesort"))
                return list(np.argsort(-fused, kind="mergesort"))

            arm = eval_orders(rows, _frag_fn, f"Frag25_{'full' if rank1_free else 'r2_25'}_w{w_f}")
            arm["delta"] = round(arm["mrr25"] - base["mrr25"], 4)
            print("FRAG25:", arm)
            results["arms"].append(arm)

    out_json = ROOT / "artifacts" / "validation" / "timstof_cached_signals_eval.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved results to {out_json}")


if __name__ == "__main__":
    main()
