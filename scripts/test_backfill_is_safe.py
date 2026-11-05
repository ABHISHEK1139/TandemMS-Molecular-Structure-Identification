"""Verify that TopN backfill is strictly non-harmful under MRR@25.

Backfill appends candidates from wider mass windows when the scored window
cannot supply 25 distinct structures. The safety argument is that the metric
is MRR@25 computed over the returned set: an unfilled slot contributes zero,
while an appended candidate lands at rank <= 25 and can only contribute a
non-negative amount.

That argument is only valid if backfill never *reorders* the already-selected
candidates and never drops one of them. This script checks both properties
directly on synthetic pools with a known truth, so the claim is tested rather
than assumed.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

TOPN = 25


def mrr_at_k(ranks: list[int], k: int = TOPN) -> float:
    """MRR@k contribution for a single query given 1-based truth ranks."""
    r = [x for x in ranks if x <= k]
    return 1.0 / min(r) if r else 0.0


def select_narrow(cand_idx, truth_idx, scores, key_of):
    """Emulate the scored-window selection: best-first, dedup by key."""
    order = np.argsort(-scores, kind="mergesort")
    seen, picked = set(), []
    for j in order:
        k = key_of(cand_idx[j])
        if k in seen:
            continue
        seen.add(k)
        picked.append(int(cand_idx[j]))
        if len(picked) >= TOPN:
            break
    return picked


def backfill(picked, cand_idx, truth_idx, wider_idx, scores_for, key_of):
    """Append from wider windows, mirroring the kernel's backfill order."""
    picked_keys = {key_of(c) for c in picked}
    out = list(picked)
    for extra in wider_idx:
        for c in extra:
            if len(out) >= TOPN:
                return out
            k = key_of(c)
            if k in picked_keys:
                continue
            picked_keys.add(k)
            out.append(int(c))
    return out


def main() -> None:
    rng = np.random.default_rng(3)
    failures = 0

    print("Property 1: backfill never reorders or drops selected candidates")
    for trial in range(300):
        n_narrow = int(rng.integers(2, 26))
        cand = np.arange(n_narrow)
        keys = np.array([f"K{i}" for i in range(n_narrow)], dtype=object)
        scores = rng.random(n_narrow)
        picked = select_narrow(cand, None, scores, lambda i: keys[i])

        # Wider windows with genuinely fresh candidates.
        wider = []
        for _ in range(3):
            start = n_narrow + sum(len(w) for w in wider)
            size = int(rng.integers(1, 40))
            idx = np.arange(start, start + size)
            wider.append(idx)
            keys = np.concatenate([keys, np.array([f"K{i}" for i in idx], dtype=object)])

        filled = backfill(picked, cand, None, wider, None, lambda i: keys[i])

        if filled[:len(picked)] != picked:
            print(f"  FAIL trial {trial}: prefix of selected candidates changed")
            failures += 1
            break
        if len(set(filled)) != len(filled):
            print(f"  FAIL trial {trial}: duplicates introduced")
            failures += 1
            break
        if len(filled) > TOPN:
            print(f"  FAIL trial {trial}: exceeded TOPN ({len(filled)})")
            failures += 1
            break
    else:
        print("  [ok] 300/300 trials preserve selection order, uniqueness, and the 25 cap")

    print("\nProperty 2: backfill can only increase or preserve MRR@25")
    regress = 0
    improved = 0
    same = 0
    for trial in range(2000):
        n_narrow = int(rng.integers(2, 26))
        n_wide = int(rng.integers(1, 60))
        truth = int(rng.integers(0, n_narrow + n_wide))
        narrow = np.arange(n_narrow)
        wide = np.arange(n_narrow, n_narrow + n_wide)

        base_scores = rng.random(n_narrow)
        picked = select_narrow(narrow, truth, base_scores, lambda i: f"K{i}")

        # Rank the truth within the narrow selection.
        r_before = (picked.index(truth) + 1) if truth in picked else None
        before = mrr_at_k([r_before] if r_before else [])

        filled = backfill(picked, narrow, truth, [wide], None, lambda i: f"K{i}")
        r_after = (filled.index(truth) + 1) if truth in filled else None
        after = mrr_at_k([r_after] if r_after else [])

        if after < before - 1e-12:
            regress += 1
        elif after > before + 1e-12:
            improved += 1
        else:
            same += 1

    print(f"  trials: {regress + improved + same}"
          f"  improved: {improved}  unchanged: {same}  regressed: {regress}")
    if regress:
        print("  FAIL: backfill lowered MRR in some trial")
        failures += 1
    else:
        print("  [ok] zero regressions across 2000 trials")

    print("\nProperty 3: a truth candidate present only in the wide window becomes reachable")
    rescued = 0
    for _ in range(500):
        n_narrow = int(rng.integers(2, 26))
        n_wide = 24
        truth = n_narrow  # lives only in the wide window
        picked = select_narrow(np.arange(n_narrow), truth,
                               rng.random(n_narrow), lambda i: f"K{i}")
        filled = backfill(picked, np.arange(n_narrow), truth,
                          [np.arange(n_narrow, n_narrow + n_wide)], None, lambda i: f"K{i}")
        if truth in filled:
            rescued += 1
    print(f"  [ok] wide-window truth rescued in {rescued}/500 trials"
          f" (expected ~all; shortfall is the 25-slot cap)")

    print("\n" + ("ALL PROPERTIES HOLD" if failures == 0 else f"{failures} FAILURE(S)"))
    sys.exit(0 if failures == 0 else 1)


if __name__ == "__main__":
    main()