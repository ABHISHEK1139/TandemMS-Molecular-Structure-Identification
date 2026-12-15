"""Price the v165 + strict external-rescue combination on frozen OOF rows.

The OOF file contains the independently scored v165/v166/v167 slates and the
three rescue-channel values for every external candidate.  This report does
not fit a model or use truth values to choose candidates: truth is used only
after the deterministic policy has produced its order, for metric accounting.
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.evaluate_mist_np_pair import metrics
from scripts.score_iter17_np import checked
from src.inference.kaggle_mm_helpers import _insert_candidates

OOF = ROOT / "artifacts/scratch/v165_v167_oof_20261214T165111Z.json"
OOF_SHA = "cfb2db21aca28606d8452989fc9a7364f0b31bde4bd348984883a91fb89c769b"
HELPER = ROOT / "src/inference/kaggle_mm_helpers.py"
BUILDER = ROOT / "scripts/build_v165_strict_rescue_kernel.py"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def credit(rank: np.ndarray) -> np.ndarray:
    rank = np.asarray(rank, dtype=float)
    return np.where((rank > 0) & (rank <= 25), 1.0 / rank, 0.0)


def paired(before: list[int], after: list[int], changed: list[bool]) -> dict:
    b, a = np.asarray(before, dtype=int), np.asarray(after, dtype=int)
    delta = credit(a) - credit(b)
    rng = np.random.default_rng(20261215)
    boot = rng.choice(delta, size=(4000, len(delta))).mean(axis=1)
    rank1 = b == 1
    return dict(
        n=len(b),
        baseline=metrics(b),
        result=metrics(a),
        delta=float(delta.mean()),
        paired_95pct=np.quantile(boot, [0.025, 0.975]).tolist(),
        rescues={str(i): int(((b == i) & (a == 1)).sum()) for i in (2, 3, 4, 5)},
        rescues_6_25=int(((b > 5) & (b <= 25) & (a == 1)).sum()),
        rank1_rescues=int(((a == 1) & ~rank1).sum()),
        rank1_damage=int((rank1 & (a != 1)).sum()),
        rank1_damage_to_2_5=int((rank1 & (a >= 2) & (a <= 5)).sum()),
        rank1_damage_to_6_25=int((rank1 & (a > 5) & (a <= 25)).sum()),
        rank1_damage_to_absent=int((rank1 & ((a <= 0) | (a > 25))).sum()),
        changed=int((a != b).sum()),
        policy_changed=int(sum(changed)),
        improved=int((delta > 0).sum()),
        worsened=int((delta < 0).sum()),
        gained_top25=int(((credit(a) > 0) & (credit(b) == 0)).sum()),
        lost_top25=int(((credit(a) == 0) & (credit(b) > 0)).sum()),
    )


def strict_order(row: dict, label: str) -> tuple[list[str], int, bool]:
    """Apply the frozen strict policy to one row without using its truth."""
    predictions = row["predictions"]
    base = list(predictions.get(label, row["original"][:25]))
    external = list(row.get("external") or [])
    if not external:
        return base, 0, False
    v167 = list(predictions["v167"])
    if set(base) != set(v167) or len(base) != len(v167):
        raise AssertionError(f"candidate-set mismatch at {row['mid']}")
    position = {key: i for i, key in enumerate(v167)}
    base_idx = [position[key] for key in base]
    signals = np.asarray(row["signals"], dtype=float)
    if signals.shape != (3, len(v167) + len(external)):
        raise AssertionError(f"signal shape mismatch at {row['mid']}: {signals.shape}")
    aligned = np.concatenate((signals[:, base_idx], signals[:, len(v167):]), axis=1)
    result, count, moved = _insert_candidates(
        base,
        external,
        aligned,
        unlock=True,
        locked=bool(row["locked"]),
        strict_only=True,
    )
    return result, int(count), bool(moved)


def evaluate(rows: list[dict], label: str, predicate=lambda row: True) -> dict:
    before, after, changes = [], [], []
    inserted = promoted = 0
    for row in rows:
        if not predicate(row):
            continue
        base = list(row["predictions"].get(label, row["original"][:25]))
        result, count, moved = strict_order(row, label)
        truth = row["truth"]
        br = base.index(truth) + 1 if truth in base else -1
        ar = result.index(truth) + 1 if truth in result else -1
        before.append(br)
        after.append(ar)
        changes.append(result != base)
        inserted += count
        promoted += int(moved)
    result = paired(before, after, changes)
    result.update(external_insertions=inserted, external_promotions=promoted)
    return result


def run() -> Path:
    data = checked(OOF, OOF_SHA)
    rows = data["rows"]
    assert len(rows) == 1836
    labels = ("v165", "v166", "v167")
    cohorts = {
        "all": lambda r: True,
        "stable": lambda r: bool(r["stable"]),
        "spec2mol_unexposed": lambda r: not bool(r["exposed"]),
        "stable_spec2mol_unexposed": lambda r: bool(r["stable"]) and not bool(r["exposed"]),
    }
    comparisons = {}
    for label in labels:
        comparisons[label] = {
            cohort: {
                tier: evaluate([r for r in rows if r["tier"] == tier], label, pred)
                for tier in ("DC", "D1", "D2")
            }
            for cohort, pred in cohorts.items()
        }

    # The deployed artifact is v165 + strict rescue.  Confirm the policy's
    # key safety properties independently of the aggregate metrics.
    all_rows = [r for r in rows if r["external"]]
    total_inserted = sum(strict_order(r, "v165")[1] for r in all_rows)
    total_promoted = sum(strict_order(r, "v165")[2] for r in all_rows)
    assert total_inserted == 42
    # One promotion is not the truth; promotion count is a mechanism count,
    # whereas rank-1 rescue count is computed against the held-out answer.
    assert total_promoted == total_inserted
    assert all(strict_order(r, "v165")[1] <= 1 for r in all_rows)

    now = datetime.now(timezone.utc)
    payload = dict(
        utc=now.isoformat(),
        benchmark="Frozen v165/v166/v167 identity-held-out OOF; strict external rescue",
        change="v165 SetT79/D2-E1 ordering plus one unanimous external candidate with a 0.30 margin",
        oof=str(OOF.relative_to(ROOT)),
        oof_sha256=sha(OOF),
        helper_sha256=sha(HELPER),
        builder_sha256=sha(BUILDER),
        rows=len(rows),
        tiers={tier: sum(r["tier"] == tier for r in rows) for tier in ("DC", "D1", "D2")},
        policy=dict(
            strict_only=True,
            protect_k=1,
            max_add=1,
            margin_thr=0.30,
            unlock=True,
            locked_leaders_preserved=True,
            external_rows=len(all_rows),
            external_insertions=total_inserted,
            external_promotions=total_promoted,
        ),
        controls=[
            "No fitting, threshold search or candidate selection uses truth labels.",
            "The v165/v166/v167 slates and rescue signals are frozen before this report.",
            "Signals are reindexed from the v167 base order to each parent order before insertion.",
            "The strict policy admits at most one external candidate and protects C2a leaders.",
            "DC truth deletion is synthetic; D1/D2 are local mechanism checks, not Kaggle scores.",
        ],
        comparisons=comparisons,
        decision="KEEP v165 + strict rescue for deployment evaluation; no official score inferred",
    )
    out = ROOT / "artifacts/validation" / f"v168_strict_rescue_{now:%Y%m%dT%H%M%SZ}.json"
    with out.open("x", encoding="utf8") as fp:
        json.dump(payload, fp, indent=2, allow_nan=False)
    print(out, sha(out))
    for tier in ("DC", "D1", "D2"):
        r = comparisons["v165"]["all"][tier]
        print(tier, r["baseline"]["MRR@25"], r["result"]["MRR@25"], r["delta"],
              r["rank1_rescues"], r["rank1_damage"], r["external_insertions"])
    return out


if __name__ == "__main__":
    run()
