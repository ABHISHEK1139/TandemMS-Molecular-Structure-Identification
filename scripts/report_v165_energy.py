"""Create an immutable metric receipt for the measured-energy v165 replay."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.evaluate_mist_np_pair import metrics
from scripts.score_iter17_np import inputs

REPLAY_SHA = "8188fd2fb445489f7757d542e1055dc5f11a4af382eab7dbcce9861aed8f4dab"
FEATURE_SHA = "5ff332f0dc80a8d6b43be414efa757fcf30336b701d8132581782563922d4b30"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def credit(rank: np.ndarray) -> np.ndarray:
    rank = np.asarray(rank, dtype=float)
    return np.where((rank > 0) & (rank <= 25), 1.0 / np.maximum(rank, 1.0), 0.0)


def paired(before: list[int], after: list[int], changed: list[bool]) -> dict:
    b, a = np.asarray(before, dtype=int), np.asarray(after, dtype=int)
    delta = credit(a) - credit(b)
    rng = np.random.default_rng(20261214)
    boot = rng.choice(delta, size=(2000, len(delta))).mean(axis=1)
    return dict(
        baseline=metrics(b), result=metrics(a), delta=float(delta.mean()),
        paired_95pct=np.quantile(boot, [0.025, 0.975]).tolist(),
        rescues={f"{i}->1": int(((a == 1) & (b == i)).sum()) for i in (2, 3, 4, 5)},
        rank6_25_to_1=int(((a == 1) & (b > 5) & (b <= 25)).sum()),
        rank1_rescues=int(((a == 1) & (b != 1)).sum()),
        rank1_damage=int(((a != 1) & (b == 1)).sum()),
        gained_top25=int(((credit(a) > 0) & (credit(b) == 0)).sum()),
        lost_top25=int(((credit(a) == 0) & (credit(b) > 0)).sum()),
        improved=int((delta > 0).sum()), worsened=int((delta < 0).sum()),
        gain=float(delta[delta > 0].sum() / len(delta)),
        loss=float(-delta[delta < 0].sum() / len(delta)),
        changed_lists=int(sum(changed)),
    )


def run(path: Path) -> Path:
    path = path.resolve()
    if sha(path) != REPLAY_SHA:
        raise ValueError("unexpected replay manifest hash")
    data = json.loads(path.read_bytes())
    feature_path = path.parent / data["features"]
    if sha(feature_path) != FEATURE_SHA:
        raise ValueError("unexpected replay feature hash")
    with np.load(feature_path, allow_pickle=False) as archive:
        assert len(archive.files) == 1380
    rows, _ = inputs()
    assert len(rows) == len(data["orders"]) == 1836
    assert len(data["audits"]) == 3
    for tier, audit in data["audits"].items():
        assert audit["status"] == "written" and audit["all_eight_self_ok"]
        assert audit["d2_ok"] and audit["meta_ranker_ok"]

    outcomes = {}
    for raw in rows:
        mid = raw["mid"]
        rec = data["orders"][mid]
        keys = raw["ordered_official_keys"][:25]
        truth_i = keys.index(raw["truth_official_key14"]) if raw["truth_official_key14"] in keys else -1
        def rank(order):
            return order.index(truth_i) + 1 if truth_i >= 0 else raw["baseline_rank"]
        outcomes[mid] = dict(
            tier=raw["tier"], baseline=rank(rec["base"]), v165=rank(rec["v165"]),
            changed=rec["base"] != rec["v165"],
            truth=raw["truth_official_key14"], fold=rec.get("fold"),
        )

    comparisons = {}
    for tier in ("DC", "D1", "D2"):
        group = [r for r in outcomes.values() if r["tier"] == tier]
        comparisons[tier] = paired(
            [r["baseline"] for r in group], [r["v165"] for r in group],
            [r["changed"] for r in group],
        )
        print(tier, comparisons[tier]["baseline"]["MRR@25"], "->",
              comparisons[tier]["result"]["MRR@25"],
              f"{comparisons[tier]['delta']:+.6f}",
              "rescues", comparisons[tier]["rank1_rescues"],
              "damage", comparisons[tier]["rank1_damage"])

    now = datetime.now(timezone.utc)
    out = ROOT / "artifacts/validation" / f"v165_energy_replay_{now:%Y%m%dT%H%M%SZ}.json"
    payload = dict(
        utc=now.isoformat(), replay=str(path.relative_to(ROOT)), replay_sha256=sha(path),
        features=str(feature_path.relative_to(ROOT)), features_sha256=sha(feature_path),
        inputs=data["inputs"], spectra=data["spectra"], energy=data["energy"],
        notebook=data["notebook"], runtime=data["runtime"], device=data["device"],
        audits=data["audits"], comparisons=comparisons,
        controls=[
            "Measured collision energy is used only in the frozen e160/D2-E1 replay.",
            "One identity-held-out fold is used by the packaged v165 ranker.",
            "The v162 control and v165 orders operate on identical frozen top-25 candidate sets.",
            "This is a local NP gate replay and is not an official Kaggle score prediction.",
        ],
        script_sha256=sha(Path(__file__)),
    )
    out.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    print(out, sha(out))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("replay", type=Path)
    run(parser.parse_args().replay)
