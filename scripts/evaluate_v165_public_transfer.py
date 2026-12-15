"""Apply the frozen v165 ranker to the public NP-panel candidate ordering.

The panel is a public development benchmark, not a hidden-test proxy.  This
script only evaluates molecules whose public candidates can be projected onto
the frozen local top-25 candidate set.  It rebuilds all rank-sensitive v165
features after that projection and uses the identity-held-out fold for each
official structure; no panel rows are fitted or used to tune the model.
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.evaluate_iter17_np import COVERED, challenger, moves  # noqa: E402
from scripts.evaluate_mist_np_pair import metrics  # noqa: E402
from scripts.evaluate_v165_v167 import BUNDLES, folds  # noqa: E402
from scripts.score_iter17_tail import tail_eligible  # noqa: E402
from scripts.score_iter17_np import checked  # noqa: E402
from scripts.replay_v165_energy import ENERGY_SHA, choices, control, inputs_with_energy  # noqa: E402


PANEL = ROOT / "artifacts/external_models/np_panel/main_candidates.parquet"
PANEL_SHA = "63854375ebd0f3242e31e31069363b497f1fd80a2bfcb3222ee69a848e74ae67"
# The exact replay is selected by its immutable JSON manifest below.  Keeping
# this explicit prevents silently mixing a different energy restoration run.
REPLAY = ROOT / "artifacts/scratch/v165_replay_20261214T172451Z.json"
REPLAY_SHA = "8188fd2fb445489f7757d542e1055dc5f11a4af382eab7dbcce9861aed8f4dab"
FEATURES = ROOT / "artifacts/scratch/v165_replay_20261214T172451Z.npz"
FEATURES_SHA = "5ff332f0dc80a8d6b43be414efa757fcf30336b701d8132581782563922d4b30"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def projected_order(local_keys: list[str], public_keys: list[str]) -> list[int]:
    """Project a public order onto local candidates, retaining every local key."""
    pos = {key: i for i, key in enumerate(local_keys)}
    seen: set[int] = set()
    out: list[int] = []
    for key in public_keys:
        i = pos.get(str(key))
        if i is not None and i not in seen:
            seen.add(i)
            out.append(i)
    out.extend(i for i in range(len(local_keys)) if i not in seen)
    if sorted(out) != list(range(len(local_keys))):
        raise AssertionError("projection lost or duplicated a local candidate")
    return out


def public_orders(panel: pd.DataFrame, local_rows: list[dict]) -> dict[str, dict]:
    groups = {
        str(mid): g.sort_values("rank", kind="stable")
        for mid, g in panel.groupby("molecule", observed=True)
    }
    result = {}
    for row in local_rows:
        key = row["truth_official_key14"]
        g = groups.get(key)
        if g is None:
            continue
        local_keys = list(row["ordered_official_keys"][:25])
        pub_keys = g["candidate_key"].astype(str).tolist()
        public_top25 = set(pub_keys[:25])
        local_top25 = set(local_keys)
        perm = projected_order(local_keys, pub_keys)
        truth_rank = next((i + 1 for i, k in enumerate(pub_keys) if k == key), -1)
        lib_values = pd.to_numeric(g["lib_max"], errors="coerce").dropna()
        lib_max = float(lib_values.iloc[0]) if len(lib_values) else float(row["d_max"])
        result[row["mid"]] = dict(
            public_key=key,
            public_rank=truth_rank,
            public_candidates=len(g),
            public_local_overlap=sum(k in set(pub_keys) for k in local_keys),
            public_top25_overlap=len(local_top25 & public_top25),
            exact_top25_candidate_set=local_top25 == public_top25,
            lib_max=lib_max,
            perm=perm,
        )
    return result


def heldout_v165_order(row: dict, perm: list[int], numeric: np.ndarray, bank: np.ndarray,
                       model, fold: int, lib_max: float, margin: float = 0.35,
                       keep1: bool = False) -> list[int]:
    """Rebuild v165 features under a new candidate order and predict one fold.

    ``perm`` is the actual incoming slate. If the earlier C2a pass selected a
    leader, its structure is already at index zero and ``keep1`` locks it.
    """
    top = list(row["ordered_smiles"][:25])
    if len(top) != len(perm) or len(top) < 3 or float(lib_max) >= 0.80:
        return list(perm)

    # Importing by module name is unreliable when the bundle was loaded from a
    # temporary sys.path entry, so use the already-imported module explicitly.
    import meta_ranker_infer_v2 as ranker

    order = np.asarray(perm, dtype=np.int64)
    eight = numeric[:, :8][order]
    tan = numeric[:, 8][order]
    cos = numeric[:, 9][order]
    e1 = numeric[:, 10:15][order]
    jn4 = np.asarray(bank, dtype=np.float64)[order]
    smis = [top[i] for i in perm]
    X, X79, edge = ranker.build_features_v2(
        smis, eight, jn4, tan, cos, d2_e1=e1,
    )
    scores = model.predict_fold(X[:, :model.n_feat], X79, edge, fold)
    scores = np.asarray(scores, dtype=np.float64)
    ranked = np.argsort(-scores, kind="stable").tolist()
    if keep1:
        ranked = [0] + [i for i in ranked if i != 0]
    else:
        scores[0] += float(margin)
        ranked = np.argsort(-scores, kind="stable").tolist()
    return [int(order[i]) for i in ranked]


def run() -> Path:
    if sha(PANEL) != PANEL_SHA:
        raise ValueError("public panel changed")
    replay = checked(REPLAY, REPLAY_SHA)
    if replay["energy"] != ENERGY_SHA or sha(FEATURES) != FEATURES_SHA:
        raise ValueError("energy replay provenance mismatch")
    rows, spectra, _, bank = inputs_with_energy()
    d2 = [r for r in rows if r["tier"] == "D2"]
    panel = pd.read_parquet(PANEL)
    panel = panel[panel["scenario"] == "structure_in_pool_no_reference"].copy()
    projections = public_orders(panel, d2)
    with np.load(FEATURES, allow_pickle=False) as archive:
        numeric = {key: archive[key] for key in archive.files}
    split = folds(rows)
    import importlib

    ranker = importlib.import_module("meta_ranker_infer_v2")
    model = ranker.SwarmMetaRankerV2(BUNDLES[165])
    by_mid = {r["mid"]: r for r in d2}

    # First prove that energy restoration, C2a, feature ordering and the
    # Iter17 tail reconstruct the frozen packaged control exactly.
    original = {r["mid"]: list(range(min(25, len(r["ordered_smiles"])))) for r in rows}
    c2a = choices(rows, spectra, bank, original)
    for row in d2:
        mid = row["mid"]
        eight = numeric[mid][:, :8] if mid in numeric else None
        reconstructed = control(original[mid], c2a.get(mid), eight, bank.get(mid), ranker.EIGHT_NAMES)
        if reconstructed != replay["orders"][mid]["base"]:
            raise AssertionError(f"v162 control reconstruction mismatch for {mid}")
        if mid in numeric and tail_eligible(row):
            scored_input = list(original[mid])
            pick = c2a.get(mid)
            if pick is not None:
                scored_input[0], scored_input[pick] = scored_input[pick], scored_input[0]
            predicted = heldout_v165_order(
                row, scored_input, numeric[mid], bank[mid], model,
                split[row["truth_official_key14"]], float(row["d_max"]),
                keep1=pick is not None,
            )
            if predicted != replay["orders"][mid]["v165"]:
                raise AssertionError(f"packaged v165 reconstruction mismatch for {mid}")

    # Re-evaluate the unanimous four-channel C2a swap on the projected public
    # ordering, then apply that same decision to both matched local pipelines.
    c2a_decisions = []
    for row in d2:
        mid = row["mid"]
        if mid not in projections or mid not in bank or row["d_max"] >= 0.825:
            continue
        perm = projections[mid]["perm"]
        top = row["ordered_smiles"][:25]
        keys = row["ordered_official_keys"][:25]
        pick = challenger([top[i] for i in perm], [keys[i] for i in perm], bank[mid][perm])
        truth_key = row["raw_truth_key14"]
        blind = all(s["adduct"] not in COVERED for s in spectra[truth_key])
        c2a_decisions.append(dict(mid=mid, pick=pick, blind=blind))
    public_c2a = moves(c2a_decisions, blind_only=True)

    records = []
    for mid, p in projections.items():
        row = by_mid[mid]
        perm = list(p["perm"])
        pick = public_c2a.get(mid)
        scoring_perm = list(perm)
        if pick is not None:
            scoring_perm[0], scoring_perm[pick] = scoring_perm[pick], scoring_perm[0]
        pub_rank = int(p["public_rank"])
        truth_i = (row["ordered_official_keys"].index(row["truth_official_key14"])
                   if row["truth_official_key14"] in row["ordered_official_keys"][:25] else -1)
        projected_rank = perm.index(truth_i) + 1 if truth_i >= 0 else -1
        if mid in numeric and mid in bank:
            base_order = control(perm, pick, numeric[mid][:, :8], bank[mid], ranker.EIGHT_NAMES)
        else:
            base_order = scoring_perm
        orders = {"v162_matched": base_order, "v165_matched": base_order}
        eligible = mid in numeric and mid in bank and tail_eligible(row) and p["lib_max"] < 0.80
        if eligible:
            orders["v165_matched"] = heldout_v165_order(
                row, scoring_perm, numeric[mid], bank[mid], model,
                split[row["truth_official_key14"]], p["lib_max"],
                margin=0.35, keep1=pick is not None,
            )
        ranks = {name: (order.index(truth_i) + 1 if truth_i >= 0 and truth_i in order else -1)
                 for name, order in orders.items()}
        records.append(dict(
            mid=mid, truth=row["truth_official_key14"], public_rank=pub_rank,
            projected_rank=projected_rank, c2a_lock=pick is not None, ranks=ranks,
            overlap=p["public_local_overlap"], public_candidates=p["public_candidates"],
            public_top25_overlap=p["public_top25_overlap"],
            exact_top25_candidate_set=p["exact_top25_candidate_set"],
            eligible=bool(eligible), public_lib_max=p["lib_max"],
        ))

    def ranks(name: str) -> list[int]:
        return [int(r["ranks"][name]) for r in records]

    def credit(values):
        values = np.asarray(values, dtype=float)
        return np.where((values > 0) & (values <= 25), 1.0 / np.maximum(values, 1.0), 0.0)

    def paired(before, after):
        b, a = np.asarray(before, dtype=int), np.asarray(after, dtype=int)
        delta = credit(a) - credit(b)
        rng = np.random.default_rng(20261215)
        boot = rng.choice(delta, size=(4000, len(delta))).mean(axis=1) if len(delta) else np.zeros(1)
        b_rank1 = b == 1
        rescue_from = {
            str(i): int(((b == i) & (a == 1)).sum()) for i in (2, 3, 4, 5)
        }
        rescue_from["6-25"] = int(((b >= 6) & (b <= 25) & (a == 1)).sum())
        rescue_from["absent"] = int(((b <= 0) & (a == 1)).sum())
        damage_to = {
            "2-5": int((b_rank1 & (a >= 2) & (a <= 5)).sum()),
            "6-25": int((b_rank1 & (a >= 6) & (a <= 25)).sum()),
            "absent": int((b_rank1 & ((a <= 0) | (a > 25))).sum()),
        }
        return dict(
            n=len(b), delta=float(delta.mean()) if len(delta) else 0.0,
            paired_95pct=np.quantile(boot, [0.025, 0.975]).tolist(),
            rank1_rescues=int(((a == 1) & ~b_rank1).sum()),
            rank1_damage=int((b_rank1 & ~ (a == 1)).sum()),
            rescues_from= rescue_from, rank1_damage_to=damage_to,
            changed=int((a != b).sum()), improved=int((delta > 0).sum()),
            worsened=int((delta < 0).sum()),
            gained_top25=int(((credit(a) > 0) & (credit(b) == 0)).sum()),
            lost_top25=int(((credit(a) == 0) & (credit(b) > 0)).sum()),
        )

    now = datetime.now(timezone.utc)
    output = ROOT / "artifacts/validation" / f"v165_public_transfer_{now:%Y%m%dT%H%M%SZ}.json"
    variants = {}
    base = ranks("v162_matched")
    for name in ("v165_matched",):
        result = ranks(name)
        selected = [r for r in records if r["eligible"]]
        not_selected = [r for r in records if not r["eligible"]]
        eligible_before = [int(r["ranks"]["v162_matched"]) for r in selected]
        eligible_after = [int(r["ranks"][name]) for r in selected]
        variants[name] = dict(
            metrics=metrics(result),
            paired=paired(base, result),
            eligible=dict(
                baseline=metrics(eligible_before), result=metrics(eligible_after),
                paired=paired(eligible_before, eligible_after),
            ),
            ineligible=dict(
                n=len(not_selected),
                changed=int(sum(r["ranks"]["v162_matched"] != r["ranks"][name]
                                for r in not_selected)),
            ),
        )
    payload = dict(
        utc=now.isoformat(),
        benchmark="CASMI26 natural-product panel / structure_in_pool_no_reference",
        comparison="Matched projected v162/C2a/Iter17 control versus the identity-held-out packaged v165 ranker",
        record_count=len(records),
        panel_sha256=sha(PANEL), panel_rows=int(len(panel)), panel_molecules=int(panel.molecule.nunique()),
        local_rows=len(d2), projection_count=len(projections),
        replay_sha256=sha(REPLAY), features_sha256=sha(FEATURES),
        c2a=dict(original_local_locks=len(c2a), projected_public_locks=len(public_c2a),
                 projected_decisions=len(c2a_decisions), cap_per_tier=15,
                 projected_effect=paired(
                     [int(r["projected_rank"]) for r in records],
                     [int(r["ranks"]["v162_matched"]) for r in records],
                 )),
        model_bundle={str(BUNDLES[165].relative_to(ROOT)): {"sha256": sha(BUNDLES[165] / "meta_models.json.zlib")}},
        controls=[
            "Public candidate order is projected onto the frozen local top-25 identities; non-overlapping public candidates are not scored.",
            "The four-channel C2a swap is recomputed on that projected order and applied identically to both arms; each tier keeps the published cap of 15.",
            "The paired control rebuilds the Iter17 tail using measured-energy four-scorer values; exact reconstruction was asserted on every local D2 row.",
            "The v165 arm rebuilds features after C2a and uses the identity-held-out fold; packaged local orders were asserted for every cached D2 list.",
            "One GroupKFold-held-out model is used per official identity.",
            "The panel and public checkpoint exposure are not independent evidence for hidden-test performance.",
        ],
        coverage=dict(
            projected_truths=int(sum(r["projected_rank"] > 0 for r in records)),
            v165_eligible=int(sum(r["eligible"] for r in records)),
            v162_candidate_coverage=metrics(base)["candidate_coverage"],
            public_list_median_candidates=float(np.median([r["public_candidates"] for r in records])),
            local_candidates_in_public_list_median=float(np.median([r["overlap"] for r in records])),
            local_top25_in_public_top25_median=float(np.median([r["public_top25_overlap"] for r in records])),
            exact_top25_candidate_set_matches=int(sum(r["exact_top25_candidate_set"] for r in records)),
            top25_overlap_distribution={str(i): int(sum(r["public_top25_overlap"] == i for r in records))
                                        for i in range(26)},
            public_rank1=int(sum(r["public_rank"] == 1 for r in records)),
            projected_rank1=int(sum(r["projected_rank"] == 1 for r in records)),
        ),
        projected_metrics=metrics([int(r["projected_rank"]) for r in records]),
        v162_matched_metrics=metrics(base), variants=variants,
        records=records,
    )
    output.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    print(output, sha(output))
    print("projected", payload["projected_metrics"])
    for name, result in variants.items():
        print(name, result["metrics"]["MRR@25"], result["paired"])
    return output


if __name__ == "__main__":
    run()
