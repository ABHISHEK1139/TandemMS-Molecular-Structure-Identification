"""Leakage-resistant utilities for the CASMI hard-isomer gate.

This module deliberately separates three quantities that earlier experiments
conflated: membership in the candidate catalogue, survival of the mass window,
and ordering conditional on survival.  It contains no model code so the gate can
be used before deciding which scorer to train.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold


def murcko_key(smiles: str) -> str:
    """Return a deterministic scaffold key, or ``""`` for invalid SMILES."""
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return ""
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    return Chem.MolToSmiles(scaffold, canonical=True) if scaffold is not None else ""


def morgan_fp(smiles: str, radius: int = 2, nbits: int = 2048):
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    return AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=nbits)


def rank_hard_decoys(
    truth_smiles: str,
    candidate_smiles: Sequence[str],
    candidate_keys: Sequence[str],
    truth_key: str,
    limit: int,
) -> list[tuple[str, str, float]]:
    """Return nearest non-truth structures by 2D Tanimoto similarity.

    The input is already restricted by the shipped precursor window and formula
    in the builder.  Restricting here would hide retrieval choices inside a
    scoring helper, so this function only ranks the supplied potential decoys.
    """
    truth = morgan_fp(truth_smiles)
    if truth is None:
        return []
    out: list[tuple[str, str, float]] = []
    for smi, key in zip(candidate_smiles, candidate_keys):
        key = str(key)
        if key == truth_key:
            continue
        fp = morgan_fp(str(smi))
        if fp is not None:
            out.append((key, str(smi), float(DataStructs.TanimotoSimilarity(truth, fp))))
    out.sort(key=lambda row: (-row[2], row[0], row[1]))
    return out[:limit]


def blind_key_sets(
    truth_key: str,
    formula_keys: Iterable[str],
    scaffold_keys: Iterable[str],
) -> dict[str, list[str]]:
    """Produce nested, auditable library masks for one benchmark molecule."""
    exact = {str(truth_key)}
    formula = exact | {str(k) for k in formula_keys if k}
    scaffold = formula | {str(k) for k in scaffold_keys if k}
    return {
        "exact": sorted(exact),
        "formula": sorted(formula),
        "scaffold": sorted(scaffold),
    }


def separate_coverage(
    truth_in_catalogue: bool,
    truth_in_window: bool,
    rank: int | None,
    cutoff: int = 25,
) -> dict[str, float | int]:
    """Return non-overlapping membership, retrieval, and ordering metrics."""
    ordering_rank = int(rank) if rank is not None and rank > 0 else 0
    return {
        "catalog_membership": int(bool(truth_in_catalogue)),
        "window_recall_given_membership": int(bool(truth_in_catalogue and truth_in_window)),
        "rank": ordering_rank,
        "recall_at_cutoff": int(ordering_rank and ordering_rank <= cutoff),
        "reciprocal_rank_at_cutoff": (1.0 / ordering_rank)
        if ordering_rank and ordering_rank <= cutoff
        else 0.0,
    }


def aggregate_coverage(rows: Sequence[dict], cutoff: int = 25) -> dict[str, float]:
    """Aggregate the three layers without silently conditioning denominators."""
    if not rows:
        return {"n": 0, "catalog_membership": 0.0,
                "window_recall_given_membership": 0.0,
                "mrr_at_cutoff": 0.0}
    membership = np.array([r["catalog_membership"] for r in rows], dtype=float)
    in_window = np.array([r["window_recall_given_membership"] for r in rows], dtype=float)
    rr = np.array([r["reciprocal_rank_at_cutoff"] for r in rows], dtype=float)
    present = membership > 0
    return {
        "n": int(len(rows)),
        "catalog_membership": float(membership.mean()),
        "window_recall_given_membership": float(in_window[present].mean()) if present.any() else 0.0,
        "mrr_at_cutoff": float(rr.mean()),
    }


def historical_sign_gate(control: float, historical: dict[str, float], observed: dict[str, float]) -> dict:
    """Check that a proposed gate reproduces known leaderboard directions.

    ``historical`` and ``observed`` hold scores for the same named variants.
    A candidate gate is not promotion-eligible until it gets every non-tied sign
    relative to the control correct.
    """
    checks = {}
    for name, lb_score in historical.items():
        if name not in observed or np.isclose(lb_score, control):
            continue
        expected = int(np.sign(lb_score - control))
        got = int(np.sign(observed[name] - observed["control"]))
        checks[name] = {"expected": expected, "observed": got, "pass": expected == got}
    return {"eligible": bool(checks) and all(x["pass"] for x in checks.values()), "checks": checks}
