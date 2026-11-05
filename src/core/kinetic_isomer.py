"""Kinetic Isomer Discrimination and Slot-Preserving Formula Z-Score Fusion Module.

Implements Milestone 2 requirements for the CASMI 2026 molecular identification pipeline:
- Sample standard deviation z-score standardization (ddof=1, pandas semantics)
- Formula grouping and candidate pre-filtering (filtering singletons and candidates beyond top_n)
- Multi-model kinetic intensity fusion:
    fused = w_base * z(ranker) + lam_ice * z(ice) + lam_gl * z(gl)
- Strict slot preservation: isobaric candidates swap only within their original rank slots;
  non-isomeric slots and overall candidate set membership are invariant
- Discretization on a tie_eps = 1e-9 grid for stable, deterministic tie-breaking
- Absolute preservation of quartic direct priority shielded Class 1 reference matches:
  shielded candidates are pinned/locked to slot 0 within their formula cluster,
  and only unshielded candidates are re-ranked across remaining slots
- Robust support for NumPy scalar types (np.floating, np.integer, numbers.Number)
- Safe handling of explicit None candidate records and score fields without TypeError
"""
from __future__ import annotations

import math
import numbers
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

try:
    import numpy as np

    NUMERIC_TYPES = (numbers.Number, int, float, np.floating, np.integer)
    HAVE_NUMPY = True
except ImportError:
    NUMERIC_TYPES = (numbers.Number, int, float)  # type: ignore
    HAVE_NUMPY = False

try:
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    HAVE_RDKIT = True
except ImportError:
    HAVE_RDKIT = False


DEFAULT_TOP_N: int = 60
DEFAULT_MIN_COVERED: int = 2
DEFAULT_TIE_EPS: float = 1e-9
DEFAULT_LAMS: Tuple[float, float] = (0.5, 0.5)
SHIELD_THRESHOLD_SCORE: float = 2000.0


# ==============================================================================
# Helper Functions: Numeric Validation & Safe Extraction
# ==============================================================================


def _is_finite_num(v: Any) -> bool:
    """Return True if v is a valid non-boolean finite number."""
    if v is None or isinstance(v, bool):
        return False
    if isinstance(v, NUMERIC_TYPES):
        try:
            f = float(v)
            return math.isfinite(f)
        except (TypeError, ValueError, OverflowError):
            return False
    return False


def _clean_float(val: Any) -> Optional[float]:
    """Safely convert numeric value (including numpy scalars) to float, or None."""
    if _is_finite_num(val):
        try:
            return float(val)
        except (TypeError, ValueError, OverflowError):
            return None
    return None


def _extract_score(c: Dict[str, Any], field: str = "score") -> float:
    """Safely extract the first valid finite numeric score from candidate dictionary."""
    for k in (field, "final_score", "base_score", "priority_score"):
        val = c.get(k)
        if val is not None and _is_finite_num(val):
            try:
                return float(val)
            except (TypeError, ValueError, OverflowError):
                pass
    return 0.0


def is_candidate_shielded(
    cand: Any = None,
    score: Optional[float] = None,
    shield_bonus: Optional[float] = None,
) -> bool:
    """Detect whether a candidate has active Class 1 direct library priority shielding.

    A candidate is shielded if:
    - Explicit boolean flag `is_shielded` is True
    - `shield_bonus` or `shielding_bonus` > 0
    - `direct_sim` or `direct_similarity` >= 0.20
    - Any score field (final_score, base_score, priority_score, score) >= 2000.0
    - Passed scalar `shield_bonus` > 0 or scalar `score` >= 2000.0
    """
    if isinstance(cand, dict):
        if bool(cand.get("is_shielded")):
            return True
        for sb_key in ("shield_bonus", "shielding_bonus"):
            val = cand.get(sb_key)
            if val is not None:
                try:
                    if float(val) > 0.0:
                        return True
                except (TypeError, ValueError, OverflowError):
                    pass
        for sim_key in ("direct_sim", "direct_similarity"):
            val = cand.get(sim_key)
            if val is not None:
                try:
                    if float(val) >= 0.20:
                        return True
                except (TypeError, ValueError, OverflowError):
                    pass
        for sc_key in ("final_score", "score", "base_score", "priority_score"):
            val = cand.get(sc_key)
            if val is not None:
                try:
                    if float(val) >= SHIELD_THRESHOLD_SCORE:
                        return True
                except (TypeError, ValueError, OverflowError):
                    pass

    if shield_bonus is not None and shield_bonus > 0.0:
        return True
    if score is not None and score >= SHIELD_THRESHOLD_SCORE:
        return True
    return False


# ==============================================================================
# 1. Sample Z-Score Standardization
# ==============================================================================


def compute_group_z_scores(vals: Sequence[Optional[float]]) -> List[float]:
    """Compute sample z-scores with ddof=1 matching pandas groupby-transform semantics.

    Parameters
    ----------
    vals : sequence of float or None
        Input numeric values, which may include None, NaN, Inf, boolean values,
        or NumPy numeric types (np.float32, np.float64, np.integer).

    Returns
    -------
    list of float
        Standardized z-scores. Missing, NaN, Inf, zero variance, or groups with
        fewer than 2 valid entries evaluate strictly to 0.0.
    """
    if not vals:
        return []

    ok = [_is_finite_num(v) for v in vals]
    xs = [float(v) for v, o in zip(vals, ok) if o]  # type: ignore[arg-type]
    n = len(xs)
    if n < 2:
        return [0.0] * len(vals)

    # Scale extreme inputs to prevent OverflowError in variance sum((x - mu)**2)
    max_abs = max(abs(x) for x in xs)
    scale = max_abs if max_abs > 1e150 else 1.0
    if scale > 1.0:
        xs = [x / scale for x in xs]

    mu = sum(xs) / n
    var = sum((x - mu) ** 2 for x in xs) / (n - 1)
    if var <= 0.0:
        return [0.0] * len(vals)

    sd = math.sqrt(var)
    if sd <= 0.0:
        return [0.0] * len(vals)

    if scale > 1.0:
        return [(((float(v) / scale) - mu) / sd) if o else 0.0 for v, o in zip(vals, ok)]  # type: ignore[arg-type]
    return [((float(v) - mu) / sd) if o else 0.0 for v, o in zip(vals, ok)]  # type: ignore[arg-type]


def z_score_sample(vals: Sequence[Optional[float]], ddof: int = 1) -> List[float]:
    """Compute sample z-scores with configurable degree of freedom (default ddof=1)."""
    if ddof == 1:
        return compute_group_z_scores(vals)

    if not vals:
        return []

    ok = [_is_finite_num(v) for v in vals]
    xs = [float(v) for v, o in zip(vals, ok) if o]  # type: ignore[arg-type]
    n = len(xs)
    denom = n - ddof if ddof >= 0 else n
    if n < 2 or denom <= 0:
        return [0.0] * len(vals)

    max_abs = max(abs(x) for x in xs)
    scale = max_abs if max_abs > 1e150 else 1.0
    if scale > 1.0:
        xs = [x / scale for x in xs]

    mu = sum(xs) / n
    var = sum((x - mu) ** 2 for x in xs) / denom
    if var <= 0.0:
        return [0.0] * len(vals)

    sd = math.sqrt(var)
    if sd <= 0.0:
        return [0.0] * len(vals)

    if scale > 1.0:
        return [(((float(v) / scale) - mu) / sd) if o else 0.0 for v, o in zip(vals, ok)]  # type: ignore[arg-type]
    return [((float(v) - mu) / sd) if o else 0.0 for v, o in zip(vals, ok)]  # type: ignore[arg-type]


# Alias matching explorer naming
compute_sample_z_scores = compute_group_z_scores


# ==============================================================================
# 2. Formula Grouping & Candidate Pruning Utilities
# ==============================================================================


def extract_formula_groups(
    formulas: Sequence[str],
    top_n: int = DEFAULT_TOP_N,
    min_size: int = 2,
) -> Dict[str, List[int]]:
    """Group 0-based candidate indices by molecular formula up to top_n.

    Parameters
    ----------
    formulas : sequence of str
        Molecular formulas aligned with candidates.
    top_n : int, default 60
        Maximum candidate index (exclusive) considered for grouping.
    min_size : int, default 2
        Minimum group size to include in the output.

    Returns
    -------
    dict of str to list of int
        Mapping from chemical formula to list of ascending slot indices.
    """
    m = min(int(top_n), len(formulas))
    groups: Dict[str, List[int]] = {}
    for i in range(m):
        f = formulas[i]
        if f and f != "UNKNOWN":
            groups.setdefault(f, []).append(i)

    if min_size > 1:
        return {f: idx for f, idx in groups.items() if len(idx) >= min_size}
    return groups


def select_isomer_prediction_candidates(
    candidates: Union[Sequence[Dict[str, Any]], Sequence[str]],
    formulas: Optional[Sequence[str]] = None,
    top_n: int = DEFAULT_TOP_N,
) -> List[str]:
    """Select candidate SMILES belonging to formula groups with >= 2 members inside top_n.

    Singletons and candidates beyond top_n cannot be reordered by slot-preserving
    fusion, so pruning them saves substantial forward model GPU compute.

    Parameters
    ----------
    candidates : sequence of dict or sequence of str
        Candidate dictionaries or SMILES strings.
    formulas : sequence of str, optional
        Aligned chemical formulas if candidates is a sequence of SMILES.
    top_n : int, default 60
        Cutoff rank depth.

    Returns
    -------
    list of str
        Unique candidate SMILES belonging to non-singleton formula groups within top_n,
        preserving primary ranking order.
    """
    m = min(int(top_n), len(candidates))
    if m == 0:
        return []

    smis: List[str] = []
    forms: List[str] = []

    if formulas is not None:
        for i in range(m):
            item = candidates[i]
            s = item.get("smiles", "") if isinstance(item, dict) else str(item)
            f = str(formulas[i]) if i < len(formulas) else "UNKNOWN"
            smis.append(s)
            forms.append(f)
    else:
        for i in range(m):
            item = candidates[i]
            if isinstance(item, dict):
                s = str(item.get("smiles", ""))
                f = str(item.get("formula", ""))
                if (not f or f == "UNKNOWN") and HAVE_RDKIT and s:
                    mol = Chem.MolFromSmiles(s)
                    f = CalcMolFormula(mol) if mol else "UNKNOWN"
                smis.append(s)
                forms.append(f or "UNKNOWN")
            else:
                smis.append(str(item))
                forms.append("UNKNOWN")

    cnt: Dict[str, int] = {}
    for f in forms:
        if f and f != "UNKNOWN":
            cnt[f] = cnt.get(f, 0) + 1

    selected: List[str] = []
    seen = set()
    for s, f in zip(smis, forms):
        if s and f and f != "UNKNOWN" and cnt.get(f, 0) >= 2 and s not in seen:
            selected.append(s)
            seen.add(s)

    return selected


# Aliases matching explorer references
filter_ice_candidates = select_isomer_prediction_candidates
ice_candidates = select_isomer_prediction_candidates


# ==============================================================================
# 3. Same-Formula Slot-Preserving Multi-Model Reranking Kernel
# ==============================================================================


def rerank_same_formula_multi(
    smiles: Sequence[str],
    keys: Optional[Sequence[str]],
    scores: Sequence[float],
    formulas: Sequence[str],
    score_dicts: Sequence[Union[Dict[str, Optional[float]], Sequence[Optional[float]]]],
    lams: Optional[Sequence[float]] = None,
    w_base: float = 1.0,
    top_n: int = DEFAULT_TOP_N,
    min_covered: int = DEFAULT_MIN_COVERED,
    tie_eps: float = DEFAULT_TIE_EPS,
    shield_mask: Optional[Sequence[bool]] = None,
) -> List[int]:
    """Compute permutation indices with slot-preserving multi-model isomer fusion.

    Parameters
    ----------
    smiles : sequence of str
        Candidate SMILES in current ranked order.
    keys : sequence of str, optional
        InChIKey14 or identifier strings aligned with smiles.
    scores : sequence of float
        Base ranker scores.
    formulas : sequence of str
        Chemical formulas aligned with smiles.
    score_dicts : sequence of dict or sequence
        Model score mappings (e.g., [ice_scores, gl_scores]).
    lams : sequence of float, optional
        Fusion weights corresponding to each score dict. Defaults to 0.5 for each dict.
        Raises ValueError if explicit lams length does not match score_dicts length.
    w_base : float, default 1.0
        Weight applied to base ranker z-scores.
    top_n : int, default 60
        Rank depth within which formula groups are re-ranked.
    min_covered : int, default 2
        Minimum candidates covered by at least one forward model to trigger reordering.
    tie_eps : float, default 1e-9
        Discretization grid to eliminate floating-point roundoff jitter on exact ties.
    shield_mask : sequence of bool, optional
        Boolean flags indicating whether each candidate is shielded by quartic priority.

    Returns
    -------
    list of int
        Permutation mapping new rank slots back to original candidate indices.
        Guaranteed: slots outside multi-candidate formula groups, or groups with
        insufficient coverage, strictly retain their original index positions.
        Shielded candidates strictly retain slot 0 within their formula cluster.
    """
    n = len(smiles)
    order = list(range(n))
    if n == 0 or not score_dicts:
        return order

    # Enforce strict length validation matching reference implementation (gl_fuse.py:63)
    if lams is not None:
        if len(score_dicts) != len(lams):
            raise ValueError(
                f"Mismatch: len(score_dicts)={len(score_dicts)} != len(lams)={len(lams)}"
            )
        resolved_lams = [float(lam) for lam in lams]
    else:
        resolved_lams = [0.5] * len(score_dicts)

    def _getter(sc: Union[Dict[str, Optional[float]], Sequence[Optional[float]]]):
        if isinstance(sc, dict):
            return lambda idx: (
                sc.get(smiles[idx])
                if smiles[idx] in sc
                else (sc.get(keys[idx]) if keys and idx < len(keys) and keys[idx] in sc else None)
            )
        elif isinstance(sc, (list, tuple)):
            return lambda idx: sc[idx] if idx < len(sc) else None
        return lambda idx: None

    active_scorers = [
        (_getter(sc), lam)
        for sc, lam in zip(score_dicts, resolved_lams)
        if sc is not None
    ]

    if not active_scorers:
        return order

    m = min(int(top_n), n)
    groups: Dict[str, List[int]] = {}
    for i in range(m):
        f = formulas[i] if i < len(formulas) and formulas[i] and formulas[i] != "UNKNOWN" else f"__UNK_{i}__"
        groups.setdefault(f, []).append(i)

    for f, idx in groups.items():
        if len(idx) < 2:
            continue

        # Check for shielded candidates within this formula cluster
        is_shielded_flags = [
            bool(
                (shield_mask[i] if shield_mask is not None and i < len(shield_mask) else False)
                or (scores[i] is not None and scores[i] >= SHIELD_THRESHOLD_SCORE)
            )
            for i in idx
        ]

        shielded_sub = [i for i, sh in zip(idx, is_shielded_flags) if sh]
        unshielded_sub = [i for i, sh in zip(idx, is_shielded_flags) if not sh]

        # Remedy for Requirement R1:
        # If shielded candidates exist in this formula cluster, pin them to the front slots
        # of the formula group. Only re-rank unshielded candidates across remaining slots.
        if shielded_sub:
            num_shielded = len(shielded_sub)
            for slot, src in zip(idx[:num_shielded], shielded_sub):
                order[slot] = src

            if len(unshielded_sub) < 2:
                for slot, src in zip(idx[num_shielded:], unshielded_sub):
                    order[slot] = src
                continue

            rerank_indices = unshielded_sub
            target_slots = idx[num_shielded:]
        else:
            rerank_indices = idx
            target_slots = idx

        cols = []
        for get_fn, lam in active_scorers:
            vals = [_clean_float(get_fn(i)) for i in rerank_indices]
            cov = sum(x is not None for x in vals)
            cols.append((vals, lam, cov))

        # Check coverage gate: at least one model must cover >= max(2, min_covered)
        if not any(cov >= max(2, min_covered) for _, _, cov in cols):
            continue

        base_z = compute_group_z_scores([scores[i] for i in rerank_indices])
        fused = [float(w_base) * b for b in base_z]
        n_act = 0

        for vals, lam, cov in cols:
            if cov >= 2:
                zi = compute_group_z_scores(vals)
                fused = [a + lam * b for a, b in zip(fused, zi)]
                n_act += 1

        if n_act >= 1 and tie_eps > 0.0:
            fused = [round(x / tie_eps) for x in fused]

        # Deterministic stable sort: higher fused score first, ties keep original rank k
        new_relative = sorted(range(len(rerank_indices)), key=lambda k: (-fused[k], k))
        for slot, src in zip(target_slots, [rerank_indices[k] for k in new_relative]):
            order[slot] = src

    return order


# Aliases matching explorer references
rerank_multi = rerank_same_formula_multi
rerank_multi_isomers = rerank_same_formula_multi


# ==============================================================================
# 4. High-Level Pipeline Interface (M2 ↔ M4 Contract)
# ==============================================================================


def fuse_kinetic_isomer_scores(
    candidates: Optional[List[Dict[str, Any]]] = None,
    query_spectrum: Optional[Dict[str, Any]] = None,
    model_runners: Optional[Dict[str, Any]] = None,
    score_dicts: Optional[Sequence[Union[Dict[str, Optional[float]], Sequence[Optional[float]]]]] = None,
    ice_scores: Optional[Dict[str, Optional[float]]] = None,
    gl_scores: Optional[Dict[str, Optional[float]]] = None,
    forward_scores: Optional[Sequence[Dict[str, Optional[float]]]] = None,
    frag_scores: Optional[Dict[str, Optional[float]]] = None,
    lams: Optional[Sequence[float]] = None,
    w_base: float = 1.0,
    w_frag: float = 0.5,
    top_n: int = DEFAULT_TOP_N,
    min_covered: int = DEFAULT_MIN_COVERED,
    tie_eps: float = DEFAULT_TIE_EPS,
    score_field: str = "score",
    formula_field: str = "formula",
) -> List[Dict[str, Any]]:
    """Re-ranks candidates within same-formula blocks preserving slot boundaries.

    Adheres strictly to the PROJECT.md M2 ↔ M4 Interface Contract:
    - Normalizes scores within isobaric groups using sample z-scores (ddof=1)
    - Fuses secondary forward MS/MS intensity evidence:
        fused = w_base * z(ranker) + 0.5 * z(ice) + 0.5 * z(gl)
    - Preserves candidate set membership, non-isomeric relative positions, and
      quartic direct priority shielded Class 1 Top-1 matches
    - Guarantees input immutability: returns new copies without modifying input dicts
    - Model score parameter precedence:
        1. score_dicts: explicit sequence of score dictionaries
        2. ice_scores and/or gl_scores: forward model prediction dictionaries
        3. forward_scores: alias for score_dicts
        4. frag_scores: legacy fragmentation score dictionary (weighted by w_frag)
        5. model_runners: dictionary of runner callables called with (candidates, query_spectrum)

    Parameters
    ----------
    candidates : list of dict, optional
        Candidate structures with scores and chemical formulas. If None, returns [].
    query_spectrum : dict, optional
        Query MS/MS spectrum peaks and metadata.
    model_runners : dict, optional
        Handles to forward model runners (ICEBERG, GLACIER).
    score_dicts : sequence of dict or sequence, optional
        Explicit forward model score maps.
    ice_scores : dict, optional
        ICEBERG 2.1 continuous MS/MS predicted spectral similarities.
    gl_scores : dict, optional
        GLACIER continuous MS/MS predicted spectral similarities.
    forward_scores : sequence of dict, optional
        Alias for score_dicts.
    frag_scores : dict, optional
        Single fragmentation score map (backward compatibility with e2e tests).
    lams : sequence of float, optional
        Model fusion weights. Defaults to (0.5, 0.5) when ice and gl are provided.
    w_base : float, default 1.0
        Base ranker z-score weight.
    w_frag : float, default 0.5
        Single frag_scores weight (when frag_scores is used).
    top_n : int, default 60
        Cutoff rank window for formula grouping.
    min_covered : int, default 2
        Minimum covered candidates required to trigger reordering.
    tie_eps : float, default 1e-9
        Discretization grid for stable tie-breaking.
    score_field : str, default 'score'
        Field name for base ranker score.
    formula_field : str, default 'formula'
        Field name for molecular formula.

    Returns
    -------
    list of dict
        Re-ranked candidate dictionaries enriched with intra-group fusion metadata.
    """
    if candidates is None or not candidates:
        return []

    # Resolve score dictionaries and lambda weights
    final_score_dicts: List[Any] = []
    final_lams: List[float] = []

    if score_dicts is not None:
        if lams is not None and len(score_dicts) != len(lams):
            raise ValueError(
                f"Mismatch: len(score_dicts)={len(score_dicts)} != len(lams)={len(lams)}"
            )
        final_score_dicts.extend(score_dicts)
        final_lams.extend(
            [float(lam) for lam in lams] if lams is not None else [0.5] * len(final_score_dicts)
        )
    elif ice_scores is not None or gl_scores is not None:
        if ice_scores is not None:
            final_score_dicts.append(ice_scores)
            final_lams.append(float(lams[0]) if lams and len(lams) > 0 else 0.5)
        if gl_scores is not None:
            final_score_dicts.append(gl_scores)
            if ice_scores is not None:
                final_lams.append(float(lams[1]) if lams and len(lams) > 1 else 0.5)
            else:
                final_lams.append(float(lams[0]) if lams and len(lams) > 0 else 0.5)
    elif forward_scores is not None:
        if lams is not None and len(forward_scores) != len(lams):
            raise ValueError(
                f"Mismatch: len(forward_scores)={len(forward_scores)} != len(lams)={len(lams)}"
            )
        final_score_dicts.extend(forward_scores)
        final_lams.extend(
            [float(lam) for lam in lams] if lams is not None else [0.5] * len(final_score_dicts)
        )
    elif frag_scores is not None:
        final_score_dicts.append(frag_scores)
        final_lams.append(float(w_frag))
    elif model_runners is not None and isinstance(model_runners, dict):
        for model_name, runner in model_runners.items():
            if callable(runner):
                try:
                    res = runner(candidates, query_spectrum)
                    if isinstance(res, dict):
                        final_score_dicts.append(res)
                        final_lams.append(0.5)
                except Exception:
                    pass

    # If no valid score mappings are active, return new copies of candidates unmodified
    if not final_score_dicts or not any(sd for sd in final_score_dicts):
        return [dict(c) for c in candidates]

    n = len(candidates)
    m = min(int(top_n), n)

    # Fast extraction only for the top_n candidates eligible for re-ranking
    smis: List[str] = []
    keys: List[str] = []
    scores: List[float] = []
    formulas: List[str] = []
    shield_flags: List[bool] = []

    for i in range(m):
        c = candidates[i]
        smi = str(c.get("smiles", "")) if isinstance(c, dict) else str(c)
        k14 = str(c.get("inchikey14") or c.get("key") or smi) if isinstance(c, dict) else smi
        f = str(c.get(formula_field, "")) if isinstance(c, dict) else ""
        if (not f or f == "UNKNOWN") and HAVE_RDKIT and smi:
            mol = Chem.MolFromSmiles(smi)
            f = CalcMolFormula(mol) if mol else "UNKNOWN"
        sc = _extract_score(c, score_field) if isinstance(c, dict) else 0.0
        sh = is_candidate_shielded(c, score=sc) if isinstance(c, dict) else (sc >= SHIELD_THRESHOLD_SCORE)

        smis.append(smi)
        keys.append(k14)
        scores.append(sc)
        formulas.append(f or "UNKNOWN")
        shield_flags.append(sh)

    sub_order = rerank_same_formula_multi(
        smiles=smis,
        keys=keys,
        scores=scores,
        formulas=formulas,
        score_dicts=final_score_dicts,
        lams=final_lams,
        w_base=w_base,
        top_n=m,
        min_covered=min_covered,
        tie_eps=tie_eps,
        shield_mask=shield_flags,
    )

    reranked: List[Dict[str, Any]] = []
    for i in range(n):
        src_idx = sub_order[i] if i < m else i
        cand = dict(candidates[src_idx])
        if formula_field not in cand or not cand[formula_field] or cand[formula_field] == "UNKNOWN":
            if src_idx < m:
                cand[formula_field] = formulas[src_idx]
            else:
                cand.setdefault(formula_field, "UNKNOWN")
        smi = cand.get("smiles", "")
        k14 = cand.get("inchikey14")
        if ice_scores is not None:
            cand["ice_score"] = ice_scores.get(smi) if smi in ice_scores else (ice_scores.get(k14) if k14 and k14 in ice_scores else None)
        if gl_scores is not None:
            cand["gl_score"] = gl_scores.get(smi) if smi in gl_scores else (gl_scores.get(k14) if k14 and k14 in gl_scores else None)
        if frag_scores is not None:
            cand["frag_score"] = frag_scores.get(smi) if smi in frag_scores else (frag_scores.get(k14) if k14 and k14 in frag_scores else None)
        cand["kinetic_fused"] = True
        reranked.append(cand)

    return reranked
