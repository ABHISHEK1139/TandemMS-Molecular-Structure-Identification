"""Step B: Fragment + Neutral Loss Coherence Module.

Implements the unified fragmentation and neutral loss coherence score:
- Gaussian mass-accuracy weighted fragment explanation
- Chemically plausible neutral loss matching
- Elemental and heteroatom consistency (halogen doublets, isobar separation)
- Composite z_coherence score
"""
from __future__ import annotations

import re
import numpy as np

PROTON = 1.007276
H = 1.007825
CARRIERS = {
    "[M+H]+": (PROTON,),
    "[M+Na]+": (22.989218,),
    "[M+K]+": (38.963158,),
    "[M+NH4]+": (18.033823,),
    "[M-H]-": (-PROTON,),
    "[M+Cl]-": (34.969402,),
    "[M+HCOO]-": (44.998201,),
    "[M+CH3COO]-": (59.013851,),
    "[2M+H]+": (PROTON / 2.0,),
    "[2M-H]-": (-PROTON / 2.0,),
}

COMMON_NEUTRAL_LOSSES = [
    ("H2O", 18.010565, {"O": 1, "H": 2}),
    ("CO", 27.994915, {"C": 1, "O": 1}),
    ("CO2", 43.989829, {"C": 1, "O": 2}),
    ("NH3", 17.026549, {"N": 1, "H": 3}),
    ("HCN", 27.010899, {"C": 1, "N": 1, "H": 1}),
    ("CH2O", 30.010565, {"C": 1, "H": 2, "O": 1}),
    ("CH3OH", 32.026215, {"C": 1, "H": 4, "O": 1}),
    ("H2O+CO", 46.005479, {"C": 1, "H": 2, "O": 2}),
    ("CH3COOH", 60.021129, {"C": 2, "H": 4, "O": 2}),
    ("SO2", 63.961900, {"S": 1, "O": 2}),
    ("H2S", 33.987721, {"S": 1, "H": 2}),
    ("HCl", 35.976678, {"Cl": 1, "H": 1}),
    ("HF", 20.006229, {"F": 1, "H": 1}),
]


def parse_formula(f_str: str) -> dict[str, int]:
    if not isinstance(f_str, str) or not f_str:
        return {}
    matches = re.findall(r'([A-Z][a-z]*)(\d*)', f_str)
    res = {}
    for elem, cnt in matches:
        res[elem] = int(cnt) if cnt else 1
    return res


def can_support_loss(elem_counts: dict[str, int], req_counts: dict[str, int]) -> bool:
    for elem, req in req_counts.items():
        if elem_counts.get(elem, 0) < req:
            return False
    return True


def detect_spectral_halogens(qm: np.ndarray, qp: np.ndarray) -> tuple[float, float]:
    """Detects presence of Bromine (1:1 doublet at +1.998 Da) or Chlorine (3:1 doublet at +1.997 Da)."""
    has_br_score = 0.0
    has_cl_score = 0.0
    n = len(qm)
    if n < 2:
        return 0.0, 0.0
    
    for i in range(n):
        if qp[i] < 0.02:
            continue
        # Search for partner peak at +1.998 Da
        target_br = qm[i] + 1.9979
        idx = np.searchsorted(qm, target_br)
        for off in (-1, 0, 1):
            k = idx + off
            if 0 <= k < n:
                if abs(qm[k] - target_br) <= 0.010:
                    ratio = qp[k] / max(qp[i], 1e-6)
                    # For Bromine, ratio ~ 1.0 (0.7 to 1.3)
                    if 0.6 <= ratio <= 1.4:
                        has_br_score = max(has_br_score, float(np.sqrt(qp[i] * qp[k])))
                    # For Chlorine, ratio ~ 0.32 (0.2 to 0.45)
                    elif 0.20 <= ratio <= 0.45:
                        has_cl_score = max(has_cl_score, float(np.sqrt(qp[i] * qp[k])))
    return has_br_score, has_cl_score


def compute_fragment_coherence(
    frag_masses: np.ndarray,
    cand_mass: float,
    cand_formula: str,
    qm: np.ndarray,
    qp: np.ndarray,
    p_mz: float,
    adduct: str,
    br_spectral: float = 0.0,
    cl_spectral: float = 0.0,
    tol: float = 0.015,
    sigma: float = 0.005,
) -> float:
    """Computes a chemically coherent fragment + neutral loss score."""
    if len(frag_masses) == 0 or len(qm) == 0:
        return 0.0
    
    car = CARRIERS.get(adduct, (PROTON,) if "+" in adduct[-2:] else (-PROTON,))
    ions = np.sort(
        np.concatenate([frag_masses + dh * H + c for dh in (-2, -1, 0, 1, 2) for c in car])
    )
    
    pw = np.sqrt(qp)
    tot_w = float(pw.sum())
    if tot_w <= 0:
        return 0.0
    
    # 1. Gaussian Mass-Accuracy Peak Matching
    idx_p = np.searchsorted(ions, qm)
    acc_sum = 0.0
    for off in (-1, 0):
        k = np.clip(idx_p + off, 0, len(ions) - 1)
        err = np.abs(ions[k] - qm)
        matched = err <= tol
        if np.any(matched):
            w_acc = np.exp(-0.5 * (err[matched] / sigma) ** 2)
            acc_sum += np.sum(pw[matched] * w_acc)
    frag_acc_score = acc_sum / tot_w
    
    # 2. Neutral Loss Coherence
    obs_losses = p_mz - qm
    elem_counts = parse_formula(cand_formula)
    
    loss_score = 0.0
    # Check canonical common losses
    for l_name, l_mass, req_elems in COMMON_NEUTRAL_LOSSES:
        diffs = np.abs(obs_losses - l_mass)
        match_idx = np.where(diffs <= tol)[0]
        if len(match_idx) > 0:
            for m_i in match_idx:
                loss_w = pw[m_i] * np.exp(-0.5 * (diffs[m_i] / sigma) ** 2)
                if can_support_loss(elem_counts, req_elems):
                    loss_score += 1.5 * loss_w
                else:
                    # Penalize claiming an impossible loss
                    loss_score -= 1.0 * loss_w
    
    # Check candidate-specific in-silico losses (cand_mass - frag_masses)
    cand_losses = np.sort(cand_mass - frag_masses)
    cand_losses = cand_losses[cand_losses > 0]
    if len(cand_losses) > 0:
        idx_l = np.searchsorted(cand_losses, obs_losses)
        for off in (-1, 0):
            k = np.clip(idx_l + off, 0, len(cand_losses) - 1)
            err_l = np.abs(cand_losses[k] - obs_losses)
            matched_l = err_l <= tol
            if np.any(matched_l):
                w_acc_l = np.exp(-0.5 * (err_l[matched_l] / sigma) ** 2)
                loss_score += np.sum(pw[matched_l] * w_acc_l)
    
    loss_contrib = loss_score / tot_w
    
    # 3. Heteroatom Consistency
    hetero_score = 0.0
    cand_has_br = elem_counts.get("Br", 0) > 0
    cand_has_cl = elem_counts.get("Cl", 0) > 0
    cand_has_s = elem_counts.get("S", 0) > 0
    
    if br_spectral > 0.05:
        hetero_score += 0.50 if cand_has_br else -0.50
    if cl_spectral > 0.05:
        hetero_score += 0.30 if cand_has_cl else -0.30
    
    return float(frag_acc_score + 0.35 * loss_contrib + 0.25 * hetero_score)
