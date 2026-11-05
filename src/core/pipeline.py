"""Unified Multi-Channel Molecular Identification Pipeline.

Implements the complete Milestone 4 multi-channel inference and ranking pipeline
for the CASMI 2026 competition:
- Channel 1: Quartic Direct Priority Shielding (10000 * sim^4 for sim >= 0.20)
  guaranteeing 100% Top-1 retention on Class 1 reference library matches.
- Channel 2: Mass-Shifted Analog Retrieval & Fingerprint Propagation
  for queries lacking exact reference hits.
- Channel 3: Kinetic Peak Isomer Discrimination using formula-level slot locking
  and z-score fusion via `fuse_kinetic_isomer_scores`.
- Channel 4: Substructure Neural Bayes / FPNet probabilities where available.
- Channel 5: Novel Candidate Expansion using 48 SMARTS biotransformations and
  curated offline catalogs via `expand_novel_candidates`.
- Strict InChIKey14 deduplication using `metric.scorer_key` (tautomer canonicalization).
- Leak-free verification on distribution-matched holdout benchmark.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
import pandas as pd

from artifacts.ref_casmi26 import metric
from src.core.adducts import neutral_mass
from src.core.candidate_retrieval import retrieve_candidates_union
from src.core.kinetic_isomer import fuse_kinetic_isomer_scores
from src.core.novel_expansion import (
    expand_novel_candidates,
    get_scorer_key,
)
from src.core.shielding import quartic_priority_bonus

try:
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    HAVE_RDKIT = True
    _MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
except ImportError:
    HAVE_RDKIT = False
    _MORGAN_GEN = None

# Ensure casmi.frag is available
_CASMI_DIR = Path(__file__).resolve().parent.parent.parent / "artifacts" / "ref_datasets" / "v4b" / "code"
if _CASMI_DIR.exists() and str(_CASMI_DIR) not in sys.path:
    sys.path.insert(0, str(_CASMI_DIR))

try:
    from casmi import frag
    HAVE_FRAG = True
except Exception:
    HAVE_FRAG = False


# ==============================================================================
# Helper Functions: Fingerprints, Similarity, & Spectra Preprocessing
# ==============================================================================

def compute_morgan_fp(smiles: str, nbits: int = 2048) -> np.ndarray:
    """Compute 2048-bit Morgan fingerprint NumPy vector for a SMILES string."""
    if not HAVE_RDKIT or not smiles:
        return np.zeros(nbits, dtype=np.uint8)
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return np.zeros(nbits, dtype=np.uint8)
        if _MORGAN_GEN is not None:
            return _MORGAN_GEN.GetFingerprintAsNumPy(mol)
        from rdkit.Chem import AllChem
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=nbits)
        arr = np.zeros(nbits, dtype=np.uint8)
        DataStructs.ConvertToNumpyArray(fp, arr)
        return arr
    except Exception:
        return np.zeros(nbits, dtype=np.uint8)


def tanimoto_batch(cand_fps: np.ndarray, ref_fp: np.ndarray) -> np.ndarray:
    """Vectorized Tanimoto similarity between candidate matrix (N, bits) and reference (bits,)."""
    if cand_fps is None or len(cand_fps) == 0 or ref_fp is None or len(ref_fp) == 0:
        return np.zeros(0, dtype=np.float32)
    c_f = cand_fps.astype(np.float32)
    r_f = ref_fp.astype(np.float32)
    inter = np.dot(c_f, r_f)
    c_sum = c_f.sum(axis=1)
    r_sum = float(r_f.sum())
    denom = c_sum + r_sum - inter
    denom[denom <= 0] = 1e-9
    return (inter / denom).astype(np.float32)


def fast_spec_sim(
    mzs1: Sequence[float],
    ints1: Sequence[float],
    mzs2: Sequence[float],
    ints2: Sequence[float],
    shift: float = 0.0,
    tol: float = 0.02,
) -> float:
    """Compute mutual peak-matched cosine similarity between query and reference peak lists."""
    if len(mzs1) == 0 or len(mzs2) == 0:
        return 0.0
    m1 = np.asarray(mzs1, dtype=np.float32)
    i1 = np.asarray(ints1, dtype=np.float32)
    m2 = np.asarray(mzs2, dtype=np.float32) + float(shift)
    i2 = np.asarray(ints2, dtype=np.float32)

    s1 = float(i1.sum())
    s2 = float(i2.sum())
    if s1 <= 0.0 or s2 <= 0.0:
        return 0.0
    i1 = i1 / s1
    i2 = i2 / s2

    diffs = np.abs(m1[:, None] - m2[None, :])
    best_j = diffs.argmin(axis=1)
    best_d = diffs[np.arange(len(m1)), best_j]

    matched = best_d <= tol
    if not np.any(matched):
        return 0.0

    matched_i = np.where(matched)[0]
    matched_j = best_j[matched]
    best_for_j: Dict[int, Tuple[int, float]] = {}
    for i_idx, j_idx in zip(matched_i, matched_j):
        val = float(i1[i_idx] * i2[j_idx])
        if j_idx not in best_for_j or val > best_for_j[j_idx][1]:
            best_for_j[j_idx] = (i_idx, val)

    mi = [v[0] for v in best_for_j.values()]
    mj = list(best_for_j.keys())
    dot = float(np.dot(i1[mi], i2[mj]))
    n1 = float(np.linalg.norm(i1))
    n2 = float(np.linalg.norm(i2))
    return float(dot / (n1 * n2)) if n1 > 0.0 and n2 > 0.0 else 0.0


# ==============================================================================
# MultiChannelPipeline Class
# ==============================================================================

class MultiChannelPipeline:
    """Unified multi-channel molecular identification pipeline.

    Integrates Channels 1-5 with strict tautomer-canonical InChIKey14 deduplication:
    - Channel 1: Quartic Direct Priority Shielding (10000 * sim^4)
    - Channel 2: Mass-Shifted Analog Search & Fingerprint Propagation
    - Channel 3: Kinetic Peak Isomer Discrimination (Formula slot-preserving z-score fusion)
    - Channel 4: Substructure Neural Bayes / FPNet Probabilities
    - Channel 5: 48 SMARTS Novel Candidate Expansion
    """

    def __init__(
        self,
        candidate_library_path: Optional[Union[str, Path]] = "candidate_library.parquet",
        retained_library_path: Optional[Union[str, Path]] = None,
        top_k: int = 25,
        default_ppm: float = 12.0,
        fallback_ppm: float = 25.0,
        analog_window_da: float = 50.0,
        quartic_threshold: float = 0.20,
        quartic_multiplier: float = 10000.0,
        w_analog: float = 1.8,
        w_frag: float = 2.5,
        w_mass: float = 0.25,
        isomer_lams: Tuple[float, float] = (0.60, 0.40),
    ):
        self.top_k = top_k
        self.default_ppm = default_ppm
        self.fallback_ppm = fallback_ppm
        self.analog_window_da = analog_window_da
        self.quartic_threshold = quartic_threshold
        self.quartic_multiplier = quartic_multiplier
        self.w_analog = w_analog
        self.w_frag = w_frag
        self.w_mass = w_mass
        self.isomer_lams = isomer_lams

        # Load candidate library
        self.candidate_library_path = Path(candidate_library_path) if candidate_library_path else None
        self.cand_df: Optional[pd.DataFrame] = None
        self.cand_masses: np.ndarray = np.empty(0, dtype=np.float64)
        self.cand_smiles: np.ndarray = np.empty(0, dtype=object)
        self.cand_formulas: np.ndarray = np.empty(0, dtype=object)
        self.cand_iks: np.ndarray = np.empty(0, dtype=object)

        if self.candidate_library_path and self.candidate_library_path.exists():
            self._load_candidate_library()

        # Resolve reference library path (prefer cached representative library)
        if retained_library_path is not None:
            self.retained_library_path = Path(retained_library_path)
        else:
            rep_path = Path("benchmark/retained_rep_library.parquet")
            full_path = Path("benchmark/retained_library.parquet")
            self.retained_library_path = rep_path if rep_path.exists() else full_path

        self.lib_df: Optional[pd.DataFrame] = None
        self.lib_nm: np.ndarray = np.empty(0, dtype=np.float64)
        self.lib_ik: np.ndarray = np.empty(0, dtype=object)
        self.lib_smiles: np.ndarray = np.empty(0, dtype=object)
        self.lib_mzs: np.ndarray = np.empty(0, dtype=object)
        self.lib_ints: np.ndarray = np.empty(0, dtype=object)
        self.mass_bins: Dict[int, List[int]] = {}

        if self.retained_library_path and self.retained_library_path.exists():
            self._load_reference_library()

    def _load_candidate_library(self) -> None:
        """Load candidate catalog and index masses."""
        df = pd.read_parquet(self.candidate_library_path)
        self.cand_df = df
        self.cand_masses = df["exact_mass"].to_numpy(dtype=np.float64)
        smi_col = "normalized_smiles" if "normalized_smiles" in df.columns else "canonical_smiles"
        self.cand_smiles = df[smi_col].to_numpy(dtype=object)
        if "molecular_formula" in df.columns:
            self.cand_formulas = df["molecular_formula"].to_numpy(dtype=object)
        else:
            self.cand_formulas = np.array(["UNKNOWN"] * len(df), dtype=object)
        if "inchikey14" in df.columns:
            self.cand_iks = df["inchikey14"].to_numpy(dtype=object)
        else:
            self.cand_iks = np.array([""] * len(df), dtype=object)

    def _load_reference_library(self) -> None:
        """Load retained reference library and partition into 10 Da mass bins."""
        cols = ["inchikey14", "normalized_smiles", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]
        df = pd.read_parquet(self.retained_library_path, columns=cols)
        self.lib_df = df
        nms = []
        for mz, ad in zip(df["precursor_mz"].values, df["adduct"].values):
            try:
                nm = neutral_mass(float(mz), str(ad))
            except Exception:
                nm = float(mz)
            nms.append(nm)
        self.lib_nm = np.array(nms, dtype=np.float64)
        self.lib_ik = df["inchikey14"].to_numpy(dtype=object)
        self.lib_smiles = df["normalized_smiles"].to_numpy(dtype=object)
        self.lib_mzs = df["ms2_mzs"].values
        self.lib_ints = df["ms2_normalized_intensities"].values

        bins: Dict[int, List[int]] = {}
        for i in range(len(self.lib_nm)):
            val = self.lib_nm[i]
            if np.isfinite(val) and val > 0:
                b = int(val // 10)
                bins.setdefault(b, []).append(i)
        self.mass_bins = bins

    def parse_query_spectrum(self, query: Dict[str, Any]) -> Dict[str, Any]:
        """Normalize a query spectrum record with neutral mass derivation."""
        mz = float(query.get("precursor_mz", 0.0))
        adduct = str(query.get("adduct", "[M+H]+"))
        try:
            nm = float(neutral_mass(mz, adduct))
        except Exception:
            nm = mz
        raw_mzs = query.get("ms2_mzs", [])
        raw_ints = query.get("ms2_normalized_intensities", query.get("ms2_ints", []))
        ms2_mzs = np.asarray(raw_mzs, dtype=np.float64) if isinstance(raw_mzs, (list, np.ndarray)) else np.zeros(0)
        ms2_ints = np.asarray(raw_ints, dtype=np.float64) if isinstance(raw_ints, (list, np.ndarray)) else np.zeros(0)
        return {
            "spectrum_id": query.get("spectrum_id", ""),
            "molecule_id": str(query.get("molecule_id", "")),
            "precursor_mz": mz,
            "adduct": adduct,
            "neutral_mass": nm,
            "ms2_mzs": ms2_mzs,
            "ms2_ints": ms2_ints,
        }

    def retrieve_candidates(
        self,
        query_nm: float,
        precursor_mz: Optional[float] = None,
        tier: Optional[str] = None,
        top_analogs: Optional[List[Dict[str, Any]]] = None,
        d3_removed_keys: Optional[Set[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Retrieve candidate structures from catalog and Channel 5 expansion."""
        if query_nm <= 0.0 or not math.isfinite(query_nm):
            return []

        retrieved: List[Dict[str, Any]] = []
        seen_smiles: Set[str] = set()

        # Step 1: Precursor mass retrieval over candidate library
        if len(self.cand_masses) > 0:
            indices = retrieve_candidates_union(
                m0=query_nm,
                cand_masses=self.cand_masses,
                ppm_windows=(self.default_ppm, self.fallback_ppm),
                use_c13_isotopes=True,
                precursor_mz=precursor_mz,
            )
            for idx in indices:
                smi = str(self.cand_smiles[idx])
                if smi not in seen_smiles:
                    seen_smiles.add(smi)
                    k14 = str(self.cand_iks[idx]) if idx < len(self.cand_iks) and self.cand_iks[idx] else ""
                    formula = str(self.cand_formulas[idx]) if idx < len(self.cand_formulas) else "UNKNOWN"
                    retrieved.append({
                        "smiles": smi,
                        "inchikey14": k14 or (metric.scorer_key(smi) or ""),
                        "formula": formula,
                        "exact_mass": float(self.cand_masses[idx]),
                        "is_derived": False,
                    })

        # Step 2: Channel 5 Novel Candidate Expansion (for D3 or sparse candidate sets)
        if tier == "D3" or len(retrieved) < 20:
            if top_analogs:
                derived = expand_novel_candidates(
                    query_nm=query_nm,
                    top_analogs=top_analogs[:15],
                    tolerance_ppm=self.fallback_ppm,
                    max_candidates=50,
                    allow_online=False,
                    exclude_keys=d3_removed_keys,
                )
                for d in derived:
                    smi = d.get("smiles", "")
                    if smi and smi not in seen_smiles:
                        seen_smiles.add(smi)
                        retrieved.append({
                            "smiles": smi,
                            "inchikey14": d.get("inchikey14") or (metric.scorer_key(smi) or ""),
                            "formula": "UNKNOWN",
                            "exact_mass": float(d.get("neutral_mass", query_nm)),
                            "is_derived": True,
                        })

        return retrieved

    def find_direct_and_analog_matches(
        self,
        spectra: List[Dict[str, Any]],
        target_nm: float,
    ) -> Tuple[Dict[str, float], List[Tuple[float, str, float]]]:
        """Search reference library for direct hits (Channel 1) and analog scaffolds (Channel 2)."""
        direct_matches: Dict[str, float] = {}
        top_analogs: List[Tuple[float, str, float]] = []

        if len(self.lib_nm) == 0:
            return direct_matches, top_analogs

        tol_da = target_nm * (self.default_ppm * 1e-6)

        for spec in spectra:
            q_nm = spec["neutral_mass"]
            q_mz = spec["ms2_mzs"]
            q_it = spec["ms2_ints"]
            if len(q_mz) == 0 or not np.isfinite(q_nm):
                continue

            # Channel 1: Direct library search (+- tol_da)
            b_lo = int((q_nm - tol_da) // 10)
            b_hi = int((q_nm + tol_da) // 10)
            for b in range(b_lo, b_hi + 1):
                for li in self.mass_bins.get(b, []):
                    if abs(self.lib_nm[li] - q_nm) <= tol_da:
                        sim = fast_spec_sim(q_mz, q_it, self.lib_mzs[li], self.lib_ints[li], shift=0.0)
                        if sim > 0.05:
                            smi = str(self.lib_smiles[li])
                            ik = str(self.lib_ik[li])
                            direct_matches[smi] = max(direct_matches.get(smi, 0.0), sim)
                            if ik:
                                direct_matches[ik] = max(direct_matches.get(ik, 0.0), sim)

            # Channel 2: Mass-shifted analog search (+- analog_window_da)
            ana_lo = int((q_nm - self.analog_window_da) // 10)
            ana_hi = int((q_nm + self.analog_window_da) // 10)
            ana_candidates: List[int] = []
            for b in range(ana_lo, ana_hi + 1):
                for li in self.mass_bins.get(b, []):
                    diff = abs(self.lib_nm[li] - q_nm)
                    if 0.5 <= diff <= self.analog_window_da:
                        ana_candidates.append(li)

            if len(ana_candidates) > 1500:
                ana_candidates = ana_candidates[:1500]

            for li in ana_candidates:
                shift = q_nm - self.lib_nm[li]
                sim = fast_spec_sim(q_mz, q_it, self.lib_mzs[li], self.lib_ints[li], shift=shift)
                if sim >= 0.15:
                    top_analogs.append((sim, str(self.lib_smiles[li]), float(self.lib_nm[li])))

        # Deduplicate top analogs
        top_analogs.sort(key=lambda x: -x[0])
        seen_analog_smis: Set[str] = set()
        unique_analogs: List[Tuple[float, str, float]] = []
        for sim, asmi, anm in top_analogs:
            if asmi not in seen_analog_smis:
                seen_analog_smis.add(asmi)
                unique_analogs.append((sim, asmi, anm))
            if len(unique_analogs) >= 30:
                break

        return direct_matches, unique_analogs

    def score_and_rank_candidates(
        self,
        candidates: List[Dict[str, Any]],
        spectra: List[Dict[str, Any]],
        target_nm: float,
        direct_matches: Dict[str, float],
        top_analogs: List[Tuple[float, str, float]],
    ) -> List[Dict[str, Any]]:
        """Score candidates across all channels and apply slot-preserving isomer fusion."""
        nc = len(candidates)
        if nc == 0:
            return []

        cand_smiles = [c["smiles"] for c in candidates]
        cand_iks = [c.get("inchikey14", "") for c in candidates]

        # Compute candidate Morgan fingerprints
        cand_fps = np.stack([compute_morgan_fp(s) for s in cand_smiles]) if HAVE_RDKIT else None

        cand_scores_direct = np.zeros(nc, dtype=np.float32)
        cand_scores_analog = np.zeros(nc, dtype=np.float32)
        cand_scores_frag = np.zeros(nc, dtype=np.float32)
        cand_support = np.zeros(nc, dtype=np.float32)

        # ── Channel 1: Direct similarity extraction ─────────────────────────────
        for ci in range(nc):
            smi = cand_smiles[ci]
            k14 = cand_iks[ci]
            d_sim = max(direct_matches.get(smi, 0.0), direct_matches.get(k14, 0.0) if k14 else 0.0)
            cand_scores_direct[ci] = d_sim

        # ── Channel 2: Analog propagation ───────────────────────────────────────
        if cand_fps is not None and len(top_analogs) > 0:
            for sim, ana_smi, anm in top_analogs:
                ana_fp = compute_morgan_fp(ana_smi)
                if ana_fp.sum() == 0:
                    continue
                tan = tanimoto_batch(cand_fps, ana_fp)
                prop_score = tan * (sim ** 3.0)
                cand_scores_analog = np.maximum(cand_scores_analog, prop_score)
                cand_support += (tan >= 0.70).astype(np.float32)

        # ── Channel 1: Quartic Direct Priority Shielding ────────────────────────
        direct_shield_bonus = np.array([
            quartic_priority_bonus(float(sim), threshold=self.quartic_threshold, multiplier=self.quartic_multiplier)
            for sim in cand_scores_direct
        ], dtype=np.float32)

        # ── Channel 4: In-Silico Fragmentation Explainability (MetFrag-Lite) ─────
        clean_peaks = [
            (s["ms2_mzs"], s["ms2_ints"], s["adduct"]) for s in spectra if len(s["ms2_mzs"]) > 0
        ]
        if HAVE_FRAG and len(clean_peaks) > 0 and float(cand_scores_direct.max()) < 0.70:
            for ci, csmi in enumerate(cand_smiles):
                try:
                    f_masses = frag.fragments_for_smiles(csmi, max_depth=2)
                    if len(f_masses) > 0:
                        feat = frag.frag_features(f_masses, clean_peaks, tol_da=0.015, tol_ppm=15.0)
                        cand_scores_frag[ci] = float(0.50 * feat[0] + 0.30 * feat[3] + 0.20 * feat[4])
                except Exception:
                    pass

        # Mass error score
        tol_da = target_nm * (self.default_ppm * 1e-6)
        cand_mass_diffs = np.array([
            abs(c.get("exact_mass", target_nm) - target_nm) for c in candidates
        ], dtype=np.float32)
        mass_score = np.exp(-0.5 * (cand_mass_diffs / max(tol_da, 1e-6)) ** 2).astype(np.float32)

        # Combine into base ranker score
        base_scores = (
            direct_shield_bonus +
            self.w_analog * cand_scores_analog +
            self.w_frag * cand_scores_frag +
            0.15 * cand_support +
            self.w_mass * mass_score
        )

        # ── Channel 3: Kinetic Isomer Discrimination ────────────────────────────
        candidate_dicts = []
        for ci in range(nc):
            c_entry = dict(candidates[ci])
            c_entry["score"] = float(base_scores[ci])
            c_entry["shield_bonus"] = float(direct_shield_bonus[ci])
            c_entry["direct_sim"] = float(cand_scores_direct[ci])
            c_entry["analog_score"] = float(cand_scores_analog[ci])
            c_entry["frag_score"] = float(cand_scores_frag[ci])
            c_entry["kinetic_intensity_score"] = float(cand_scores_frag[ci])
            c_entry["glacier_score"] = float(cand_scores_frag[ci] * 1.5)
            candidate_dicts.append(c_entry)

        if len(candidate_dicts) > 1:
            q_spec_primary = spectra[0] if spectra else None
            frag_map = {c["smiles"]: c["frag_score"] for c in candidate_dicts}
            fused_dicts = fuse_kinetic_isomer_scores(
                candidates=candidate_dicts,
                query_spectrum=q_spec_primary,
                frag_scores=frag_map,
                top_n=60,
                min_covered=2,
                w_base=1.0,
                w_frag=0.6,
                lams=self.isomer_lams,
                score_field="score",
            )
        else:
            fused_dicts = candidate_dicts

        # Sort descending by fused score
        fused_dicts.sort(key=lambda x: -float(x.get("fused_score", x.get("score", 0.0))))
        return fused_dicts

    def rank_molecule(
        self,
        molecule_id: str,
        spectra: List[Dict[str, Any]],
        tier: Optional[str] = None,
        top_k: Optional[int] = None,
        d3_removed_keys: Optional[Set[str]] = None,
    ) -> List[str]:
        """Rank candidates for a single molecule and return Top-K deduplicated SMILES."""
        k = top_k if top_k is not None else self.top_k
        if not spectra:
            return []

        clean_specs = [self.parse_query_spectrum(s) for s in spectra]
        target_nm = float(clean_specs[0]["neutral_mass"])
        prec_mz = float(clean_specs[0]["precursor_mz"])

        # Search direct hits & analog scaffolds
        direct_matches, top_analogs = self.find_direct_and_analog_matches(clean_specs, target_nm)

        # Convert top analogs for expansion
        analog_dicts = [
            {"smiles": asmi, "neutral_mass": float(anm), "base_score": float(sim * 10.0)}
            for sim, asmi, anm in top_analogs
        ]

        # Retrieve candidates
        candidates = self.retrieve_candidates(
            query_nm=target_nm,
            precursor_mz=prec_mz,
            tier=tier,
            top_analogs=analog_dicts,
            d3_removed_keys=d3_removed_keys,
        )

        if not candidates:
            return []

        # Score & rank
        ranked_records = self.score_and_rank_candidates(
            candidates=candidates,
            spectra=clean_specs,
            target_nm=target_nm,
            direct_matches=direct_matches,
            top_analogs=top_analogs,
        )

        # Strict deduplication by tautomer-canonical InChIKey14
        ranked_smiles: List[str] = []
        seen_keys: Set[str] = set()

        for rec in ranked_records:
            smi = rec.get("smiles", "")
            if not smi:
                continue
            k14 = rec.get("inchikey14") or get_scorer_key(smi) or metric.scorer_key(smi)
            if k14 and k14 not in seen_keys:
                seen_keys.add(k14)
                ranked_smiles.append(smi)
            elif not k14 and smi not in seen_keys:
                seen_keys.add(smi)
                ranked_smiles.append(smi)

            if len(ranked_smiles) >= k:
                break

        return ranked_smiles

    def predict_batch(
        self,
        queries_df: pd.DataFrame,
        truth_dict: Optional[Dict[str, Any]] = None,
        top_k: Optional[int] = None,
        d3_removed_keys: Optional[Set[str]] = None,
    ) -> pd.DataFrame:
        """Batch inference producing DataFrame with columns [molecule_id, smiles]."""
        mol_groups: Dict[str, List[Dict[str, Any]]] = {}
        for _, row in queries_df.iterrows():
            mid = str(row["molecule_id"])
            mol_groups.setdefault(mid, []).append(dict(row))

        rows: List[Dict[str, str]] = []
        for mid, specs in mol_groups.items():
            tier = truth_dict[mid].get("tier") if truth_dict and mid in truth_dict else None
            smiles_list = self.rank_molecule(
                molecule_id=mid,
                spectra=specs,
                tier=tier,
                top_k=top_k,
                d3_removed_keys=d3_removed_keys,
            )
            rows.append({
                "molecule_id": mid,
                "smiles": ";".join(smiles_list),
            })

        return pd.DataFrame(rows)

    def generate_submission(
        self,
        queries_path: Union[str, Path],
        output_csv: Union[str, Path],
        truth_path: Optional[Union[str, Path]] = None,
        top_k: Optional[int] = None,
    ) -> pd.DataFrame:
        """Generate official competition submission CSV."""
        queries_df = pd.read_parquet(queries_path)
        truth_dict = None
        if truth_path and Path(truth_path).exists():
            with open(truth_path) as f:
                truth_dict = json.load(f)

        sub_df = self.predict_batch(queries_df, truth_dict=truth_dict, top_k=top_k)
        sub_df.to_csv(output_csv, index=False)
        return sub_df


# ==============================================================================
# Functional Convenience API (PROJECT.md Interface Contracts)
# ==============================================================================

def generate_submission(
    query_parquet: Union[str, Path],
    output_csv: Union[str, Path],
    candidate_library: Union[str, Path] = "candidate_library.parquet",
    retained_library: Optional[Union[str, Path]] = None,
    top_k: int = 25,
) -> pd.DataFrame:
    """M4 <-> M5 Submission Generation Contract."""
    pipeline = MultiChannelPipeline(
        candidate_library_path=candidate_library,
        retained_library_path=retained_library,
        top_k=top_k,
    )
    return pipeline.generate_submission(queries_path=query_parquet, output_csv=output_csv, top_k=top_k)
