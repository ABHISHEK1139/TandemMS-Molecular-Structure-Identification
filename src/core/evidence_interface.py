"""CandidateEvidence: Standardized Common Feature Interface for CASMI 2026.

Encapsulates all multi-channel evidence channels for a candidate molecule:
- Identity & Mass physics
- Direct spectral matching
- MS2Query-style analog consensus
- FPNet structural likelihoods
- Fragmentation & neutral loss coherence
- Spectral foundation models (Spec2Vec, MS2DeepScore, DreaMS)
- Chemistry & ontology constraints (CANOPUS class compatibility)
- Query-spectral networking (NAP-style propagation)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
import numpy as np


@dataclass
class IdentityEvidence:
    inchikey14: str = ""
    canonical_smiles: str = ""
    molecular_formula: str = ""
    exact_mass: float = 0.0
    source_database: str = ""


@dataclass
class MassPhysicsEvidence:
    ppm_error: float = 0.0
    da_error: float = 0.0
    mass_rank: int = 1
    formula_fit: float = 1.0


@dataclass
class DirectSpectralEvidence:
    cosine: float = 0.0
    modified_cosine: float = 0.0
    entropy_similarity: float = 0.0
    matched_peaks: int = 0
    direct_rank: int = 1
    direct_margin: float = 0.0  # diff from query max direct sim


@dataclass
class AnalogConsensusEvidence:
    best_score: float = 0.0
    top5_mean: float = 0.0
    top10_mean: float = 0.0
    top20_mean: float = 0.0
    analog_variance: float = 0.0
    analog_margin: float = 0.0  # diff from query max analog score
    supporting_analog_count: int = 0
    neighbor_chemical_consensus: float = 0.0


@dataclass
class FPNetStructuralEvidence:
    raw_dot_product: float = 0.0
    z_score: float = 0.0
    clipped_z: float = 0.0
    pool_rank: int = 1
    norm_rank: float = 0.0
    uncertainty: float = 0.0  # ensemble std across models


@dataclass
class FragmentationCoherenceEvidence:
    explained_intensity: float = 0.0
    explained_peak_count: int = 0
    median_fragment_error: float = 0.0
    neutral_loss_consistency: float = 0.0
    fragment_formula_consistency: float = 0.0
    fragmentation_tree_score: float = 0.0
    z_score_frag: float = 0.0


@dataclass
class SpectralFoundationEvidence:
    spec2vec_similarity: float = 0.0
    ms2deepscore_similarity: float = 0.0
    dreams_cosine_similarity: float = 0.0
    representation_disagreement: float = 0.0


@dataclass
class ChemistryOntologyEvidence:
    class_compatibility: float = 0.0  # P(class | MS2) * is_class(candidate)
    formula_compatibility: float = 1.0
    substructure_compatibility: float = 0.0


@dataclass
class QueryNetworkEvidence:
    neighbor_support: float = 0.0  # aggregated support from spectral network neighbors
    candidate_vote_fraction: float = 0.0
    family_consensus: float = 0.0


@dataclass
class CandidateEvidence:
    """Master Evidence Container for a single candidate evaluated for a query."""
    identity: IdentityEvidence = field(default_factory=IdentityEvidence)
    mass: MassPhysicsEvidence = field(default_factory=MassPhysicsEvidence)
    direct: DirectSpectralEvidence = field(default_factory=DirectSpectralEvidence)
    analog: AnalogConsensusEvidence = field(default_factory=AnalogConsensusEvidence)
    fpnet: FPNetStructuralEvidence = field(default_factory=FPNetStructuralEvidence)
    fragmentation: FragmentationCoherenceEvidence = field(default_factory=FragmentationCoherenceEvidence)
    foundation: SpectralFoundationEvidence = field(default_factory=SpectralFoundationEvidence)
    chemistry: ChemistryOntologyEvidence = field(default_factory=ChemistryOntologyEvidence)
    network: QueryNetworkEvidence = field(default_factory=QueryNetworkEvidence)

    def to_feature_vector(self, schema_version: str = "v24_25feat") -> np.ndarray:
        """Exports the standardized evidence object into an exact GBDT feature vector."""
        if schema_version == "v24_25feat":
            # Exact 25 features matching V24 production model:
            # 5 Direct + 9 Analog + 1 Scale + 6 FPNet + 4 Frag
            return np.array([
                # Direct (5)
                self.direct.entropy_similarity,
                1.0 / max(self.direct.direct_rank, 1),
                self.direct.entropy_similarity - self.direct.direct_margin,  # lv_max
                self.direct.direct_margin,
                1.0 if self.direct.entropy_similarity > 0.0 else 0.0,
                # Analog (9)
                self.analog.best_score,
                1.0,  # placeholder for rank norm
                self.analog.best_score - self.analog.analog_margin,  # ap_max
                self.analog.analog_margin,
                self.analog.top5_mean,
                self.analog.neighbor_chemical_consensus,
                self.analog.top10_mean,
                self.analog.top20_mean,
                self.analog.best_score,
                # Scale (1)
                0.0,  # log(n_cands) supplied at pool level
                # FPNet (6)
                self.fpnet.raw_dot_product,
                self.fpnet.norm_rank,
                0.0,  # z_raw - max
                self.fpnet.z_score,
                float(self.fpnet.pool_rank),
                1.0 if self.fpnet.pool_rank == 1 else 0.0,
                # Frag (4)
                self.fragmentation.explained_intensity,
                1.0,  # frag rank norm
                0.0,  # frag diff max
                self.fragmentation.z_score_frag,
            ], dtype=np.float32)
        elif schema_version == "frontier_full":
            # Complete 40-feature representation including all literature channels
            return np.array([
                # Mass physics
                self.mass.ppm_error,
                float(self.mass.mass_rank),
                self.mass.formula_fit,
                # Direct
                self.direct.entropy_similarity,
                self.direct.modified_cosine,
                float(self.direct.matched_peaks),
                float(self.direct.direct_rank),
                self.direct.direct_margin,
                # Analog Consensus
                self.analog.best_score,
                self.analog.top5_mean,
                self.analog.top10_mean,
                self.analog.top20_mean,
                self.analog.analog_variance,
                self.analog.analog_margin,
                float(self.analog.supporting_analog_count),
                self.analog.neighbor_chemical_consensus,
                # FPNet
                self.fpnet.raw_dot_product,
                self.fpnet.z_score,
                self.fpnet.clipped_z,
                float(self.fpnet.pool_rank),
                self.fpnet.uncertainty,
                # Fragmentation Coherence
                self.fragmentation.explained_intensity,
                float(self.fragmentation.explained_peak_count),
                self.fragmentation.median_fragment_error,
                self.fragmentation.neutral_loss_consistency,
                self.fragmentation.fragment_formula_consistency,
                self.fragmentation.fragmentation_tree_score,
                # Spectral Foundation Models
                self.foundation.spec2vec_similarity,
                self.foundation.ms2deepscore_similarity,
                self.foundation.dreams_cosine_similarity,
                self.foundation.representation_disagreement,
                # Chemistry & Ontology
                self.chemistry.class_compatibility,
                self.chemistry.formula_compatibility,
                self.chemistry.substructure_compatibility,
                # Query Network
                self.network.neighbor_support,
                self.network.candidate_vote_fraction,
                self.network.family_consensus,
            ], dtype=np.float32)
        else:
            raise ValueError(f"Unknown schema version: {schema_version}")
