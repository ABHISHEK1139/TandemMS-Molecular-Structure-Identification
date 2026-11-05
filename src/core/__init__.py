"""Core shared utilities for the CASMI26 pipeline.

This subpackage contains modules used by ALL stages:
- config: paths, physical constants, binning grid
- adducts: neutral mass computation from adduct strings
- preprocessing: spectral filtering and VariantConfig
- evaluation: MRR@25 and ranking metrics
- data_loader: parquet I/O and streaming
- split: molecule-level train/val splits
"""

from src.core.config import (
    ARTIFACTS_DIR,
    BASELINE_DIR,
    DATA_DIR,
    ROOT_DIR,
    STAGE01_RESULTS_PATH,
    STAGE01_SUBMISSION_PATH,
    TEST_PATH,
    TRAIN_PATH,
)
from src.core.kinetic_isomer import (
    compute_group_z_scores,
    compute_sample_z_scores,
    extract_formula_groups,
    filter_ice_candidates,
    fuse_kinetic_isomer_scores,
    ice_candidates,
    rerank_multi,
    rerank_multi_isomers,
    rerank_same_formula_multi,
    select_isomer_prediction_candidates,
    z_score_sample,
)
from src.core.shielding import (
    apply_quartic_shielding,
    apply_quartic_shielding_dict,
    compute_quartic_bonus,
    quartic_priority_bonus,
)

__all__ = [
    "ARTIFACTS_DIR",
    "BASELINE_DIR",
    "DATA_DIR",
    "ROOT_DIR",
    "STAGE01_RESULTS_PATH",
    "STAGE01_SUBMISSION_PATH",
    "TEST_PATH",
    "TRAIN_PATH",
    "apply_quartic_shielding",
    "apply_quartic_shielding_dict",
    "compute_group_z_scores",
    "compute_quartic_bonus",
    "compute_sample_z_scores",
    "extract_formula_groups",
    "filter_ice_candidates",
    "fuse_kinetic_isomer_scores",
    "ice_candidates",
    "quartic_priority_bonus",
    "rerank_multi",
    "rerank_multi_isomers",
    "rerank_same_formula_multi",
    "select_isomer_prediction_candidates",
    "z_score_sample",
]
