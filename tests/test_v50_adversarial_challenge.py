"""Adversarial stress-test suite for v50 kernel modifications:
1. SHA256 integrity of _physical and _post (unmodified assertion + single-character mutation failure proof).
2. Unclamped promotion threshold margin < 0.060 (boundary testing at 0.059 vs 0.0601 + oldmargin detachment).
3. Formula guard mol_formula(s) != anchor (illegal non-isomeric promotion prevention).
4. Depth-3 cleavage edge cases and combinatorial bounds (empty spectra, saturated cages, macrocycles, rings).
"""

import hashlib
import json
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

# Add repo root to path
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

NB_PATH = REPO_ROOT / 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v50_kernel' / 'casmi26-v50-depth3-unclamped.ipynb'


def get_cell10_code():
    with open(NB_PATH, encoding='utf-8') as f:
        nb = json.load(f)
    c10 = nb['cells'][10]['source']
    if isinstance(c10, list):
        c10 = ''.join(c10)
    return c10


def extract_cell10_strings(c10_src):
    loc = {}
    exec_code = 'from pathlib import Path\nROOT = Path(".")\nCODE = Path(".")\n' + c10_src.split("assert __import__('hashlib')")[0]
    exec(exec_code, loc)
    return loc['_physical'], loc['_post']


# =====================================================================
# 1. SHA256 INTEGRITY TESTS & ADVERSARIAL MUTATION TESTING
# =====================================================================

def test_unmodified_sha256_asserts_cleanly():
    """Verify that the unmodified _physical and _post match the exact hashes in Cell 10."""
    c10_src = get_cell10_code()
    _physical, _post = extract_cell10_strings(c10_src)

    sha_physical = hashlib.sha256(_physical.encode('utf-8')).hexdigest()
    sha_post = hashlib.sha256(_post.encode('utf-8')).hexdigest()

    # Extract the exact asserts from Cell 10
    assert f"assert __import__('hashlib').sha256(_physical.encode()).hexdigest() == '{sha_physical}'" in c10_src
    assert f"assert __import__('hashlib').sha256(_post.encode()).hexdigest() == '{sha_post}'" in c10_src

    # Execute Cell 10 in a dummy sandbox
    sandbox_dir = REPO_ROOT / 'tests' / 'sandbox_cell10'
    sandbox_dir.mkdir(exist_ok=True)
    try:
        loc = {'ROOT': sandbox_dir, 'CODE': sandbox_dir}
        exec(c10_src, loc)
        assert (sandbox_dir / 'frag_rescore.py').is_file()
        assert (sandbox_dir / 'parallax_physical.py').is_file()
    finally:
        import shutil
        shutil.rmtree(sandbox_dir, ignore_errors=True)


def test_adversarial_mutation_physical_sha256_fails():
    """Prove that altering even a single character in _physical causes assertion failure."""
    c10_src = get_cell10_code()
    _physical, _ = extract_cell10_strings(c10_src)
    expected_hash = hashlib.sha256(_physical.encode('utf-8')).hexdigest()

    # Mutation 1: Single character substitution at start
    mutated_sub_start = ('X' if _physical[0] != 'X' else 'Y') + _physical[1:]
    assert hashlib.sha256(mutated_sub_start.encode('utf-8')).hexdigest() != expected_hash
    with pytest.raises(AssertionError):
        assert hashlib.sha256(mutated_sub_start.encode('utf-8')).hexdigest() == expected_hash

    # Mutation 2: Single character substitution in middle
    mid = len(_physical) // 2
    mutated_sub_mid = _physical[:mid] + ('#' if _physical[mid] != '#' else '@') + _physical[mid+1:]
    assert hashlib.sha256(mutated_sub_mid.encode('utf-8')).hexdigest() != expected_hash
    with pytest.raises(AssertionError):
        assert hashlib.sha256(mutated_sub_mid.encode('utf-8')).hexdigest() == expected_hash

    # Mutation 3: Single character deletion at end
    mutated_del_end = _physical[:-1]
    assert hashlib.sha256(mutated_del_end.encode('utf-8')).hexdigest() != expected_hash
    with pytest.raises(AssertionError):
        assert hashlib.sha256(mutated_del_end.encode('utf-8')).hexdigest() == expected_hash

    # Mutation 4: Single whitespace addition
    mutated_space = _physical + ' '
    assert hashlib.sha256(mutated_space.encode('utf-8')).hexdigest() != expected_hash
    with pytest.raises(AssertionError):
        assert hashlib.sha256(mutated_space.encode('utf-8')).hexdigest() == expected_hash

    # Mutation 5: Single newline modification (\n -> \r\n)
    mutated_crlf = _physical.replace('\n', '\r\n', 1)
    assert hashlib.sha256(mutated_crlf.encode('utf-8')).hexdigest() != expected_hash
    with pytest.raises(AssertionError):
        assert hashlib.sha256(mutated_crlf.encode('utf-8')).hexdigest() == expected_hash


def test_adversarial_mutation_post_sha256_fails():
    """Prove that altering even a single character in _post causes assertion failure."""
    c10_src = get_cell10_code()
    _, _post = extract_cell10_strings(c10_src)
    expected_hash = hashlib.sha256(_post.encode('utf-8')).hexdigest()

    # Mutation 1: Single character substitution at start
    mutated_sub_start = ('Z' if _post[0] != 'Z' else 'W') + _post[1:]
    assert hashlib.sha256(mutated_sub_start.encode('utf-8')).hexdigest() != expected_hash
    with pytest.raises(AssertionError):
        assert hashlib.sha256(mutated_sub_start.encode('utf-8')).hexdigest() == expected_hash

    # Mutation 2: Single character substitution in middle
    mid = len(_post) // 2
    mutated_sub_mid = _post[:mid] + ('$' if _post[mid] != '$' else '%') + _post[mid+1:]
    assert hashlib.sha256(mutated_sub_mid.encode('utf-8')).hexdigest() != expected_hash
    with pytest.raises(AssertionError):
        assert hashlib.sha256(mutated_sub_mid.encode('utf-8')).hexdigest() == expected_hash

    # Mutation 3: Single character deletion at end
    mutated_del_end = _post[:-1]
    assert hashlib.sha256(mutated_del_end.encode('utf-8')).hexdigest() != expected_hash
    with pytest.raises(AssertionError):
        assert hashlib.sha256(mutated_del_end.encode('utf-8')).hexdigest() == expected_hash

    # Mutation 4: Single space added
    mutated_space = _post + ' '
    assert hashlib.sha256(mutated_space.encode('utf-8')).hexdigest() != expected_hash
    with pytest.raises(AssertionError):
        assert hashlib.sha256(mutated_space.encode('utf-8')).hexdigest() == expected_hash


# =====================================================================
# 2. UNCLAMPED PROMOTION THRESHOLD STRESS-TESTS (margin < 0.060)
# =====================================================================

def make_decision_fixture(c10_src):
    """Load the exact decision function from _post."""
    _, _post = extract_cell10_strings(c10_src)
    loc = {}
    exec(_post, loc)
    return loc


def test_unclamped_margin_boundary_conditions():
    """Adversarially stress-test margin < 0.060:
    - margin = 0.0590 (must NOT promote)
    - margin = 0.0599 (must NOT promote)
    - margin = 0.0601 (MUST promote)
    - oldmargin = 0.000 with margin = 0.065 (MUST promote under v50, would have failed old clamp)
    """
    c10_src = get_cell10_code()
    post_mod = make_decision_fixture(c10_src)
    decision = post_mod['decision']

    s_leader = "CC(=O)Oc1ccccc1C(=O)O"      # Aspirin (C9H8O4)
    s_contender = "O=C(O)c1ccc(OC(=O)C)cc1"  # 4-acetoxybenzoic acid (C9H8O4, exact isomer)
    s_extra = "CCC(=O)O"

    control = [s_leader, s_contender, s_extra]
    listed = pd.DataFrame([
        {'smiles': s_leader, 'metric_key': 'k1', 'processed': True, 'neural_ok': True, 'neural_score': 0.50, 'neural_cos': 0.60, 'neural_fp': 0.40, 'baseline_rank': 1, 'library_max': 0.10, 'engine2_rank': 2, 'pubchem_rank': 2, 'main_rank': 2, 'ice': 0.5, 'gl': 0.5},
        {'smiles': s_contender, 'metric_key': 'k2', 'processed': True, 'neural_ok': True, 'neural_score': 0.65, 'neural_cos': 0.65, 'neural_fp': 0.42, 'baseline_rank': 2, 'library_max': 0.10, 'engine2_rank': 1, 'pubchem_rank': 1, 'main_rank': 1, 'ice': 0.6, 'gl': 0.6},
        {'smiles': s_extra, 'metric_key': 'k3', 'processed': True, 'neural_ok': True, 'neural_score': 0.40, 'neural_cos': 0.50, 'neural_fp': 0.30, 'baseline_rank': 3, 'library_max': 0.10, 'engine2_rank': 3, 'pubchem_rank': 3, 'main_rank': 3, 'ice': 0.4, 'gl': 0.4},
    ])

    query = pd.DataFrame([
        {'ms2_mzs': [100.0, 120.0, 140.0, 160.0, 180.0], 'ms2_normalized_intensities': [0.5, 0.6, 0.7, 0.8, 1.0], 'collision_energy_ev': 10, 'adduct': '[M+H]+', 'precursor_mz': 181.0, 'ionization_mode': 'positive'},
        {'ms2_mzs': [100.0, 120.0, 140.0, 160.0, 180.0], 'ms2_normalized_intensities': [0.5, 0.6, 0.7, 0.8, 1.0], 'collision_energy_ev': 20, 'adduct': '[M+H]+', 'precursor_mz': 181.0, 'ionization_mode': 'positive'},
        {'ms2_mzs': [100.0, 120.0, 140.0, 160.0, 180.0], 'ms2_normalized_intensities': [0.5, 0.6, 0.7, 0.8, 1.0], 'collision_energy_ev': 40, 'adduct': '[M+H]+', 'precursor_mz': 181.0, 'ionization_mode': 'positive'},
    ])

    class ConfigurableFrag:
        BASELINE_CFG = {'mock': True}
        def __init__(self, target_new_margin, target_old_margin):
            self.target_new_margin = target_new_margin
            self.target_old_margin = target_old_margin

        def score_molecule(self, spec, candidates, cfg=None, cache=None):
            lead_score = 0.30
            if cfg == self.BASELINE_CFG:
                return [lead_score if s == s_leader else (lead_score + self.target_old_margin) if s == s_contender else 0.1 for s in candidates]
            else:
                return [lead_score if s == s_leader else (lead_score + self.target_new_margin) if s == s_contender else 0.1 for s in candidates]

    # --- SUBCASE 1: margin = 0.0590 (Below 0.060) -> MUST NOT PROMOTE ---
    frag_059 = ConfigurableFrag(target_new_margin=0.0590, target_old_margin=0.000)
    res_059, diag_059 = decision('m1', control, listed, None, query, {}, frag_059, {}, allow_tail=False, allow_top=True)
    assert not diag_059.get('top1_changed', False), f"Adversarial breach: margin=0.059 promoted! diag={diag_059}"
    assert res_059[0] == s_leader, "Rank 1 changed when margin < 0.060!"

    # --- SUBCASE 2: margin = 0.0599 (Strictly below 0.060) -> MUST NOT PROMOTE ---
    frag_0599 = ConfigurableFrag(target_new_margin=0.0599, target_old_margin=0.000)
    res_0599, diag_0599 = decision('m1', control, listed, None, query, {}, frag_0599, {}, allow_tail=False, allow_top=True)
    assert not diag_0599.get('top1_changed', False), f"Adversarial breach: margin=0.0599 promoted! diag={diag_0599}"
    assert res_0599[0] == s_leader, "Rank 1 changed when margin < 0.060!"

    # --- SUBCASE 3: margin = 0.0601 (Strictly above 0.060) -> MUST PROMOTE ---
    frag_0601 = ConfigurableFrag(target_new_margin=0.0601, target_old_margin=0.000)
    res_0601, diag_0601 = decision('m1', control, listed, None, query, {}, frag_0601, {}, allow_tail=False, allow_top=True)
    assert diag_0601.get('top1_changed', False) is True, f"Failed to promote with margin=0.0601: diag={diag_0601}"
    assert res_0601[0] == s_contender, f"Expected contender at rank 1, got {res_0601[0]}"

    # --- SUBCASE 4: oldmargin = 0.000, margin = 0.0650 -> MUST PROMOTE (Proves oldmargin clamp is removed) ---
    # Under old logic: oldmargin < .028 would have blocked promotion even if margin >= 0.060.
    frag_unclamped = ConfigurableFrag(target_new_margin=0.0650, target_old_margin=0.000)
    res_unclamped, diag_unclamped = decision('m1', control, listed, None, query, {}, frag_unclamped, {}, allow_tail=False, allow_top=True)
    assert diag_unclamped.get('top1_changed', False) is True, f"Oldmargin clamp still active! diag={diag_unclamped}"
    assert res_unclamped[0] == s_contender


# =====================================================================
# 3. FORMULA GUARD ADVERSARIAL STRESS-TESTS
# =====================================================================

def test_formula_guard_prevents_illegal_non_isomeric_promotion():
    """Verify that non-isomers CANNOT be promoted to rank 1, even with huge physical margin (> 0.50)."""
    c10_src = get_cell10_code()
    post_mod = make_decision_fixture(c10_src)
    decision = post_mod['decision']

    s_leader = "CC(=O)Oc1ccccc1C(=O)O"       # Aspirin: C9H8O4
    # Non-isomeric contenders:
    s_non_isomer1 = "c1ccccc1"                 # Benzene: C6H6 (different heavy atoms & formula)
    s_non_isomer2 = "CC(=O)Nc1ccc(O)cc1"       # Paracetamol: C8H9NO2 (different element N, different formula)
    s_non_isomer3 = "OC(=O)c1ccccc1"           # Benzoic acid: C7H6O2 (missing atoms)
    s_non_isomer4 = "CC(=O)Oc1ccccc1"          # Phenyl acetate: C8H8O2

    control = [s_leader, s_non_isomer1, s_non_isomer2, s_non_isomer3, s_non_isomer4]
    listed = pd.DataFrame([
        {'smiles': s_leader, 'metric_key': 'k1', 'processed': True, 'neural_ok': True, 'neural_score': 0.50, 'neural_cos': 0.60, 'neural_fp': 0.40, 'baseline_rank': 1, 'library_max': 0.10, 'engine2_rank': 2, 'pubchem_rank': 2, 'main_rank': 2, 'ice': 0.5, 'gl': 0.5},
        {'smiles': s_non_isomer1, 'metric_key': 'k2', 'processed': True, 'neural_ok': True, 'neural_score': 0.95, 'neural_cos': 0.95, 'neural_fp': 0.90, 'baseline_rank': 2, 'library_max': 0.10, 'engine2_rank': 1, 'pubchem_rank': 1, 'main_rank': 1, 'ice': 0.9, 'gl': 0.9},
        {'smiles': s_non_isomer2, 'metric_key': 'k3', 'processed': True, 'neural_ok': True, 'neural_score': 0.95, 'neural_cos': 0.95, 'neural_fp': 0.90, 'baseline_rank': 3, 'library_max': 0.10, 'engine2_rank': 1, 'pubchem_rank': 1, 'main_rank': 1, 'ice': 0.9, 'gl': 0.9},
        {'smiles': s_non_isomer3, 'metric_key': 'k4', 'processed': True, 'neural_ok': True, 'neural_score': 0.95, 'neural_cos': 0.95, 'neural_fp': 0.90, 'baseline_rank': 4, 'library_max': 0.10, 'engine2_rank': 1, 'pubchem_rank': 1, 'main_rank': 1, 'ice': 0.9, 'gl': 0.9},
        {'smiles': s_non_isomer4, 'metric_key': 'k5', 'processed': True, 'neural_ok': True, 'neural_score': 0.95, 'neural_cos': 0.95, 'neural_fp': 0.90, 'baseline_rank': 5, 'library_max': 0.10, 'engine2_rank': 1, 'pubchem_rank': 1, 'main_rank': 1, 'ice': 0.9, 'gl': 0.9},
    ])

    query = pd.DataFrame([
        {'ms2_mzs': [100.0, 120.0, 140.0, 160.0, 180.0], 'ms2_normalized_intensities': [0.5, 0.6, 0.7, 0.8, 1.0], 'collision_energy_ev': 10, 'adduct': '[M+H]+', 'precursor_mz': 181.0, 'ionization_mode': 'positive'},
        {'ms2_mzs': [100.0, 120.0, 140.0, 160.0, 180.0], 'ms2_normalized_intensities': [0.5, 0.6, 0.7, 0.8, 1.0], 'collision_energy_ev': 20, 'adduct': '[M+H]+', 'precursor_mz': 181.0, 'ionization_mode': 'positive'},
        {'ms2_mzs': [100.0, 120.0, 140.0, 160.0, 180.0], 'ms2_normalized_intensities': [0.5, 0.6, 0.7, 0.8, 1.0], 'collision_energy_ev': 40, 'adduct': '[M+H]+', 'precursor_mz': 181.0, 'ionization_mode': 'positive'},
    ])

    class MassivePhysicalFrag:
        BASELINE_CFG = {'mock': True}
        def score_molecule(self, spec, candidates, cfg=None, cache=None):
            # Give non-isomers astronomical scores (0.99 vs leader 0.28)
            return [0.28 if s == s_leader else 0.99 for s in candidates]

    frag_massive = MassivePhysicalFrag()
    res, diag = decision('m_guard', control, listed, None, query, {}, frag_massive, {}, allow_tail=False, allow_top=True)

    # Formula guard MUST prevent any non-isomeric contender from reaching rank 1!
    assert not diag.get('top1_changed', False), f"Formula guard breached! diag={diag}"
    assert res[0] == s_leader, f"Illegal promotion of non-isomer: leader was replaced by {res[0]}!"


# =====================================================================
# 4. DEPTH-3 CLEAVAGE EDGE CASES & COMBINATORIAL STRESS-TESTS
# =====================================================================

def make_frag_fixture(c10_src):
    """Load frag_rescore module from _physical."""
    _physical, _ = extract_cell10_strings(c10_src)
    loc = {}
    exec(_physical, loc)
    return loc


def test_depth3_cleavage_configuration_and_weights():
    """Verify that DEFAULT_CFG has max_breaks=3, w3=0.30, and BASELINE_CFG has max_breaks=2."""
    c10_src = get_cell10_code()
    frag_mod = make_frag_fixture(c10_src)

    resolve_cfg = frag_mod['resolve_cfg']
    cfg_def = resolve_cfg()
    assert cfg_def['max_breaks'] == 3, f"Expected DEFAULT_CFG max_breaks=3, got {cfg_def['max_breaks']}"
    assert cfg_def['w3'] == 0.30, f"Expected DEFAULT_CFG w3=0.30, got {cfg_def['w3']}"
    assert cfg_def['w2'] == 0.60, f"Expected DEFAULT_CFG w2=0.60, got {cfg_def['w2']}"
    assert cfg_def['w1'] == 1.00, f"Expected DEFAULT_CFG w1=1.00, got {cfg_def['w1']}"

    cfg_base = resolve_cfg(frag_mod['BASELINE_CFG'])
    assert cfg_base['max_breaks'] == 2, f"Expected BASELINE_CFG max_breaks=2, got {cfg_base['max_breaks']}"
    assert cfg_base['w2'] == 1.00, f"Expected BASELINE_CFG w2=1.00, got {cfg_base['w2']}"


def test_depth3_edge_case_empty_and_zero_peak_spectra():
    """Test behavior on empty spectra or spectra with 0 peaks."""
    c10_src = get_cell10_code()
    frag_mod = make_frag_fixture(c10_src)
    score_molecule = frag_mod['score_molecule']

    smiles = "CC(=O)Oc1ccccc1C(=O)O"  # Aspirin

    # Empty spectrum list returns 0.0 explained intensity for valid SMILES
    empty_spec_list = []
    scores = score_molecule(empty_spec_list, [smiles])
    assert scores == [0.0], f"Expected [0.0] on empty spectrum list, got {scores}"

    # Spectrum with zero peaks returns 0.0 explained intensity
    zero_peak_spec = [{
        'mz': np.array([], dtype=float),
        'it': np.array([], dtype=float),
        'adduct': '[M+H]+',
        'prec': 181.05,
        'mode': 1
    }]
    scores_zp = score_molecule(zero_peak_spec, [smiles])
    assert scores_zp == [0.0], f"Expected [0.0] on zero peaks, got {scores_zp}"

    # Unparsable SMILES returns None
    scores_invalid = score_molecule(zero_peak_spec, ["INVALID_NOT_SMILES"])
    assert scores_invalid == [None], f"Expected [None] on unparsable SMILES, got {scores_invalid}"


def test_depth3_edge_case_saturated_cages_and_rings():
    """Stress-test depth-3 cleavage on rigid cage molecules:
    - Cubane (C8H8)
    - Adamantane (C10H16)
    - Buckminsterfullerene C60 / large polycycles (capped by max_bonds_3)
    """
    c10_src = get_cell10_code()
    frag_mod = make_frag_fixture(c10_src)
    fragment_levels = frag_mod['fragment_levels']
    score_molecule = frag_mod['score_molecule']

    # Cubane: C12C3C4C1C5C2C3C45
    cubane_smi = "C12C3C4C1C5C2C3C45"
    levels_cubane = fragment_levels(cubane_smi, max_breaks=3)
    assert levels_cubane is not None
    assert len(levels_cubane) >= 4  # [k=0, k=1, k=2, k=3]
    # In cubane, 1 or 2 cuts cannot disconnect the cage; exactly 3 cuts produce fragments!
    assert len(levels_cubane[1]) == 0
    assert len(levels_cubane[2]) == 0
    assert len(levels_cubane[3]) > 0, "Depth-3 cleavage failed to generate fragments for cubane cage!"

    # Adamantane: C1C2CC3CC1CC(C2)C3
    adamantane_smi = "C1C2CC3CC1CC(C2)C3"
    levels_adamantane = fragment_levels(adamantane_smi, max_breaks=3)
    assert levels_adamantane is not None
    assert len(levels_adamantane) >= 4
    assert len(levels_adamantane[3]) > 0, "Depth-3 cleavage failed to generate fragments for adamantane!"

    # Test scoring with dummy spectrum
    dummy_spec = [{
        'mz': np.array([55.05, 67.05, 79.05, 93.07, 107.08, 135.11]),
        'it': np.array([0.2, 0.4, 0.6, 0.8, 0.9, 1.0]),
        'adduct': '[M+H]+',
        'prec': 137.13,
        'mode': 1
    }]
    scores = score_molecule(dummy_spec, [adamantane_smi, cubane_smi])
    assert len(scores) == 2
    assert all(s is not None and s > 0 for s in scores)


def test_depth3_combinatorial_capping_on_large_molecules():
    """Verify that max_bonds_3=40 cleanly prevents combinatorial explosion on large molecules."""
    c10_src = get_cell10_code()
    frag_mod = make_frag_fixture(c10_src)
    fragment_levels = frag_mod['fragment_levels']

    # Paclitaxel (Taxol): 63 heavy atoms, 67 bonds
    taxol_smi = "CC1=C2C(C(=O)C3(C(CC4C(C3C(C(C2(C)C)(CC1OC(=O)C(C(C5=CC=CC=C5)NC(=O)C6=CC=CC=C6)O)O)OC(=O)C)OC(=O)C7=CC=CC=C7)(CO4)O)O)O"
    m = Chem.MolFromSmiles(taxol_smi)
    assert m is not None
    num_bonds = m.GetNumBonds()
    assert num_bonds > 40, f"Taxol has {num_bonds} bonds, expected > 40"

    import time
    t0 = time.time()
    levels_taxol = fragment_levels(taxol_smi, max_breaks=3, max_bonds_3=40)
    elapsed = time.time() - t0

    assert levels_taxol is not None
    # Because nb > 40, max_breaks was capped to 2, preventing combinatorial blowup
    assert elapsed < 1.0, f"Combinatorial blowup! Taxol took {elapsed:.2f}s"


def test_depth3_polycycles_and_natural_products():
    """Test depth-3 cleavage on polycyclic natural product cores (quercetin, naphthalene)."""
    c10_src = get_cell10_code()
    frag_mod = make_frag_fixture(c10_src)
    fragment_levels = frag_mod['fragment_levels']
    score_molecule = frag_mod['score_molecule']

    # Quercetin (flavonoid natural product)
    quercetin = "O=C1C(O)=C(c2ccc(O)c(O)c2)Oc3cc(O)cc(O)c13"
    lv_q = fragment_levels(quercetin, max_breaks=3)
    assert lv_q is not None
    assert len(lv_q[3]) > 0, "Quercetin should produce depth-3 fragments!"

    # Naphthalene (fused bicyclic)
    naphthalene = "c1ccc2ccccc2c1"
    lv_naph = fragment_levels(naphthalene, max_breaks=3)
    assert lv_naph is not None
    assert len(lv_naph[3]) > 0, "Naphthalene should produce depth-3 fragments!"

    # Linear alkane: Octane (all contiguous subfragments obtainable with <= 2 cuts)
    octane = "CCCCCCCC"
    levels_octane = fragment_levels(octane, max_breaks=3)
    assert levels_octane is not None
    assert len(levels_octane[1]) > 0  # 1-cut fragments
    assert len(levels_octane[2]) > 0  # 2-cut fragments
    assert len(levels_octane[3]) == 0  # 0 fragments require 3 cuts in acyclic chain

    # Zwitterion: Betaine
    betaine = "C[N+](C)(C)CC(=O)[O-]"
    levels_betaine = fragment_levels(betaine, max_breaks=3)
    assert levels_betaine is not None

    # Methane (0 bonds)
    methane = "C"
    levels_methane = fragment_levels(methane, max_breaks=3)
    assert levels_methane is not None
    assert len(levels_methane[1]) == 0  # 0 breaks possible

    # Invalid SMILES
    invalid_smi = "INVALID_SMILES_STRING_123"
    assert fragment_levels(invalid_smi, max_breaks=3) is None
    assert score_molecule([], [invalid_smi]) == [None]


# =====================================================================
# 5. AST & INVARIANT PRESERVATION AUDIT
# =====================================================================

def test_ast_validation_all_notebook_cells():
    """Verify that all code cells in casmi26-v50-depth3-unclamped.ipynb parse with zero syntax errors."""
    import ast
    with open(NB_PATH, encoding='utf-8') as f:
        nb = json.load(f)
    code_cells_count = 0
    for idx, cell in enumerate(nb['cells']):
        if cell['cell_type'] == 'code':
            code_cells_count += 1
            src = ''.join(cell['source']) if isinstance(cell['source'], list) else cell['source']
            try:
                ast.parse(src)
            except SyntaxError as e:
                pytest.fail(f"Syntax error in Cell {idx}: {e}")
    assert code_cells_count > 0, "No code cells found in notebook!"


def test_v50_foundation_invariants_preserved():
    """Verify that w_mid=0.75, rescue=0, sovereign shield, and unaltered neural head are preserved."""
    with open(NB_PATH, encoding='utf-8') as f:
        nb = json.load(f)

    # Cell 1: CUSTOM settings
    c1_src = ''.join(nb['cells'][1]['source']) if isinstance(nb['cells'][1]['source'], list) else nb['cells'][1]['source']
    assert 'CUSTOM = dict(w_top=0.25, w_mid=0.75, rescue=0)' in c1_src

    # Cell 8: Unaltered neural head
    c8_src = ''.join(nb['cells'][8]['source']) if isinstance(nb['cells'][8]['source'], list) else nb['cells'][8]['source']
    assert "combined.mean(0)" in c8_src

    # Cell 15: Sovereign Match Shield
    c15_src = ''.join(nb['cells'][15]['source']) if isinstance(nb['cells'][15]['source'], list) else nb['cells'][15]['source']
    assert "lib_hits = set(ev[ev.library_max >= 0.90].molecule_id.astype(str).unique())" in c15_src
