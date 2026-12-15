import json
import os
import hashlib
import pytest
import pandas as pd
import numpy as np
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors


@pytest.fixture(scope="module")
def v52_notebook():
    nb_path = 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v52_kernel/casmi26-v52-top-competitor-consensus.ipynb'
    assert os.path.isfile(nb_path), f"v52 Notebook not found at {nb_path}"
    with open(nb_path, encoding='utf-8') as f:
        return json.load(f)


@pytest.fixture(scope="module")
def cell10_extracted(v52_notebook):
    c10 = ''.join(v52_notebook['cells'][10]['source'])
    loc = {}
    exec_code = 'from pathlib import Path\nROOT = Path(".")\nCODE = Path(".")\n' + c10.split("assert __import__('hashlib')")[0]
    exec(exec_code, loc)
    return {
        'physical': loc['_physical'],
        'post': loc['_post'],
        'raw_cell': c10
    }


@pytest.fixture(scope="module")
def cell15_extracted(v52_notebook):
    c15 = ''.join(v52_notebook['cells'][15]['source'])
    loc = {}
    loc['ROOT'] = Path(".")
    loc['SAMPLE_IDS'] = ['mol1', 'mol2', 'mol3', 'mol4']
    def_code = c15.split('# ---- run')[0]
    exec(def_code, loc)
    return {
        'to_k14': loc['_to_k14'],
        'to_formula': loc['_to_formula'],
        'pxm_merge': loc['pxm_merge'],
        'raw_cell': c15
    }


# ==============================================================================
# SECTION 1: IN-POOL INCHIKEY14 DEDUPLICATION & SLOT RECLAIM ADVERSARIAL TESTS
# ==============================================================================

def test_inchikey14_collapses_stereoisomers_in_ranks_2_to_25(cell15_extracted):
    to_k14 = cell15_extracted['to_k14']

    # Set up test stereoisomer pairs
    pairs = [
        ('N[C@@H](C)C(=O)O', 'N[C@H](C)C(=O)O'), # (R)-alanine vs (S)-alanine
        ('C[C@@H](O)C(=O)O', 'C[C@H](O)C(=O)O'), # (R)-lactic acid vs (S)-lactic acid
    ]

    for s1, s2 in pairs:
        k1 = to_k14(s1)
        k2 = to_k14(s2)
        assert len(k1) == 14 and len(k2) == 14
        assert k1 == k2, f"Failed: {s1} and {s2} did not produce identical InChIKey14"


def test_sovereign_match_shield_adversarial(cell15_extracted):
    pxm_merge = cell15_extracted['pxm_merge']

    # Test cases:
    # mol_lib: authentic library match with lib_max >= 0.90. Physical wants to displace leader.
    # Result: Shield protects leader.
    # mol_unshielded: no library match. Physical wants to displace leader.
    # Result: Leader changes.
    s1, s2, s3, s4, s5 = 'CCO', 'COC', 'CO', 'CCCO', 'CC(=O)O'

    physical_df = pd.DataFrame({
        'molecule_id': ['mol_lib', 'mol_unshielded'],
        'smiles': [f'{s2};{s1};{s3};{s4};{s5}', f'{s2};{s1};{s3};{s4};{s5}']
    })
    v2_df = pd.DataFrame({
        'molecule_id': ['mol_lib', 'mol_unshielded'],
        'smiles': [f'{s1};{s2};{s3};{s4};{s5}', f'{s1};{s2};{s3};{s4};{s5}']
    })
    custom_df = pd.DataFrame({
        'molecule_id': ['mol_lib', 'mol_unshielded'],
        'smiles': [f'{s1};{s2};{s3};{s4};{s5}', f'{s1};{s2};{s3};{s4};{s5}']
    })

    lib_hits = {'mol_lib'}
    rows, counts = pxm_merge(physical_df, v2_df, custom_df, lib_hits=lib_hits)

    assert counts['shielded'] == 1
    assert counts['leader_moves'] == 1
    assert rows[0][1][0] == s1  # Shielded, rank 1 unchanged
    assert rows[1][1][0] == s2  # Unshielded, rank 1 moved to s2


def test_formula_gated_isomer_alignment(cell15_extracted):
    pxm_merge = cell15_extracted['pxm_merge']

    # Two isomers in ranks 2 and 3:
    # ethanol ('CCO', C2H6O) at rank 2
    # dimethyl ether ('COC', C2H6O) at rank 3
    # Contender 'COC' has superior physical rank (br=1 vs br=5)
    sLeader = 'c1ccccc1'
    sA = 'CCO' # formula C2H6O
    sB = 'COC' # formula C2H6O
    sC = 'CO'  # formula CH4O

    physical_df = pd.DataFrame({
        'molecule_id': ['m1'],
        'smiles': [f'{sLeader};{sB};{sA};{sC}'] # physical ranks sB ahead of sA
    })
    v2_df = pd.DataFrame({
        'molecule_id': ['m1'],
        'smiles': [f'{sLeader};{sA};{sB};{sC}']
    })
    custom_df = pd.DataFrame({
        'molecule_id': ['m1'],
        'smiles': [f'{sLeader};{sA};{sB};{sC}']
    })

    rows, counts = pxm_merge(physical_df, v2_df, custom_df)
    assert counts['formula_swaps'] == 1
    # Check that in rows[0][1], sB and sA were swapped in rest
    cand_list = rows[0][1]
    assert cand_list[0] == sLeader
    assert cand_list[1] == sB
    assert cand_list[2] == sA
