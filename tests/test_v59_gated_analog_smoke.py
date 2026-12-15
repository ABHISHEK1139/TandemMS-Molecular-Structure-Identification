import json
import os
import ast
import hashlib
import pytest
import pandas as pd
import numpy as np


def test_v59_files_and_metadata():
    nb_path = 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v59_kernel/casmi26-v59-gated-analog.ipynb'
    meta_path = 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v59_kernel/kernel-metadata.json'

    assert os.path.isfile(nb_path), f"Notebook missing: {nb_path}"
    assert os.path.isfile(meta_path), f"Metadata missing: {meta_path}"

    with open(meta_path, encoding='utf-8') as f:
        meta = json.load(f)

    assert meta['id'] == 'abhishek6545/casmi26-apex-sota-v59-gated-analog'
    assert meta['code_file'] == 'casmi26-v59-gated-analog.ipynb'
    assert meta['enable_gpu'] is True
    assert meta['enable_internet'] is False
    assert "metric/rdkit-2026-3-3-wheel" in meta['dataset_sources']


def test_v59_ast_validation():
    nb_path = 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v59_kernel/casmi26-v59-gated-analog.ipynb'
    with open(nb_path, encoding='utf-8') as f:
        nb = json.load(f)

    for idx, cell in enumerate(nb['cells']):
        if cell['cell_type'] == 'code':
            source = ''.join(cell['source']) if isinstance(cell['source'], list) else cell['source']
            try:
                ast.parse(source)
            except SyntaxError as e:
                pytest.fail(f"AST Syntax error in Cell {idx}: {e}")


def test_v59_cell1_invariants():
    nb_path = 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v59_kernel/casmi26-v59-gated-analog.ipynb'
    with open(nb_path, encoding='utf-8') as f:
        nb = json.load(f)

    c1 = ''.join(nb['cells'][1]['source']) if isinstance(nb['cells'][1]['source'], list) else nb['cells'][1]['source']
    assert 'CUSTOM = dict(w_top=0.25, w_mid=0.75, rescue=0)' in c1


def test_v59_cell8_invariants():
    nb_path = 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v59_kernel/casmi26-v59-gated-analog.ipynb'
    with open(nb_path, encoding='utf-8') as f:
        nb = json.load(f)

    c8 = ''.join(nb['cells'][8]['source']) if isinstance(nb['cells'][8]['source'], list) else nb['cells'][8]['source']
    assert 'combined.mean(0)' in c8


def test_v59_cell10_depth3_and_conservative_clamp():
    nb_path = 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v59_kernel/casmi26-v59-gated-analog.ipynb'
    with open(nb_path, encoding='utf-8') as f:
        nb = json.load(f)

    c10 = ''.join(nb['cells'][10]['source']) if isinstance(nb['cells'][10]['source'], list) else nb['cells'][10]['source']

    # 1. Check code content
    assert 'max_breaks=3,' in c10
    assert 'w3=0.3,' in c10
    assert 'dict(DEFAULT_CFG, max_breaks=2, w2=1.0,' in c10
    assert 'if margin<.095 or oldmargin<.028:continue' in c10

    # 2. Execute Cell 10 code extraction up to the assert statements
    loc = {}
    exec_code = 'from pathlib import Path\nROOT = Path(".")\nCODE = Path(".")\n' + c10.split("assert __import__('hashlib').sha256(_physical.encode())")[0]
    exec(exec_code, loc)

    physical = loc['_physical']
    post = loc['_post']

    # 3. Assert exact hash calculations
    sha_physical = hashlib.sha256(physical.encode('utf-8')).hexdigest()
    sha_post = hashlib.sha256(post.encode('utf-8')).hexdigest()

    assert sha_physical == 'dc1d5f64375f92ee2f9be5dd8aca4bece489f005f8eed7720e84a6375fba6945'
    assert sha_post == 'cd1594b3bbfa75ce30997559c5403438b7cec011879dcb9c0d48e111715dd85d'

    # 4. Check assertion lines inside cell 10 match computed hashes
    assert f"assert __import__('hashlib').sha256(_physical.encode()).hexdigest() == '{sha_physical}'" in c10
    assert f"assert __import__('hashlib').sha256(_post.encode()).hexdigest() == '{sha_post}'" in c10


def test_v59_cell15_gated_analog_logic_and_sovereign_shield():
    nb_path = 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v59_kernel/casmi26-v59-gated-analog.ipynb'
    with open(nb_path, encoding='utf-8') as f:
        nb = json.load(f)

    c15 = ''.join(nb['cells'][15]['source']) if isinstance(nb['cells'][15]['source'], list) else nb['cells'][15]['source']

    # Check required functions and logic
    assert 'def _to_k14' in c15
    assert 'def mol_formula' in c15
    assert 'def _to_morgan_fp' in c15
    assert 'def _load_analog_evidence' in c15
    assert 'def pxm_merge' in c15
    assert 'sovereign_library_shield' in c15
    assert 'Gated Analog Guidance' in c15

    # Execute Cell 15 definitions in an isolated environment
    loc = {}
    from pathlib import Path
    loc['ROOT'] = Path(".")
    loc['SAMPLE_IDS'] = ['mol1', 'mol2', 'mol3']

    def_code = c15.split('# ---- run')[0]
    exec(def_code, loc)

    pxm_merge = loc['pxm_merge']
    _to_k14 = loc['_to_k14']
    _to_morgan_fp = loc['_to_morgan_fp']

    # Test RDKit helpers
    assert len(_to_k14('CCO')) == 14
    assert _to_morgan_fp('CCO') is not None

    # Test Gated Analog Thresholding:
    # Let donor be ethanol (CCO)
    # Candidate 1: ethanol derivative (CCCO - propanol), high similarity or near-match
    # Candidate 2: completely unrelated (c1ccccc1 - benzene), low similarity
    s_donor = 'CCO'
    s_near = 'CC(O)C'  # isopropanol, very similar
    s_far = 'c1ccccc1' # benzene, similarity ~0.0

    donor_by_mid = {'mol1': s_donor, 'mol2': s_donor, 'mol3': s_donor}

    # Candidates:
    sA = 'CCO'
    sB = 'COC'
    sC = 'c1ccccc1'
    sD = 'CC(O)C'
    sE = 'CC(=O)O'

    physical_df = pd.DataFrame({'molecule_id': ['mol1', 'mol2', 'mol3'], 
                                'smiles': [f'{sB};{sA};{sC};{sD};{sE}', 
                                           f'{sB};{sA};{sC};{sD};{sE}', 
                                           f'{sA};{sB};{sC};{sD};{sE}']})
    v2_df = pd.DataFrame({'molecule_id': ['mol1', 'mol2', 'mol3'], 
                          'smiles': [f'{sA};{sB};{sC};{sD};{sE}', 
                                     f'{sA};{sB};{sC};{sD};{sE}', 
                                     f'{sA};{sB};{sC};{sD};{sE}']})
    custom_df = pd.DataFrame({'molecule_id': ['mol1', 'mol2', 'mol3'], 
                            'smiles': [f'{sA};{sB};{sC};{sD};{sE}', 
                                       f'{sA};{sB};{sC};{sD};{sE}', 
                                       f'{sA};{sB};{sC};{sD};{sE}']})

    lib_hits = {'mol1'}
    rows, counts = pxm_merge(physical_df, v2_df, custom_df, lib_hits=lib_hits, donor_by_mid=donor_by_mid)

    assert counts['shielded'] == 1, f"Expected 1 shielded, got {counts['shielded']}"
    assert counts['leader_moves'] == 1, f"Expected 1 leader move, got {counts['leader_moves']}"

    # Verify rows:
    # mol1 leader should be sA (shielded by sovereign match shield)
    assert rows[0][1][0] == sA
    # mol2 leader should be sB (promoted by physical check)
    assert rows[1][1][0] == sB
    # mol3 leader should be sA
    assert rows[2][1][0] == sA
