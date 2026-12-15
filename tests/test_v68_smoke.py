import json
import os
import ast
import hashlib
import pytest
import pandas as pd
import numpy as np


def test_v68_files_and_metadata():
    nb_path = 'kernels/04_strong_private_0.355_to_0.359/kaggle_v68_kernel/casmi26-v68-neural-ensemble-sovereign.ipynb'
    meta_path = 'kernels/04_strong_private_0.355_to_0.359/kaggle_v68_kernel/kernel-metadata.json'

    assert os.path.isfile(nb_path), f"Notebook missing: {nb_path}"
    assert os.path.isfile(meta_path), f"Metadata missing: {meta_path}"

    with open(meta_path, encoding='utf-8') as f:
        meta = json.load(f)

    assert meta['id'] == 'abhishek6545/casmi26-apex-sota-v68-neural-ensemble-sovereign'
    assert meta['code_file'] == 'casmi26-v68-neural-ensemble-sovereign.ipynb'
    assert meta['enable_gpu'] is True
    assert meta['enable_internet'] is False
    assert "bgunshui/casmi26-scorer-train-public" in meta['kernel_sources']
    assert "dmitriigluzdov/casmi26-pubchem-popularity-prior" in meta['dataset_sources']
    assert "metric/rdkit-2026-3-3-wheel" in meta['dataset_sources']


def test_v68_ast_validation():
    nb_path = 'kernels/04_strong_private_0.355_to_0.359/kaggle_v68_kernel/casmi26-v68-neural-ensemble-sovereign.ipynb'
    with open(nb_path, encoding='utf-8') as f:
        nb = json.load(f)

    assert len(nb['cells']) == 22, f"Expected 22 cells, got {len(nb['cells'])}"

    for idx, cell in enumerate(nb['cells']):
        if cell['cell_type'] == 'code':
            source = ''.join(cell['source']) if isinstance(cell['source'], list) else cell['source']
            try:
                ast.parse(source)
            except SyntaxError as e:
                pytest.fail(f"AST Syntax error in Cell {idx}: {e}")


def test_v68_cell1_invariants():
    nb_path = 'kernels/04_strong_private_0.355_to_0.359/kaggle_v68_kernel/casmi26-v68-neural-ensemble-sovereign.ipynb'
    with open(nb_path, encoding='utf-8') as f:
        nb = json.load(f)

    c1 = ''.join(nb['cells'][1]['source']) if isinstance(nb['cells'][1]['source'], list) else nb['cells'][1]['source']
    assert 'CUSTOM = dict(w_top=0.25, w_mid=0.75, rescue=0)' in c1


def test_v68_cell8_invariants():
    nb_path = 'kernels/04_strong_private_0.355_to_0.359/kaggle_v68_kernel/casmi26-v68-neural-ensemble-sovereign.ipynb'
    with open(nb_path, encoding='utf-8') as f:
        nb = json.load(f)

    c8 = ''.join(nb['cells'][8]['source']) if isinstance(nb['cells'][8]['source'], list) else nb['cells'][8]['source']
    assert 'combined.mean(0)' in c8


def test_v68_cell9_safe_bundle():
    nb_path = 'kernels/04_strong_private_0.355_to_0.359/kaggle_v68_kernel/casmi26-v68-neural-ensemble-sovereign.ipynb'
    with open(nb_path, encoding='utf-8') as f:
        nb = json.load(f)

    c9 = ''.join(nb['cells'][9]['source']) if isinstance(nb['cells'][9]['source'], list) else nb['cells'][9]['source']
    assert 'def _find_bundle_safe' in c9
    assert 'casmi-spectrum-model-v1' in c9


def test_v68_cell10_depth3_and_conservative_clamp():
    nb_path = 'kernels/04_strong_private_0.355_to_0.359/kaggle_v68_kernel/casmi26-v68-neural-ensemble-sovereign.ipynb'
    with open(nb_path, encoding='utf-8') as f:
        nb = json.load(f)

    c10 = ''.join(nb['cells'][10]['source']) if isinstance(nb['cells'][10]['source'], list) else nb['cells'][10]['source']

    assert 'max_breaks=3,' in c10
    assert 'w3=0.3,' in c10
    assert 'dict(DEFAULT_CFG, max_breaks=2, w2=1.0,' in c10
    assert 'if margin<.095 or oldmargin<.028:continue' in c10

    loc = {}
    exec_code = 'from pathlib import Path\nROOT = Path(".")\nCODE = Path(".")\n' + c10.split("assert __import__('hashlib').sha256(_physical.encode())")[0]
    exec(exec_code, loc)

    physical = loc['_physical']
    post = loc['_post']

    sha_physical = hashlib.sha256(physical.encode('utf-8')).hexdigest()
    sha_post = hashlib.sha256(post.encode('utf-8')).hexdigest()

    assert sha_physical == 'dc1d5f64375f92ee2f9be5dd8aca4bece489f005f8eed7720e84a6375fba6945'
    assert sha_post == 'cd1594b3bbfa75ce30997559c5403438b7cec011879dcb9c0d48e111715dd85d'


def test_v68_cell11_neural_ensemble():
    nb_path = 'kernels/04_strong_private_0.355_to_0.359/kaggle_v68_kernel/casmi26-v68-neural-ensemble-sovereign.ipynb'
    with open(nb_path, encoding='utf-8') as f:
        nb = json.load(f)

    c11 = ''.join(nb['cells'][11]['source']) if isinstance(nb['cells'][11]['source'], list) else nb['cells'][11]['source']

    assert 'def _swap_to_ours' in c11
    assert 'final_model.pt' in c11
    assert 'config_used.json' in c11
    assert 'OURS_BUNDLE = _swap_to_ours(PUB_BUNDLE)' in c11
    assert 'neural_public.parquet' in c11
    assert 'neural_ours.parquet' in c11
    assert "0.5 * _z(_a['neural_score'].fillna(0.0)) + 0.5 * _z(_b['neural_score'].fillna(0.0))" in c11
    assert 'submission_control_V2.csv' in c11


def test_v68_cell15_sovereign_shield_and_canonical_dedup():
    nb_path = 'kernels/04_strong_private_0.355_to_0.359/kaggle_v68_kernel/casmi26-v68-neural-ensemble-sovereign.ipynb'
    with open(nb_path, encoding='utf-8') as f:
        nb = json.load(f)

    c15 = ''.join(nb['cells'][15]['source']) if isinstance(nb['cells'][15]['source'], list) else nb['cells'][15]['source']

    # Required symbols and constants
    assert 'def _to_k14' in c15
    assert 'TautomerEnumerator().Canonicalize' in c15
    assert 'RemoveStereochemistry' in c15
    assert 'def mol_formula' in c15
    assert 'w_phys = 0.20' in c15
    assert 'w_pop = 0.14' in c15
    assert 'w_spec = 0.05' in c15
    assert 'w_np = 0.03' in c15
    assert 'w_e2 = 0.06' in c15
    assert 'w_nz = 0.02' in c15
    assert 'w_fwd = 0.03' in c15
    assert 'sovereign_library_shield' in c15

    # Execute Cell 15 definitions
    loc = {}
    from pathlib import Path
    loc['ROOT'] = Path(".")
    loc['INPUT'] = Path(".")
    loc['SAMPLE_IDS'] = ['m1', 'm2']

    def_code = c15.split('# ---- run')[0]
    exec(def_code, loc)

    _to_k14 = loc['_to_k14']
    mol_formula = loc['mol_formula']
    pxm_merge = loc['pxm_merge']

    # 1. Tautomer equality test (keto vs enol)
    s_keto = 'CC(=O)CC'
    s_enol = 'CC(O)=CC'
    k_keto = _to_k14(s_keto)
    k_enol = _to_k14(s_enol)
    assert k_keto != '', "Key must be non-empty"
    assert k_keto == k_enol, f"Tautomers must have identical canonical InChIKey14: {k_keto} != {k_enol}"

    # 2. Stereoisomer equality test
    s_r = 'C[C@@H](O)C(=O)O'
    s_s = 'C[C@H](O)C(=O)O'
    assert _to_k14(s_r) == _to_k14(s_s), "Stereoisomers must have identical canonical InChIKey14"

    # 3. Sovereign Match Shield test: library matches >= 0.90 must NEVER be displaced
    ev_df = pd.DataFrame({
        'molecule_id': ['m1'],
        'smiles': [s_r],
        'library_max': [0.95]
    })
    lib_hits = set(['m1'])

    s_other = 'OCCC(=O)O'
    p_df = pd.DataFrame({'molecule_id': ['m1'], 'smiles': [f"{s_other};{s_r}"]})
    v_df = pd.DataFrame({'molecule_id': ['m1'], 'smiles': [f"{s_r};{s_other}"]})
    c_df = pd.DataFrame({'molecule_id': ['m1'], 'smiles': [f"{s_r};{s_other}"]})

    rows, counts = pxm_merge(p_df, v_df, c_df, lib_hits=lib_hits)
    assert counts['shielded'] == 1, "m1 must be shielded by Sovereign Match Shield"
    assert counts['leader_moves'] == 0, "No leader move allowed when shielded"
    assert rows[0][1][0] == s_r, "Rank 1 must remain frozen to authentic match"
