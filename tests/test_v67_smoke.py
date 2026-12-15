import json
import os
import ast
import hashlib
import pytest
import pandas as pd
import numpy as np


def test_v67_files_and_metadata():
    nb_path = 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v67_kernel/casmi26-v67-5gate-leader-promotion.ipynb'
    meta_path = 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v67_kernel/kernel-metadata.json'

    assert os.path.isfile(nb_path), f"Notebook missing: {nb_path}"
    assert os.path.isfile(meta_path), f"Metadata missing: {meta_path}"

    with open(meta_path, encoding='utf-8') as f:
        meta = json.load(f)

    assert meta['id'] == 'abhishek6545/casmi26-apex-sota-v67-5gate-leader-promotion'
    assert meta['code_file'] == 'casmi26-v67-5gate-leader-promotion.ipynb'
    assert meta['enable_gpu'] is True
    assert meta['enable_internet'] is False
    assert "dmitriigluzdov/casmi26-pubchem-popularity-prior" in meta['dataset_sources']
    assert "metric/rdkit-2026-3-3-wheel" in meta['dataset_sources']


def test_v67_ast_validation():
    nb_path = 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v67_kernel/casmi26-v67-5gate-leader-promotion.ipynb'
    with open(nb_path, encoding='utf-8') as f:
        nb = json.load(f)

    for idx, cell in enumerate(nb['cells']):
        if cell['cell_type'] == 'code':
            source = ''.join(cell['source']) if isinstance(cell['source'], list) else cell['source']
            try:
                ast.parse(source)
            except SyntaxError as e:
                pytest.fail(f"AST Syntax error in Cell {idx}: {e}")


def test_v67_cell1_invariants():
    nb_path = 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v67_kernel/casmi26-v67-5gate-leader-promotion.ipynb'
    with open(nb_path, encoding='utf-8') as f:
        nb = json.load(f)

    c1 = ''.join(nb['cells'][1]['source']) if isinstance(nb['cells'][1]['source'], list) else nb['cells'][1]['source']
    assert 'CUSTOM = dict(w_top=0.25, w_mid=0.75, rescue=0)' in c1


def test_v67_cell8_invariants():
    nb_path = 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v67_kernel/casmi26-v67-5gate-leader-promotion.ipynb'
    with open(nb_path, encoding='utf-8') as f:
        nb = json.load(f)

    c8 = ''.join(nb['cells'][8]['source']) if isinstance(nb['cells'][8]['source'], list) else nb['cells'][8]['source']
    assert 'combined.mean(0)' in c8


def test_v67_cell10_depth3_and_5gate_leader_promotion():
    nb_path = 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v67_kernel/casmi26-v67-5gate-leader-promotion.ipynb'
    with open(nb_path, encoding='utf-8') as f:
        nb = json.load(f)

    c10 = ''.join(nb['cells'][10]['source']) if isinstance(nb['cells'][10]['source'], list) else nb['cells'][10]['source']

    # 1. Depth-3 physical cleavage
    assert 'max_breaks=3,' in c10
    assert 'w3=0.3,' in c10
    assert 'dict(DEFAULT_CFG, max_breaks=2, w2=1.0,' in c10

    # 2. Strict 5-Gate Orthogonal Leader Promotion
    assert 'g1 = lib < 0.85' in c10
    assert 'g2 = (mol_formula(c2) is not None) and (mol_formula(c2) == anchor)' in c10
    assert 'g3 = margin >= 0.080' in c10
    assert 'g4 = (nr_c2 == 1) and (nr_c1 >= 3)' in c10
    assert 'g5 = votes >= 0.70' in c10
    assert 'orthogonal_5gate_leader_promotion' in c10

    # 3. Hash assertions
    loc = {}
    exec_code = 'from pathlib import Path\nROOT = Path(".")\nCODE = Path(".")\n' + c10.split("assert __import__('hashlib').sha256(_physical.encode())")[0]
    exec(exec_code, loc)

    physical = loc['_physical']
    post = loc['_post']

    sha_physical = hashlib.sha256(physical.encode('utf-8')).hexdigest()
    sha_post = hashlib.sha256(post.encode('utf-8')).hexdigest()

    assert sha_physical == 'dc1d5f64375f92ee2f9be5dd8aca4bece489f005f8eed7720e84a6375fba6945'
    assert f"assert __import__('hashlib').sha256(_physical.encode()).hexdigest() == '{sha_physical}'" in c10
    assert f"assert __import__('hashlib').sha256(_post.encode()).hexdigest() == '{sha_post}'" in c10


def test_v67_cell15_subthreshold_library_damping_and_dedup():
    nb_path = 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v67_kernel/casmi26-v67-5gate-leader-promotion.ipynb'
    with open(nb_path, encoding='utf-8') as f:
        nb = json.load(f)

    c15 = ''.join(nb['cells'][15]['source']) if isinstance(nb['cells'][15]['source'], list) else nb['cells'][15]['source']

    assert 'def _to_k14' in c15
    assert 'TautomerEnumerator().Canonicalize' in c15
    assert 'RemoveStereochemistry' in c15
    assert 'is_class2 = query_lib_max < 0.85' in c15
    assert 'effective_w_spec = (w_spec * 0.5) if is_class2 else w_spec' in c15
    assert 's_val = (0.5 * raw_s_val) if is_class2 else raw_s_val' in c15
    assert 'sovereign_library_shield' in c15

    # Execute Cell 15 definitions
    loc = {}
    from pathlib import Path
    loc['ROOT'] = Path(".")
    loc['INPUT'] = Path(".")
    loc['SAMPLE_IDS'] = ['m_class1', 'm_class2']

    def_code = c15.split('# ---- run')[0]
    exec(def_code, loc)

    pxm_merge = loc['pxm_merge']

    # Test Sub-threshold library damping
    s_lead = 'CCO'
    s_lib_spurious = 'CCCC'  # Has spurious library match in spectral library
    s_unref_np = 'CCCN'      # Authentic natural product (no library match)

    spec_map = {'C4_K14': 1.0, 'C3N_K14': 0.0, 'LEAD_K14': 0.0}

    # For m_class2 (lib_max = 0.50 < 0.85):
    # s_lib_spurious has its spectral bonus heavily damped so it doesn't displace s_unref_np
    physical_df = pd.DataFrame({
        'molecule_id': ['m_class1', 'm_class2'],
        'smiles': [f'{s_lead};{s_lib_spurious};{s_unref_np}', f'{s_lead};{s_lib_spurious};{s_unref_np}']
    })
    v2_df = pd.DataFrame({
        'molecule_id': ['m_class1', 'm_class2'],
        'smiles': [f'{s_lead};{s_lib_spurious};{s_unref_np}', f'{s_lead};{s_lib_spurious};{s_unref_np}']
    })
    custom_df = pd.DataFrame({
        'molecule_id': ['m_class1', 'm_class2'],
        'smiles': [f'{s_lead};{s_lib_spurious};{s_unref_np}', f'{s_lead};{s_lib_spurious};{s_unref_np}']
    })

    # Evidence where s_unref_np has higher neural confidence (tz=0.8) and nr=1 vs nr=2
    nf_evidence = {
        'm_class2': {
            s_lead: (1, 3, 'LEAD_K14', 0, 0.0),
            s_lib_spurious: (2, 2, 'C4_K14', 0, 0.0),
            s_unref_np: (2, 1, 'C3N_K14', 0, 0.8),
        }
    }

    lib_max_by_mid = {'m_class1': 0.95, 'm_class2': 0.50}
    lib_hits = {'m_class1'}

    rows, counts = pxm_merge(physical_df, v2_df, custom_df, spec_map=spec_map,
                             nf_evidence=nf_evidence, lib_hits=lib_hits,
                             lib_max_by_mid=lib_max_by_mid)

    assert counts['rows'] == 2
    assert counts['shielded'] == 1, "m_class1 must be shielded by Sovereign Shield"

    # In m_class2, s_unref_np should beat s_lib_spurious because spurious library hit was damped!
    res_m2 = rows[1][1]
    assert res_m2[0] == s_lead
    assert res_m2[1] == s_unref_np, f"Expected unreferenced NP to be promoted over damped spurious library hit, got: {res_m2}"
