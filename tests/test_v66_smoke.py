import json
import os
import ast
import hashlib
import pytest
import pandas as pd
import numpy as np


def test_v66_files_and_metadata():
    nb_path = 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v66_kernel/casmi26-v66-canonical-tautomer-dedup.ipynb'
    meta_path = 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v66_kernel/kernel-metadata.json'

    assert os.path.isfile(nb_path), f"Notebook missing: {nb_path}"
    assert os.path.isfile(meta_path), f"Metadata missing: {meta_path}"

    with open(meta_path, encoding='utf-8') as f:
        meta = json.load(f)

    assert meta['id'] == 'abhishek6545/casmi26-apex-sota-v66-canonical-tautomer-dedup'
    assert meta['code_file'] == 'casmi26-v66-canonical-tautomer-dedup.ipynb'
    assert meta['enable_gpu'] is True
    assert meta['enable_internet'] is False
    assert "dmitriigluzdov/casmi26-pubchem-popularity-prior" in meta['dataset_sources']
    assert "metric/rdkit-2026-3-3-wheel" in meta['dataset_sources']


def test_v66_ast_validation():
    nb_path = 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v66_kernel/casmi26-v66-canonical-tautomer-dedup.ipynb'
    with open(nb_path, encoding='utf-8') as f:
        nb = json.load(f)

    for idx, cell in enumerate(nb['cells']):
        if cell['cell_type'] == 'code':
            source = ''.join(cell['source']) if isinstance(cell['source'], list) else cell['source']
            try:
                ast.parse(source)
            except SyntaxError as e:
                pytest.fail(f"AST Syntax error in Cell {idx}: {e}")


def test_v66_cell1_invariants():
    nb_path = 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v66_kernel/casmi26-v66-canonical-tautomer-dedup.ipynb'
    with open(nb_path, encoding='utf-8') as f:
        nb = json.load(f)

    c1 = ''.join(nb['cells'][1]['source']) if isinstance(nb['cells'][1]['source'], list) else nb['cells'][1]['source']
    assert 'CUSTOM = dict(w_top=0.25, w_mid=0.75, rescue=0)' in c1


def test_v66_cell8_invariants():
    nb_path = 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v66_kernel/casmi26-v66-canonical-tautomer-dedup.ipynb'
    with open(nb_path, encoding='utf-8') as f:
        nb = json.load(f)

    c8 = ''.join(nb['cells'][8]['source']) if isinstance(nb['cells'][8]['source'], list) else nb['cells'][8]['source']
    assert 'combined.mean(0)' in c8


def test_v66_cell10_depth3_and_conservative_clamp():
    nb_path = 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v66_kernel/casmi26-v66-canonical-tautomer-dedup.ipynb'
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

    assert f"assert __import__('hashlib').sha256(_physical.encode()).hexdigest() == '{sha_physical}'" in c10
    assert f"assert __import__('hashlib').sha256(_post.encode()).hexdigest() == '{sha_post}'" in c10


def test_v66_cell15_canonical_tautomer_dedup_and_reclaim():
    nb_path = 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v66_kernel/casmi26-v66-canonical-tautomer-dedup.ipynb'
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

    # 3. Formula-consistent slot reclaim verification
    # Setup candidate list with tautomer duplicates
    s_other1 = 'OCCC(=O)O'  # 3-hydroxypropanoic acid (C3H6O3, isomer of lactic acid)
    s_other2 = 'CC(=O)OCO'  # methoxymethyl formate (C3H6O3)
    s_backfill = 'OC(CO)C=O'  # 2,3-dihydroxypropanal (C3H6O3, formula-consistent)

    prim_list = [s_r, s_s, s_other1]  # s_r and s_s are tautomeric/stereoisomers
    c_s = f"{s_r};{s_s};{s_other1};{s_other2};{s_backfill}"
    v_s = c_s

    seen_k = set()
    res = []
    dedup_swaps = 0
    for s in prim_list:
        if not s: continue
        k = _to_k14(s)
        if not k or k not in seen_k:
            if k: seen_k.add(k)
            res.append(s)
            if len(res) >= 25: break

    anchor = mol_formula(res[0]) if res else None
    assert anchor == 'C3H6O3'

    if len(res) < 25:
        for extra in (c_s, v_s):
            for s in extra.split(';'):
                if not s or s in res: continue
                if anchor is not None and mol_formula(s) != anchor: continue
                k = _to_k14(s)
                if not k or k not in seen_k:
                    if k: seen_k.add(k)
                    res.append(s)
                    dedup_swaps += 1
                    if len(res) >= 25: break
            if len(res) >= 25: break

    # s_s must have been collapsed, and s_other2 + s_backfill admitted
    assert s_s not in res, "Duplicate isomer must be collapsed"
    assert s_r in res
    assert s_other1 in res
    assert s_other2 in res
    assert s_backfill in res
    assert dedup_swaps >= 1, "Dedup must reclaim slots"
    # All emitted keys must be strictly unique
    emitted_keys = [_to_k14(s) for s in res]
    assert len(emitted_keys) == len(set(emitted_keys))
