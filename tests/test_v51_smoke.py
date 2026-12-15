import json
import os
import ast
import hashlib
import pytest
import pandas as pd
import numpy as np


def test_v51_files_and_metadata():
    nb_path = 'kernels/04_strong_private_0.355_to_0.359/kaggle_v51_kernel/casmi26-v51-sovereign-dedup-docprior.ipynb'
    meta_path = 'kernels/04_strong_private_0.355_to_0.359/kaggle_v51_kernel/kernel-metadata.json'

    assert os.path.isfile(nb_path), f"Notebook missing: {nb_path}"
    assert os.path.isfile(meta_path), f"Metadata missing: {meta_path}"

    with open(meta_path, encoding='utf-8') as f:
        meta = json.load(f)

    assert meta['id'] == 'abhishek6545/casmi26-apex-sota-v51-sovereign-dedup-docprior'
    assert meta['code_file'] == 'casmi26-v51-sovereign-dedup-docprior.ipynb'
    assert meta['enable_gpu'] is True
    assert meta['enable_internet'] is False
    assert "dmitriigluzdov/casmi26-pubchem-popularity-prior" in meta['dataset_sources']
    assert "metric/rdkit-2026-3-3-wheel" in meta['dataset_sources']


def test_v51_ast_validation():
    nb_path = 'kernels/04_strong_private_0.355_to_0.359/kaggle_v51_kernel/casmi26-v51-sovereign-dedup-docprior.ipynb'
    with open(nb_path, encoding='utf-8') as f:
        nb = json.load(f)

    for idx, cell in enumerate(nb['cells']):
        if cell['cell_type'] == 'code':
            source = ''.join(cell['source']) if isinstance(cell['source'], list) else cell['source']
            try:
                ast.parse(source)
            except SyntaxError as e:
                pytest.fail(f"AST Syntax error in Cell {idx}: {e}")


def test_v51_cell1_invariants():
    nb_path = 'kernels/04_strong_private_0.355_to_0.359/kaggle_v51_kernel/casmi26-v51-sovereign-dedup-docprior.ipynb'
    with open(nb_path, encoding='utf-8') as f:
        nb = json.load(f)

    c1 = ''.join(nb['cells'][1]['source']) if isinstance(nb['cells'][1]['source'], list) else nb['cells'][1]['source']
    assert 'CUSTOM = dict(w_top=0.25, w_mid=0.75, rescue=0)' in c1


def test_v51_cell8_invariants():
    nb_path = 'kernels/04_strong_private_0.355_to_0.359/kaggle_v51_kernel/casmi26-v51-sovereign-dedup-docprior.ipynb'
    with open(nb_path, encoding='utf-8') as f:
        nb = json.load(f)

    c8 = ''.join(nb['cells'][8]['source']) if isinstance(nb['cells'][8]['source'], list) else nb['cells'][8]['source']
    assert 'combined.mean(0)' in c8


def test_v51_cell10_depth3_and_conservative_clamp():
    nb_path = 'kernels/04_strong_private_0.355_to_0.359/kaggle_v51_kernel/casmi26-v51-sovereign-dedup-docprior.ipynb'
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


def test_v51_cell15_sovereign_shield_and_dedup():
    nb_path = 'kernels/04_strong_private_0.355_to_0.359/kaggle_v51_kernel/casmi26-v51-sovereign-dedup-docprior.ipynb'
    with open(nb_path, encoding='utf-8') as f:
        nb = json.load(f)

    c15 = ''.join(nb['cells'][15]['source']) if isinstance(nb['cells'][15]['source'], list) else nb['cells'][15]['source']

    # Check required functions and logic
    assert 'def _to_formula' in c15
    assert 'def _to_k14' in c15
    assert 'def _load_pop_prior' in c15
    assert 'def pxm_merge' in c15
    assert 'sovereign_library_shield' in c15
    assert 'w_pop = 0.14' in c15
    assert 'w_spec = 0.05' in c15
    assert 'w_np = 0.02' in c15
    assert 'In-Pool InChIKey14 Skeletal Deduplication' in c15

    # Execute Cell 15 definitions in an isolated environment
    loc = {}
    from pathlib import Path
    loc['ROOT'] = Path(".")
    loc['INPUT'] = Path(".")
    loc['SAMPLE_IDS'] = ['mol1', 'mol2']

    # Extract up to definitions
    def_code = c15.split('# ---- run')[0]
    exec(def_code, loc)

    pxm_merge = loc['pxm_merge']
    _to_k14 = loc['_to_k14']
    _to_formula = loc['_to_formula']

    # Test RDKit helpers
    assert len(_to_k14('CCO')) == 14
    assert _to_formula('CCO') == 'C2H6O'

    # Test Sovereign Match Shield in pxm_merge:
    # Candidate SMILES:
    # sA = ethanol ('CCO'), sB = dimethyl ether ('COC'), sC = methanol ('CO')
    sA = 'CCO'
    sB = 'COC'
    sC = 'CO'

    # Mol 1: Protected by lib_hits (authentic library hit). Physical wants to promote sB over sA.
    # Expected: Rank 1 stays sA (shielded).
    # Mol 2: Not in lib_hits. Physical promotes sB over sA.
    # Expected: Rank 1 becomes sB.
    physical_df = pd.DataFrame({'molecule_id': ['mol1', 'mol2'], 'smiles': [f'{sB};{sA};{sC}', f'{sB};{sA};{sC}']})
    v2_df = pd.DataFrame({'molecule_id': ['mol1', 'mol2'], 'smiles': [f'{sA};{sB};{sC}', f'{sA};{sB};{sC}']})
    custom_df = pd.DataFrame({'molecule_id': ['mol1', 'mol2'], 'smiles': [f'{sA};{sB};{sC}', f'{sA};{sB};{sC}']})

    lib_hits = {'mol1'}
    rows, counts = pxm_merge(physical_df, v2_df, custom_df, lib_hits=lib_hits)

    assert counts['shielded'] == 1
    assert counts['leader_moves'] == 1

    # For mol1 (shielded): leader is sA
    assert rows[0][1][0] == sA
    # For mol2 (unshielded): leader is sB
    assert rows[1][1][0] == sB

    # Test In-Pool Deduplication logic
    # Stereoisomers: (R)-lactic acid and (S)-lactic acid share the same InChIKey14
    s_r = 'C[C@@H](O)C(=O)O'
    s_s = 'C[C@H](O)C(=O)O'
    assert _to_k14(s_r) == _to_k14(s_s)
    k14_lac = _to_k14(s_r)

    s_other1 = 'CCC(=O)O'   # propionic acid
    s_other2 = 'CC(=O)OC'   # methyl acetate
    s_backfill = 'OCCC(=O)O' # 3-hydroxypropanoic acid

    prim_list = [s_r, s_s, s_other1, s_other2]
    c_s = f"{s_r};{s_s};{s_other1};{s_other2};{s_backfill}"
    v_s = c_s

    # Run deduplication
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

    # In-pool backfill strictly from c and v
    if len(res) < 25:
        for extra in (c_s, v_s):
            for s in extra.split(';'):
                if not s or s in res: continue
                k = _to_k14(s)
                if not k or k not in seen_k:
                    if k: seen_k.add(k)
                    res.append(s)
                    dedup_swaps += 1
                    if len(res) >= 25: break
            if len(res) >= 25: break

    # Assertions on dedup:
    # 1. s_s was deduplicated out because it has same InChIKey14 as s_r
    assert s_s not in res
    assert res[0] == s_r
    assert s_other1 in res
    assert s_other2 in res
    # 2. s_backfill was brought in to fill the slot vacated by s_s
    assert s_backfill in res
    assert dedup_swaps == 1
    # 3. All items have unique InChIKey14
    k14s = [_to_k14(s) for s in res]
    assert len(k14s) == len(set(k14s))
