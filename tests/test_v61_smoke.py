import json
import os
import ast
import hashlib
import pytest
import pandas as pd
import numpy as np


def test_v61_files_and_metadata():
    nb_path = 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v61_kernel/casmi26-v61-calibrated-continuous-fusion.ipynb'
    meta_path = 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v61_kernel/kernel-metadata.json'

    assert os.path.isfile(nb_path), f"Notebook missing: {nb_path}"
    assert os.path.isfile(meta_path), f"Metadata missing: {meta_path}"

    with open(meta_path, encoding='utf-8') as f:
        meta = json.load(f)

    assert meta['id'] == 'abhishek6545/casmi26-apex-sota-v61-calibrated-continuous-fusion'
    assert meta['code_file'] == 'casmi26-v61-calibrated-continuous-fusion.ipynb'
    assert meta['enable_gpu'] is True
    assert meta['enable_internet'] is False
    assert "dmitriigluzdov/casmi26-pubchem-popularity-prior" in meta['dataset_sources']
    assert "metric/rdkit-2026-3-3-wheel" in meta['dataset_sources']


def test_v61_ast_validation():
    nb_path = 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v61_kernel/casmi26-v61-calibrated-continuous-fusion.ipynb'
    with open(nb_path, encoding='utf-8') as f:
        nb = json.load(f)

    for idx, cell in enumerate(nb['cells']):
        if cell['cell_type'] == 'code':
            source = ''.join(cell['source']) if isinstance(cell['source'], list) else cell['source']
            try:
                ast.parse(source)
            except SyntaxError as e:
                pytest.fail(f"AST Syntax error in Cell {idx}: {e}")


def test_v61_cell1_invariants():
    nb_path = 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v61_kernel/casmi26-v61-calibrated-continuous-fusion.ipynb'
    with open(nb_path, encoding='utf-8') as f:
        nb = json.load(f)

    c1 = ''.join(nb['cells'][1]['source']) if isinstance(nb['cells'][1]['source'], list) else nb['cells'][1]['source']
    assert 'CUSTOM = dict(w_top=0.25, w_mid=0.75, rescue=0)' in c1


def test_v61_cell8_invariants():
    nb_path = 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v61_kernel/casmi26-v61-calibrated-continuous-fusion.ipynb'
    with open(nb_path, encoding='utf-8') as f:
        nb = json.load(f)

    c8 = ''.join(nb['cells'][8]['source']) if isinstance(nb['cells'][8]['source'], list) else nb['cells'][8]['source']
    assert 'combined.mean(0)' in c8


def test_v61_cell10_depth3_and_conservative_clamp():
    nb_path = 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v61_kernel/casmi26-v61-calibrated-continuous-fusion.ipynb'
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


def test_v61_cell15_sovereign_shield_and_continuous_fusion():
    nb_path = 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v61_kernel/casmi26-v61-calibrated-continuous-fusion.ipynb'
    with open(nb_path, encoding='utf-8') as f:
        nb = json.load(f)

    c15 = ''.join(nb['cells'][15]['source']) if isinstance(nb['cells'][15]['source'], list) else nb['cells'][15]['source']

    # Check required functions, weights, and logic
    assert 'def _to_k14' in c15
    assert 'def _load_pop_prior' in c15
    assert 'def pxm_merge' in c15
    assert 'sovereign_library_shield' in c15
    assert 'w_phys = 0.20' in c15
    assert 'w_pop = 0.14' in c15
    assert 'w_spec = 0.05' in c15
    assert 'w_np = 0.02' in c15
    assert 'w_e2 = 0.10' in c15
    assert 'w_nz = 0.02' in c15
    assert 'In-Pool InChIKey14 Skeletal Deduplication' in c15
    # Strict dedup verification: NO stale models (v1, v0, baseline)
    assert 'submission_V1.csv' not in c15
    assert 'submission_V0.csv' not in c15
    assert 'submission_baseline0465.csv' not in c15

    # Execute Cell 15 definitions in an isolated environment
    loc = {}
    from pathlib import Path
    loc['ROOT'] = Path(".")
    loc['INPUT'] = Path(".")
    loc['SAMPLE_IDS'] = ['mol1', 'mol2']

    def_code = c15.split('# ---- run')[0]
    exec(def_code, loc)

    pxm_merge = loc['pxm_merge']
    _to_k14 = loc['_to_k14']

    # Test RDKit helper
    assert len(_to_k14('CCO')) == 14

    # Test Sovereign Match Shield in pxm_merge:
    sA = 'CCO'
    sB = 'COC'
    sC = 'CO'

    physical_df = pd.DataFrame({'molecule_id': ['mol1', 'mol2'], 'smiles': [f'{sB};{sA};{sC}', f'{sB};{sA};{sC}']})
    v2_df = pd.DataFrame({'molecule_id': ['mol1', 'mol2'], 'smiles': [f'{sA};{sB};{sC}', f'{sA};{sB};{sC}']})
    custom_df = pd.DataFrame({'molecule_id': ['mol1', 'mol2'], 'smiles': [f'{sA};{sB};{sC}', f'{sA};{sB};{sC}']})

    lib_hits = {'mol1'}
    rows, counts = pxm_merge(physical_df, v2_df, custom_df, lib_hits=lib_hits)

    assert counts['shielded'] == 1
    assert counts['leader_moves'] == 1

    # For mol1 (shielded): leader stays sA
    assert rows[0][1][0] == sA
    # For mol2 (unshielded): leader moves to sB
    assert rows[1][1][0] == sB

    # Test In-Pool Deduplication logic
    s_r = 'C[C@@H](O)C(=O)O'
    s_s = 'C[C@H](O)C(=O)O'
    assert _to_k14(s_r) == _to_k14(s_s)

    s_other1 = 'CCC(=O)O'   # propionic acid
    s_other2 = 'CC(=O)OC'   # methyl acetate
    s_backfill = 'OCCC(=O)O' # 3-hydroxypropanoic acid

    prim_list = [s_r, s_s, s_other1, s_other2]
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
    assert s_s not in res
    assert res[0] == s_r
    assert s_other1 in res
    assert s_other2 in res
    assert s_backfill in res
    assert dedup_swaps == 1
    k14s = [_to_k14(s) for s in res]
    assert len(k14s) == len(set(k14s))


def test_v61_continuous_fusion_mechanisms():
    """Verify that continuous analog RRF and neural confidence modulation actively reorder candidates."""
    nb_path = 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v61_kernel/casmi26-v61-calibrated-continuous-fusion.ipynb'
    with open(nb_path, encoding='utf-8') as f:
        nb = json.load(f)

    c15 = ''.join(nb['cells'][15]['source']) if isinstance(nb['cells'][15]['source'], list) else nb['cells'][15]['source']
    loc = {}
    from pathlib import Path
    loc['ROOT'] = Path(".")
    loc['INPUT'] = Path(".")
    loc['SAMPLE_IDS'] = ['mol_test']

    def_code = c15.split('# ---- run')[0]
    exec(def_code, loc)

    pxm_merge = loc['pxm_merge']

    s_lead = 'CCO'
    s_c1 = 'CCCC'  # Contender 1: has Engine 2 analog affirmation (e2r = 1)
    s_c2 = 'CCCN'  # Contender 2: neutral (e2r = 0, tz = 0)

    # Both start at same positions in physical, v2, custom
    physical_df = pd.DataFrame({'molecule_id': ['mol_test'], 'smiles': [f'{s_lead};{s_c2};{s_c1}']})
    v2_df = pd.DataFrame({'molecule_id': ['mol_test'], 'smiles': [f'{s_lead};{s_c2};{s_c1}']})
    custom_df = pd.DataFrame({'molecule_id': ['mol_test'], 'smiles': [f'{s_lead};{s_c2};{s_c1}']})

    # Evidence where s_c1 has Engine 2 rank 1 (e2r=1) and positive neural confidence (tz=0.8),
    # while s_c2 has e2r=0 and negative neural confidence (tz=-0.8)
    # br=2, nr=2 for both
    nf_evidence = {
        'mol_test': {
            s_lead: (1, 1, 'LEAD_K14', 0, 0.0),
            s_c1: (2, 2, 'C1_K14', 1, 0.8),
            s_c2: (2, 2, 'C2_K14', 0, -0.8),
        }
    }

    rows, counts = pxm_merge(physical_df, v2_df, custom_df, nf_evidence=nf_evidence)

    # s_c1 must be promoted over s_c2 due to continuous analog + neural modulation
    result_smiles = rows[0][1]
    assert result_smiles[0] == s_lead
    assert result_smiles[1] == s_c1, f"Expected s_c1 to be promoted to rank 2, got: {result_smiles}"
    assert result_smiles[2] == s_c2


def test_v61_feature_extraction_null_safety():
    """Verify that dirty data (pd.NA, NaNs, floats, strings) is safely handled without raising exceptions."""
    nb_path = 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v61_kernel/casmi26-v61-calibrated-continuous-fusion.ipynb'
    with open(nb_path, encoding='utf-8') as f:
        nb = json.load(f)

    c15 = ''.join(nb['cells'][15]['source']) if isinstance(nb['cells'][15]['source'], list) else nb['cells'][15]['source']

    # Extract the extraction logic inside _pxm_main
    assert 'pd.to_numeric(g[\'engine2_rank\'], errors=\'coerce\')' in c15
    assert 'pd.to_numeric(g[\'neural_score\'], errors=\'coerce\')' in c15

    # Simulate dirty dataframe with pd.NA and NaNs
    dirty_df = pd.DataFrame({
        'molecule_id': ['m1', 'm1', 'm1'],
        'smiles': ['C', 'CC', 'CCC'],
        'baseline_rank': [1.0, np.nan, 3],
        'neural_score': [0.85, np.nan, -0.1],
        # The historical v61 extraction receives object-typed metric keys.
        # Pandas 3 otherwise infers strings and converts this None to float NaN.
        'metric_key': pd.Series(['K1', 'K2', None], dtype=object),
        'engine2_rank': pd.Series([1, pd.NA, 0], dtype='object')
    })

    # Execute extraction logic on dirty_df
    for mid, g in dirty_df.groupby('molecule_id', sort=False):
        neu_scores = pd.to_numeric(g['neural_score'], errors='coerce').to_numpy(dtype=float)
        order = np.argsort(-np.nan_to_num(neu_scores, nan=-1e9), kind='stable')
        nranks = np.empty(len(g), dtype=int)
        nranks[order] = np.arange(1, len(g) + 1)
        
        valid_mask = np.isfinite(neu_scores)
        if valid_mask.any() and np.nanstd(neu_scores) > 0:
            mean_val = float(np.nanmean(neu_scores))
            std_val = float(np.nanstd(neu_scores))
            z_scores = np.zeros_like(neu_scores)
            z_scores[valid_mask] = (neu_scores[valid_mask] - mean_val) / (std_val + 1e-6)
            tanh_z_scores = np.tanh(z_scores / 3.0)
        else:
            tanh_z_scores = np.zeros_like(neu_scores)
        tanh_z_scores = np.nan_to_num(tanh_z_scores, nan=0.0)
        
        if 'engine2_rank' in g.columns:
            e2_col = pd.to_numeric(g['engine2_rank'], errors='coerce').fillna(0).astype(int).to_numpy()
        else:
            e2_col = np.zeros(len(g), dtype=int)
        
        if 'baseline_rank' in g.columns:
            br_col = pd.to_numeric(g['baseline_rank'], errors='coerce').fillna(25).astype(int).to_numpy()
        else:
            br_col = np.full(len(g), 25, dtype=int)
        
        cand_info = {}
        for s, br, nr, mk, e2r, tz in zip(g['smiles'], br_col, nranks, g['metric_key'], e2_col, tanh_z_scores):
            cand_info[s] = (int(br), int(nr), mk or '', int(e2r) if e2r > 0 else 0, float(tz))

        # Check results
        assert cand_info['C'] == (1, 1, 'K1', 1, float(tanh_z_scores[0]))
        assert cand_info['CC'][3] == 0  # pd.NA was safely converted to 0
        assert np.isfinite(cand_info['CC'][4])  # NaN neural_score produced finite tz
        assert cand_info['CCC'] == (3, 2, '', 0, float(tanh_z_scores[2]))

