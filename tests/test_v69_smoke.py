import json
import os
import ast
import hashlib
import pytest
import pandas as pd
import numpy as np


def test_v69_files_and_metadata():
    nb_path = 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v69_kernel/casmi26-v69-neural-ensemble-hedged.ipynb'
    meta_path = 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v69_kernel/kernel-metadata.json'

    assert os.path.isfile(nb_path), f"Notebook missing: {nb_path}"
    assert os.path.isfile(meta_path), f"Metadata missing: {meta_path}"

    with open(meta_path, encoding='utf-8') as f:
        meta = json.load(f)

    assert meta['id'] == 'abhishek6545/casmi26-apex-sota-v69-neural-ensemble-hedged'
    assert meta['code_file'] == 'casmi26-v69-neural-ensemble-hedged.ipynb'
    assert meta['enable_gpu'] is True
    assert meta['enable_internet'] is False
    assert "bgunshui/casmi26-scorer-train-public" in meta['kernel_sources']
    assert "dmitriigluzdov/casmi26-pubchem-popularity-prior" in meta['dataset_sources']
    assert "metric/rdkit-2026-3-3-wheel" in meta['dataset_sources']


def test_v69_ast_validation():
    nb_path = 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v69_kernel/casmi26-v69-neural-ensemble-hedged.ipynb'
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


def test_v69_cell1_invariants():
    nb_path = 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v69_kernel/casmi26-v69-neural-ensemble-hedged.ipynb'
    with open(nb_path, encoding='utf-8') as f:
        nb = json.load(f)

    c1 = ''.join(nb['cells'][1]['source']) if isinstance(nb['cells'][1]['source'], list) else nb['cells'][1]['source']
    assert 'CUSTOM = dict(w_top=0.25, w_mid=0.75, rescue=0)' in c1
    assert 'PIN_OLD_LEADER = True' in c1
    assert 'OUTSIDER_FILL = True' in c1
    assert 'LIB_HIT_GATE = 0.87' in c1


def test_v69_cell15_hedged_pinning():
    nb_path = 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v69_kernel/casmi26-v69-neural-ensemble-hedged.ipynb'
    with open(nb_path, encoding='utf-8') as f:
        nb = json.load(f)

    c15 = ''.join(nb['cells'][15]['source']) if isinstance(nb['cells'][15]['source'], list) else nb['cells'][15]['source']

    # Execute Cell 15 definitions
    loc = {}
    from pathlib import Path
    loc['ROOT'] = Path(".")
    loc['INPUT'] = Path(".")
    loc['SAMPLE_IDS'] = ['m1']
    loc['POP_W'] = 0.10
    loc['SPEC_W'] = 0.05
    loc['NP_W'] = 0.02
    loc['LIB_HIT_GATE'] = 0.87
    loc['PIN_OLD_LEADER'] = True

    def_code = c15.split('# ---- run')[0]
    exec(def_code, loc)

    pxm_merge = loc['pxm_merge']

    # Test Hedged Leader Pinning: when physical moves leader from v[0] to p[0],
    # if secondary scoring pushes v[0] below rank 2, pinning must restore v[0] to rank 2!
    s_lead_phys = 'CC(=O)O'
    s_lead_old = 'CCC(=O)O'
    s_other1 = 'CCCC(=O)O'
    s_other2 = 'CCCCC(=O)O'

    # p has s_other1 at rank 2 (index 1), so w_phys gives s_other1 an advantage over s_lead_old
    p_df = pd.DataFrame({'molecule_id': ['m1'], 'smiles': [f"{s_lead_phys};{s_other1};{s_lead_old};{s_other2}"]})
    v_df = pd.DataFrame({'molecule_id': ['m1'], 'smiles': [f"{s_lead_old};{s_lead_phys};{s_other1};{s_other2}"]})
    # c has s_other1 before s_lead_old in secondary ranks
    c_df = pd.DataFrame({'molecule_id': ['m1'], 'smiles': [f"{s_lead_old};{s_lead_phys};{s_other1};{s_other2}"]})

    # Give s_other1 an evidence advantage so it ranks ahead of s_lead_old in rest
    nf_evidence = {
        'm1': {
            s_lead_old: (5, 5, 'k_old'),
            s_other1: (1, 1, 'k_other1')
        }
    }

    rows, counts = pxm_merge(p_df, v_df, c_df, nf_evidence=nf_evidence)
    assert counts['leader_moves'] == 1, "Leader move must trigger"
    assert counts['old_leader_pinned'] == 1, "Old leader must be pinned to Rank 2"
    cand_list = rows[0][1]
    assert cand_list[0] == s_lead_phys, "Rank 1 must be physical leader"
    assert cand_list[1] == s_lead_old, "Rank 2 must be pinned old consensus leader"

