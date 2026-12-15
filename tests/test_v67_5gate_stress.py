"""Adversarial stress and boundary tests for v67 5-gate orthogonal leader promotion."""
import json
from pathlib import Path
import pytest
import pandas as pd
import numpy as np


@pytest.fixture(scope="module")
def v67_decision():
    with open('kernels/05_baseline_private_0.290_to_0.354/kaggle_v67_kernel/casmi26-v67-5gate-leader-promotion.ipynb', encoding='utf-8') as f:
        nb = json.load(f)

    c10_src = ''.join(nb['cells'][10]['source'])
    loc = {}
    exec_code = 'from pathlib import Path\nROOT = Path(".")\nCODE = Path(".")\n' + c10_src.split("assert __import__('hashlib').sha256(_physical.encode())")[0]
    exec(exec_code, loc)

    decision_code = loc['_post']
    d_loc = {}
    exec(decision_code, d_loc)
    return d_loc['decision']


def test_5gate_all_pass(v67_decision):
    c1 = 'CC(O)C(=O)O'
    c2 = 'OCCC(=O)O'
    control = [c1, c2] + [f'C{i}H{2*i}O' for i in range(4, 27)]
    listed = pd.DataFrame({
        'smiles': control,
        'neural_ok': [True] * len(control),
        'processed': [True] * len(control),
        'neural_score': [0.1] * len(control),
        'library_max': [0.0] * len(control),
    })
    listed.loc[listed['smiles'] == c2, 'neural_score'] = 0.95
    listed.loc[listed['smiles'] == control[2], 'neural_score'] = 0.80
    listed.loc[listed['smiles'] == c1, 'neural_score'] = 0.40

    class MockFrag:
        BASELINE_CFG = {}
        def score_molecule(self, spec, cands, cfg=None, cache=None):
            return [0.20 if s == c1 else 0.35 if s == c2 else 0.10 for s in cands]

    query = pd.DataFrame({
        'ms2_mzs': [[100.0, 150.0, 200.0, 250.0, 300.0]],
        'ms2_normalized_intensities': [[1.0, 0.8, 0.6, 0.4, 0.2]],
        'collision_energy_ev': [30.0],
        'adduct': ['[M+H]+'],
        'ionization_mode': ['positive']
    })
    query = pd.concat([query, query], ignore_index=True)

    res, diag = v67_decision('m_pass', control, listed, None, query, {}, MockFrag(), {}, allow_tail=False, allow_top=True)
    assert diag.get('top1_changed') is True
    assert diag.get('reason') == 'orthogonal_5gate_leader_promotion'
    assert res[0] == c2
    assert res[1] == c1


def test_5gate_gate1_class1_query_rejected(v67_decision):
    c1 = 'CC(O)C(=O)O'
    c2 = 'OCCC(=O)O'
    control = [c1, c2] + [f'C{i}H{2*i}O' for i in range(4, 27)]
    listed = pd.DataFrame({
        'smiles': control,
        'neural_ok': [True] * len(control),
        'processed': [True] * len(control),
        'neural_score': [0.1] * len(control),
        'library_max': [0.92] * len(control),  # lib >= 0.85
    })
    listed.loc[listed['smiles'] == c2, 'neural_score'] = 0.95
    listed.loc[listed['smiles'] == c1, 'neural_score'] = 0.40

    class MockFrag:
        BASELINE_CFG = {}
        def score_molecule(self, spec, cands, cfg=None, cache=None):
            return [0.20 if s == c1 else 0.35 if s == c2 else 0.10 for s in cands]

    query = pd.DataFrame({
        'ms2_mzs': [[100.0, 150.0, 200.0, 250.0, 300.0]],
        'ms2_normalized_intensities': [[1.0, 0.8, 0.6, 0.4, 0.2]],
        'collision_energy_ev': [30.0],
        'adduct': ['[M+H]+'],
        'ionization_mode': ['positive']
    })
    query = pd.concat([query, query], ignore_index=True)

    res, diag = v67_decision('m_g1', control, listed, None, query, {}, MockFrag(), {}, allow_tail=False, allow_top=True)
    assert diag.get('top1_changed') is False
    assert res[0] == c1


def test_5gate_gate2_formula_mismatch_rejected(v67_decision):
    c1 = 'CC(O)C(=O)O'
    c2_diff_formula = 'CCCC'  # C4H10 != C3H6O3
    control = [c1, c2_diff_formula] + [f'C{i}H{2*i}O' for i in range(4, 27)]
    listed = pd.DataFrame({
        'smiles': control,
        'neural_ok': [True] * len(control),
        'processed': [True] * len(control),
        'neural_score': [0.1] * len(control),
        'library_max': [0.0] * len(control),
    })
    listed.loc[listed['smiles'] == c2_diff_formula, 'neural_score'] = 0.95
    listed.loc[listed['smiles'] == c1, 'neural_score'] = 0.40

    class MockFrag:
        BASELINE_CFG = {}
        def score_molecule(self, spec, cands, cfg=None, cache=None):
            return [0.20 if s == c1 else 0.35 if s == c2_diff_formula else 0.10 for s in cands]

    query = pd.DataFrame({
        'ms2_mzs': [[100.0, 150.0, 200.0, 250.0, 300.0]],
        'ms2_normalized_intensities': [[1.0, 0.8, 0.6, 0.4, 0.2]],
        'collision_energy_ev': [30.0],
        'adduct': ['[M+H]+'],
        'ionization_mode': ['positive']
    })
    query = pd.concat([query, query], ignore_index=True)

    res, diag = v67_decision('m_g2', control, listed, None, query, {}, MockFrag(), {}, allow_tail=False, allow_top=True)
    assert diag.get('top1_changed') is False
    assert res[0] == c1


def test_5gate_gate3_low_margin_rejected(v67_decision):
    c1 = 'CC(O)C(=O)O'
    c2 = 'OCCC(=O)O'
    control = [c1, c2] + [f'C{i}H{2*i}O' for i in range(4, 27)]
    listed = pd.DataFrame({
        'smiles': control,
        'neural_ok': [True] * len(control),
        'processed': [True] * len(control),
        'neural_score': [0.1] * len(control),
        'library_max': [0.0] * len(control),
    })
    listed.loc[listed['smiles'] == c2, 'neural_score'] = 0.95
    listed.loc[listed['smiles'] == c1, 'neural_score'] = 0.40

    class MockFragLowMargin:
        BASELINE_CFG = {}
        def score_molecule(self, spec, cands, cfg=None, cache=None):
            return [0.30 if s == c1 else 0.35 if s == c2 else 0.10 for s in cands]  # margin = 0.05 < 0.080

    query = pd.DataFrame({
        'ms2_mzs': [[100.0, 150.0, 200.0, 250.0, 300.0]],
        'ms2_normalized_intensities': [[1.0, 0.8, 0.6, 0.4, 0.2]],
        'collision_energy_ev': [30.0],
        'adduct': ['[M+H]+'],
        'ionization_mode': ['positive']
    })
    query = pd.concat([query, query], ignore_index=True)

    res, diag = v67_decision('m_g3', control, listed, None, query, {}, MockFragLowMargin(), {}, allow_tail=False, allow_top=True)
    assert diag.get('top1_changed') is False
    assert res[0] == c1


def test_5gate_gate4_neural_not_preferred_rejected(v67_decision):
    c1 = 'CC(O)C(=O)O'
    c2 = 'OCCC(=O)O'
    control = [c1, c2] + [f'C{i}H{2*i}O' for i in range(4, 27)]
    listed = pd.DataFrame({
        'smiles': control,
        'neural_ok': [True] * len(control),
        'processed': [True] * len(control),
        'neural_score': [0.1] * len(control),
        'library_max': [0.0] * len(control),
    })
    listed.loc[listed['smiles'] == c2, 'neural_score'] = 0.95
    listed.loc[listed['smiles'] == c1, 'neural_score'] = 0.90  # nr_c1 = 2 < 3

    class MockFrag:
        BASELINE_CFG = {}
        def score_molecule(self, spec, cands, cfg=None, cache=None):
            return [0.20 if s == c1 else 0.35 if s == c2 else 0.10 for s in cands]

    query = pd.DataFrame({
        'ms2_mzs': [[100.0, 150.0, 200.0, 250.0, 300.0]],
        'ms2_normalized_intensities': [[1.0, 0.8, 0.6, 0.4, 0.2]],
        'collision_energy_ev': [30.0],
        'adduct': ['[M+H]+'],
        'ionization_mode': ['positive']
    })
    query = pd.concat([query, query], ignore_index=True)

    res, diag = v67_decision('m_g4', control, listed, None, query, {}, MockFrag(), {}, allow_tail=False, allow_top=True)
    assert diag.get('top1_changed') is False
    assert res[0] == c1
