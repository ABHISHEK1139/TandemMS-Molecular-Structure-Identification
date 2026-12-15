"""Regression checks for the disjoint fit, protective rules, and packaged inference."""
import json

import numpy as np
import pytest

from scripts import build_isomer_kernel as builder
from scripts.evaluate_isomer_choice import fit, purge, rank, unanimity
from src.inference.isomer_choice import iso_features, iso_order


def features():
    return iso_features([0, 1, 2], np.zeros((3, 12)), [True, True, False],
                        [[1,1,0], [1,0,1], [0,1,1]], [[1,-2,3],[2,-1,4]])


def test_contrast_uses_only_different_bits_and_finite_data():
    names, x = features()
    assert np.isfinite(x).all() and x[1, names.index('fp_contrast')] > x[0, names.index('fp_contrast')]
    with pytest.raises(ValueError):
        iso_features([0,1,2], np.ones((3,8)), [True]*3, np.eye(3), [[np.nan]*3])


def test_same_formula_challenge_gate_and_leader_protection():
    names, x = features()
    args = (x, names, {'signal':1.}, [True,True,False], [0,2,1])
    assert iso_order(*args, .45) == [1,2,0]
    assert iso_order(*args, 1.) == [0,2,1]
    assert iso_order(*args, .45, locked=True) == [0,2,1]
    assert iso_order(*args, .45, swap_only=True) == [1,2,0]
    with pytest.raises(ValueError):
        iso_order(x, names, {'bad':1.}, [True]*3, [0,2,1], .45)
    with pytest.raises(ValueError):
        iso_order(x, names, {'signal':1.}, [True]*3, [0,1,1], .45)


def test_unanimity_requires_all_twelve_and_uses_tail_order():
    scores = np.ones((4,12))
    scores[0] = 0
    mask = [True,False,True,True]
    assert unanimity(scores, mask, [0,1,3,2]) == [3,1,0,2]
    scores[3,-1] = np.nan
    assert unanimity(scores, mask, [0,1,3,2]) == [2,1,3,0]
    scores[2,0] = 0
    assert unanimity(scores, mask, [0,1,3,2]) == [0,1,3,2]
    with pytest.raises(ValueError):
        unanimity(scores.T, mask, [0,1,3,2])


@pytest.mark.parametrize('old,expected', [(-1,-1), (1,3), (2,1), (29,29)])
def test_rank_preserves_absences_and_outside_candidates(old,expected):
    assert rank({'top':['a','b','c'], 'old':old}, [1,2,0]) == expected


def test_disjoint_fit_rejects_any_shared_scaffold_formula_or_candidate():
    def record(key):
        return dict(tier='D2', q=dict(key=key, stable=True, split='dev', scaffold='s'+key,
                                     formula='f'+key, candidates={key, 'c'+key}))
    held = record('held')['q']
    rows = [record(str(i)) for i in range(4)]
    rows[0]['q']['candidates'].add('cheld')
    rows[1]['q']['formula'] = 'fheld'
    rows[2]['q']['scaffold'] = 'sheld'
    assert purge(rows, [held]) == rows[3:]
    rows[3]['q']['split'] = 'lock'
    with pytest.raises(AssertionError):
        purge(rows,[held])


def test_no_dreams_fit_has_no_fingerprint_logits():
    names, x = features()
    w = fit([dict(x=x, old=2)], names, 'no_dreams')
    assert not any(n.startswith('fp_') for n in w)
    assert w['signal'] >= 0


def test_build_is_private_reproducible_and_excludes_validation_keys(tmp_path):
    if not builder.EVAL.exists() or not (builder.DEFAULT_SOURCE/'kernel-metadata.json').exists():
        pytest.skip('requires the recorded evaluation and downloaded competition parent')
    out = tmp_path/'k'
    manifest = builder.build(output=out)
    assert builder.build(output=out) == manifest
    meta = json.loads((out/'kernel-metadata.json').read_bytes())
    assert meta['is_private'] and meta['enable_gpu'] and not meta['enable_internet']
    assert len(meta['dataset_sources']) == 25 and meta['dataset_sources'][-1] == builder.D2_SOURCE
    assert manifest['changed_code_indices'] == [39] and manifest['notebook_bytes'] <= 1048576
    payload = (out/meta['code_file']).read_bytes()
    assert builder.digest(payload) == manifest['notebook_sha256']
    cells = [c['source'] for c in json.loads(payload)['cells'] if c['cell_type']=='code']
    assert len(cells) == 42
    for i, src in enumerate(cells):
        compile(src, str(i), 'exec')
    fusion = cells[39]
    assert 'ISO_WEIGHTS =' in fusion and 'iso_order(' in fusion and 'weights_only=True' in fusion
    assert 'isomer_choice' in fusion and 'mid not in _iso_locks' in fusion
    model = json.loads(builder.EVAL.read_bytes())['fits']['d2_reserved']
    assert all(k not in fusion for k in model['train_keys']+model['test_keys'])
    assert manifest['code_sha256'] in cells[-1]
    with pytest.raises(FileExistsError):
        (out/'extra').touch()
        builder.build(output=out)
