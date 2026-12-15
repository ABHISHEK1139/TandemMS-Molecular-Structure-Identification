"""Regression checks for the offline Iter17 control and the paired ranking audit."""
import json

import pytest

from scripts import build_iter17_kernel as builder
from scripts.evaluate_iter17_np import challenger, compare, moves


def test_untouched_code_and_pins(tmp_path):
    if not (builder.DEFAULT_SOURCE / 'kernel-metadata.json').exists():
        pytest.skip('downloaded public notebook unavailable')
    out = tmp_path / 'build'
    manifest = builder.build(output=out)
    assert manifest == builder.build(output=out)
    meta = json.loads((out / 'kernel-metadata.json').read_bytes())
    payload = (out / meta['code_file']).read_bytes()
    assert builder.digest(payload) == manifest['notebook_sha256']
    assert meta['is_private'] and meta['enable_gpu'] and not meta['enable_internet']
    assert len(meta['dataset_sources']) == 24 and len(meta['kernel_sources']) == 1
    code = [c for c in json.loads(payload)['cells'] if c['cell_type'] == 'code']
    assert len(code) == 42 and all(not c['outputs'] for c in code)
    assert code[-1]['source'] == builder.RECEIPT
    assert builder.check_cells(code[:-1])[0] == manifest['cell_sha256']
    code[0], code[1] = code[1], code[0]
    with pytest.raises(ValueError, match='order'):
        builder.check_cells(code[:-1])
    with pytest.raises(FileExistsError):
        (out / 'other').touch()
        builder.build(output=out)


def test_changed_mounted_sources_are_rejected(tmp_path):
    meta = {k: [] for k in builder.SOURCES}
    meta['id'] = builder.SOURCE
    (tmp_path / 'kernel-metadata.json').write_text(json.dumps(meta))
    with pytest.raises(ValueError, match='mounts'):
        builder.build(tmp_path, tmp_path / 'unused')


def run_receipt(tmp_path, body, expected=None):
    source = builder.RECEIPT.replace("'/kaggle/working'", repr(str(tmp_path)))
    submission = tmp_path / 'submission.csv'
    submission.write_bytes(('molecule_id,smiles\n' + body).encode())
    original = submission.read_bytes()
    (tmp_path / 'sample_submission.csv').write_text('molecule_id,smiles\na,C\nb,C\n')
    exec(source, dict(COMP=tmp_path, IS_RERUN=False, _v66ag_n_analog=2,
                      _v66ag_artifact={'sha256': expected or builder.digest(original)}))
    assert submission.read_bytes() == original
    return json.loads((tmp_path / 'v162_integrity.json').read_bytes())


def test_receipt_is_prediction_neutral(tmp_path):
    receipt = run_receipt(tmp_path, 'b,CO;CCO\na,C\n')
    assert receipt['source_digest'] == builder.CODE_SHA
    assert receipt['sizes'] == {'1': 1, '2': 1}
    assert receipt['e160']['status'] is None


@pytest.mark.parametrize('body', ['a,CO\na,C\n', 'a,CO\nc,C\n', 'a,CO;\nb,C\n',
                                  'a,CO\nb,' + ';'.join(['C']*26) + '\n'])
def test_invalid_submission_rejected(tmp_path, body):
    with pytest.raises(AssertionError):
        run_receipt(tmp_path, body)


def test_changed_submission_rejected(tmp_path):
    with pytest.raises(AssertionError):
        run_receipt(tmp_path, 'a,CC\nb,C\n', expected='x')


def test_challenger_requires_four_finite_wins_and_distinct_key():
    top = ['CCO', 'COC', 'CCCCO']
    raw = [[.1]*4, [.2]*4, [.9]*4]
    assert challenger(top, ['a','b','c'], raw)[2] == 1
    assert challenger(top, ['a','a','c'], raw) is None
    for x in [None, .1, 0, float('nan')]:
        raw[1][-1] = x
        assert challenger(top, ['a','b','c'], raw) is None


def test_selection_cap_and_blind_eligibility():
    choices = [dict(mid=str(i), pick=(i, 0., 1), blind=i % 2 == 0) for i in range(30)]
    assert set(moves(choices, True)) == {str(i) for i in range(0,30,2)}
    assert set(moves(choices, False)) == {str(i) for i in range(15,30)}


def test_move_to_front_prices_second_place_displacement():
    rows = [dict(mid='x', ordered_official_keys=['a','b','c'], truth_official_key14='b',
                 baseline_rank=2, eligible=True, raw_identity_changed=False)]
    summary = compare(rows, {'x': 2})['all']
    assert summary['rank1_damage'] == 0 and summary['any_truth_rank_damage'] == 1
    assert summary['delta_MRR@25'] == pytest.approx(1/3 - 1/2)
