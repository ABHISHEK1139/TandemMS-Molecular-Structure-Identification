"""Build v36/v37/v38 decomposition kernels from the 0.451 (v32) notebook.

v33 scored 0.447 vs v32's 0.451 (-0.004). It bundled three mechanisms on top of v32:
  A. dual-gate PubChem promotion: `or (rel > 130.0 and pop_top >= 2.5)` added in cell 23
  B. enhanced E2R2 runner-up hedge (dual-mode e2r2_row) in cell 35
  C. sovereign match shield (lib_max >= 0.90 forces library top to rank 1) in cell 35
  (v34 added consensus tail backfill + hybrid co-rerank in cell 25 and scored the same 0.447)

Single-mechanism variants (each = v32 + exactly one change):
  v36 = v32 + C only (shield as a standalone post-pass cell appended after cell 35)
  v37 = v32 + B only (cell 35 := enhanced e2r2_row, shield block removed)
  v38 = v32 + A only (cell 23 := v33b cell 23, cell 35 unchanged from v32)

Run: python scripts/build_decomp_kernels.py
"""
import json
import os
import sys

sys.stdout.reconfigure(encoding='utf-8', errors='replace')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V32_DIR = os.path.join(ROOT, 'kernels/03_frontier_private_0.360_to_0.364/kaggle_v32_kernel')
V33B_NB = os.path.join(ROOT, 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v33b_kernel', 'casmi26-v33.ipynb')

with open(os.path.join(V32_DIR, 'casmi26-v32.ipynb'), encoding='utf-8') as f:
    nb32 = json.load(f)
with open(os.path.join(V32_DIR, 'kernel-metadata.json'), encoding='utf-8') as f:
    meta32 = json.load(f)
with open(V33B_NB, encoding='utf-8') as f:
    nb33 = json.load(f)

c32 = nb32['cells']
c33 = nb33['cells']
assert len(c32) == 36 and len(c33) == 36


def text(cell):
    return ''.join(cell.get('source', []))


def make_code_cell(src):
    return {
        'cell_type': 'code',
        'execution_count': None,
        'metadata': {},
        'outputs': [],
        'source': src.splitlines(keepends=True),
    }


def replace_exact(s, old, new, tag):
    n = s.count(old)
    assert n == 1, '%s: expected exactly 1 occurrence, found %d' % (tag, n)
    return s.replace(old, new)


# ---------------------------------------------------------------- v37 surgery
v37_cell35 = text(c33[35])
assert v37_cell35.count('if changed or shield_count > 0:') == 2, 'expected 2 commit sites'

v37_cell35 = replace_exact(
    v37_cell35,
    '# ---- Enhanced E2R2: engine-2 rank-2 insert & metric runner-up hedge + Sovereign Match Shield ----',
    '# ---- v37 ISOLATION: enhanced E2R2 dual-mode (top-1 insert + runner-up hedge) only; no shield, no dual-gate ----',
    'v37 header')

v37_cell35 = replace_exact(
    v37_cell35,
    '    """Apply enhanced e2r2_row to every row of submission.csv, then apply Sovereign Match Shield."""',
    '    """Apply enhanced e2r2_row to every row of submission.csv."""',
    'v37 docstring')

SHIELD_BLOCK = """    # Apply Sovereign Match Shield (lib_max >= 0.90)
    base_dict = scope.get('BASE') if isinstance(scope.get('BASE'), dict) else {}
    shield_count = 0
    final_rows = []
    for mid, s in rows:
        _mid = str(mid)
        b_info = base_dict.get(_mid) or base_dict.get(mid) or (base_dict.get(int(_mid)) if _mid.isdigit() else None)
        if b_info and len(b_info) > 2:
            b_smis = b_info[0] if len(b_info) > 0 else []
            lib_max = float(b_info[2]) if len(b_info) > 2 else 0.0
            if lib_max >= 0.90 and b_smis:
                lib_top = b_smis[0]
                lib_key = key(lib_top)
                toks = s.split(';')
                if lib_key is not None and toks and toks[0] != 'CCO':
                    cur_keys = [key(t) for t in toks]
                    if cur_keys[0] != lib_key:
                        rest = [t for t, k in zip(toks, cur_keys) if k != lib_key]
                        toks = ([lib_top] + rest)[:25]
                        s = ';'.join(toks)
                        shield_count += 1
        final_rows.append((mid, s))

    result = pd.DataFrame(final_rows, columns=['molecule_id', 'smiles'])
"""
v37_cell35 = replace_exact(
    v37_cell35, SHIELD_BLOCK,
    "    result = pd.DataFrame(rows, columns=['molecule_id', 'smiles'])\n",
    'v37 shield block removal')

v37_cell35 = replace_exact(v37_cell35,
                           "mode='enhanced_rank2_runner_up_sovereign'",
                           "mode='enhanced_rank2_runner_up'", 'v37 mode')
v37_cell35 = replace_exact(v37_cell35,
                           "runner_up_inserted=tags['runner_up_inserted'], sovereign_shielded=shield_count,",
                           "runner_up_inserted=tags['runner_up_inserted'],", 'v37 stats')
v37_cell35 = v37_cell35.replace('if changed or shield_count > 0:', 'if changed:')
v37_cell35 = v37_cell35.replace(
    "    print(f'SOVEREIGN_SHIELD_APPLIED {shield_count} rows secured at rank 1', flush=True)\n", '')

assert 'shield_count' not in v37_cell35, 'v37 still references shield_count'
assert 'SOVEREIGN_SHIELD_APPLIED' not in v37_cell35
assert 'runner_up_inserted' in v37_cell35
assert "mode='enhanced_rank2_runner_up'," in v37_cell35
assert 'top 5 candidates' in v37_cell35  # the dual-mode docstring survived

# ---------------------------------------------------------------- v36 shield cell
SHIELD_CELL_SRC = '''# ---- v36 ISOLATION: sovereign match shield standalone (lib_max >= 0.90 forces library top to rank 1) ----
# Mechanism extracted verbatim from the v33 bundle. Runs AFTER the original E2R2 pass on submission.csv.
import hashlib as _sh_hashlib
import json as _sh_json
import os as _sh_os
import sys as _sh_sys
import traceback as _sh_tb
import pandas as _sh_pd

_SH_STRICT = not bool(globals().get('IS_RERUN', True))
_sh_base_bytes = None
try:
    with open('submission.csv', 'rb') as _sh_f:
        _sh_base_bytes = _sh_f.read()
    print('SHIELD reads', _sh_os.path.abspath('submission.csv'), len(_sh_base_bytes), 'bytes', flush=True)
    _sh_base = _sh_pd.read_csv('submission.csv', dtype=str, keep_default_na=False)
    _sh_sample = _sh_pd.read_csv(_sh_os.path.join(COMP, 'sample_submission.csv'), dtype=str, keep_default_na=False)
    _sh_key = e2r2_make_key(metric_identity)
    _sh_bd = BASE if isinstance(BASE, dict) else {}
    _sh_rows, _sh_count = [], 0
    for _mid, _s in zip(_sh_base.molecule_id, _sh_base.smiles):
        _mid_s = str(_mid)
        _b = _sh_bd.get(_mid_s) or _sh_bd.get(_mid) or (_sh_bd.get(int(_mid_s)) if _mid_s.isdigit() else None)
        _s2 = _s
        if _b and len(_b) > 2:
            _b_smis, _lib_max = _b[0], float(_b[2])
            if _lib_max >= 0.90 and _b_smis:
                _lib_top = _b_smis[0]
                _lib_key = _sh_key(_lib_top)
                _toks = _s.split(';')
                if _lib_key is not None and _toks and _toks[0] != 'CCO':
                    _cur = [_sh_key(t) for t in _toks]
                    if _cur[0] != _lib_key:
                        _rest = [t for t, k in zip(_toks, _cur) if k != _lib_key]
                        _s2 = ';'.join(([_lib_top] + _rest)[:25])
                        _sh_count += 1
        _sh_rows.append((_mid, _s2))
    _sh_out = _sh_pd.DataFrame(_sh_rows, columns=['molecule_id', 'smiles'])
    assert list(_sh_out.molecule_id) == list(_sh_base.molecule_id)
    assert len(_sh_out) == len(_sh_sample) and _sh_out.molecule_id.is_unique
    assert set(_sh_out.molecule_id) == set(_sh_sample.molecule_id)
    assert _sh_out.smiles.notna().all() and (_sh_out.smiles.str.strip() != '').all()
    assert _sh_out.smiles.map(lambda v: 1 <= len(v.split(';')) <= 25).all()
    _sh_changed = int(sum(a != b for a, b in zip(_sh_out.smiles, _sh_base.smiles)))
    _sh_new_bytes = _sh_base_bytes
    if _sh_changed:
        _sh_out.to_csv('submission_shield.tmp.csv', index=False)
        _sh_back = _sh_pd.read_csv('submission_shield.tmp.csv', dtype=str, keep_default_na=False)
        assert list(_sh_back.smiles) == list(_sh_out.smiles)
        with open('submission_shield.tmp.csv', 'rb') as _sh_f:
            _sh_new_bytes = _sh_f.read()
        _sh_os.replace('submission_shield.tmp.csv', 'submission.csv')
    _sh_stats = dict(mechanism='sovereign_shield_standalone', lib_tau=0.90, is_rerun=not _SH_STRICT,
                     rows=len(_sh_base), shielded=_sh_count, changed_rows=_sh_changed,
                     base_sha256=_sh_hashlib.sha256(_sh_base_bytes).hexdigest(),
                     submission_sha256=_sh_hashlib.sha256(_sh_new_bytes).hexdigest())
    with open('shield_stats.json', 'w') as _sh_f:
        _sh_f.write(_sh_json.dumps(dict(_sh_stats, status='applied'), indent=1) + '\\n')
    print('SOVEREIGN_SHIELD_APPLIED', _sh_json.dumps(_sh_stats), flush=True)
except Exception as _sh_exc:
    if _SH_STRICT:
        raise
    _sh_state = 'not read'
    if _sh_base_bytes is not None:
        try:
            _sh_now = None
            if _sh_os.path.isfile('submission.csv'):
                with open('submission.csv', 'rb') as _sh_f:
                    _sh_now = _sh_f.read()
            if _sh_now != _sh_base_bytes:
                with open('submission.csv', 'wb') as _sh_f:
                    _sh_f.write(_sh_base_bytes)
            _sh_state = 'untouched' if _sh_now == _sh_base_bytes else 'restored'
        except Exception as _sh_exc2:
            _sh_state = f'RESTORE FAILED {_sh_exc2!r}'
    try:
        if _sh_os.path.exists('submission_shield.tmp.csv'):
            _sh_os.remove('submission_shield.tmp.csv')
        with open('shield_stats.json', 'w') as _sh_f:
            _sh_f.write(_sh_json.dumps(dict(status='failed', submission=_sh_state,
                                            error=f'{type(_sh_exc).__name__}: {_sh_exc}'[:500])) + '\\n')
    except Exception:
        pass
    try:
        print('!' * 100, flush=True)
        print(f'SHIELD_FAILED {type(_sh_exc).__name__}: {_sh_exc} | submission.csv {_sh_state}', flush=True)
        _sh_tb.print_exc(file=_sh_sys.stdout)
        print('!' * 100, flush=True)
    except Exception:
        print('SHIELD_FAILED (error report failed)', flush=True)
'''

# ---------------------------------------------------------------- assemble
variants = {}

cells36 = [json.loads(json.dumps(c)) for c in c32] + [make_code_cell(SHIELD_CELL_SRC)]
variants['v36'] = dict(
    cells=cells36,
    meta=dict(meta32, id='abhishek6545/casmi26-apex-sota-v36-shield',
              title='CASMI26 Apex SOTA v36 Shield-Only', code_file='casmi26-v36.ipynb'),
    dir='kernels/05_baseline_private_0.290_to_0.354/kaggle_v36_kernel', nbname='casmi26-v36.ipynb')

cells37 = [json.loads(json.dumps(c)) for c in c32]
cells37[35] = make_code_cell(v37_cell35)
variants['v37'] = dict(
    cells=cells37,
    meta=dict(meta32, id='abhishek6545/casmi26-apex-sota-v37-hedge',
              title='CASMI26 Apex SOTA v37 Hedge', code_file='casmi26-v37.ipynb'),
    dir='kernels/04_strong_private_0.355_to_0.359/kaggle_v37_kernel', nbname='casmi26-v37.ipynb')

cells38 = [json.loads(json.dumps(c)) for c in c32]
cells38[23] = json.loads(json.dumps(c33[23]))
variants['v38'] = dict(
    cells=cells38,
    meta=dict(meta32, id='abhishek6545/casmi26-apex-sota-v38-dualgate',
              title='CASMI26 Apex SOTA v38 DualGate', code_file='casmi26-v38.ipynb'),
    dir='kernels/04_strong_private_0.355_to_0.359/kaggle_v38_kernel', nbname='casmi26-v38.ipynb')

# v40: v32 with the E2R2 top-1 insert DISABLED (submission.csv stays the E006 output).
# Measures whether the base's engine-2 rank-2 insert earns its keep at all.
v40_cell35 = text(c32[35])
CUT = 'import json as _e2r2_json'
assert v40_cell35.count(CUT) == 1, 'v40: application block anchor not found exactly once'
head = v40_cell35[:v40_cell35.index(CUT)]
v40_cell35 = head + (
    "# ---- v40 ISOLATION: E2R2 top-1 insert DISABLED. submission.csv remains the E006 output. ----\n"
    "E2R2_STATS = None\n"
    "print('E2R2_DISABLED (v40 arm): submission.csv left as the E006 output', flush=True)\n")
assert '_e2r2_apply(globals()' not in v40_cell35
assert 'E2R2_DISABLED' in v40_cell35

cells40 = [json.loads(json.dumps(c)) for c in c32]
cells40[35] = make_code_cell(v40_cell35)
variants['v40'] = dict(
    cells=cells40,
    meta=dict(meta32, id='abhishek6545/casmi26-apex-sota-v40-noe2r2',
              title='CASMI26 Apex SOTA v40 NoE2R2', code_file='casmi26-v40.ipynb'),
    dir='kernels/04_strong_private_0.355_to_0.359/kaggle_v40_kernel', nbname='casmi26-v40.ipynb')

# ---------------------------------------------------------------- verify + write
for name, v in variants.items():
    cells = v['cells']
    nb = dict(nb32)
    nb['cells'] = cells
    diffs = []
    for i in range(max(len(cells), len(c32))):
        sa = text(c32[i]) if i < len(c32) else None
        sb = text(cells[i]) if i < len(cells) else None
        if sa != sb:
            diffs.append(i)
    expected = {'v36': [36], 'v37': [35], 'v38': [23], 'v40': [35]}[name]
    assert diffs == expected, '%s: unexpected diffs %s (expected %s)' % (name, diffs, expected)
    if name == 'v36':
        assert text(cells[35]) == text(c32[35]), 'v36 cell35 must equal v32 cell35'
        assert 'lib_max >= 0.90' in text(cells[36]) and 'SOVEREIGN_SHIELD_APPLIED' in text(cells[36])
    if name == 'v37':
        assert 'rel > 130.0' not in text(cells[23]), 'v37 cell23 must be the plain v32 gate'
        t = text(cells[35])
        assert 'runner_up_inserted' in t and 'shield_count' not in t and 'SOVEREIGN_SHIELD_APPLIED' not in t
    if name == 'v38':
        t = text(cells[23])
        assert 'rel > 130.0 and pop_top >= 2.5' in t, 'v38 cell23 must carry the dual-gate arm'
        assert text(cells[35]) == text(c32[35]), 'v38 cell35 must equal v32 cell35'
    if name == 'v40':
        t = text(cells[35])
        assert 'E2R2_DISABLED' in t and '_e2r2_apply(globals()' not in t
        assert 'def e2r2_row' in t, 'v40 keeps the pure function definitions'
        assert text(cells[23]) == text(c32[23]), 'v40 cell23 must equal v32 cell23'
    d = os.path.join(ROOT, v['dir'])
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, v['nbname']), 'w', encoding='utf-8') as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
    with open(os.path.join(d, 'kernel-metadata.json'), 'w', encoding='utf-8') as f:
        json.dump(v['meta'], f, indent=2)
    print('%s: wrote %s (%d cells, diffs at %s) id=%s' % (name, v['dir'], len(cells), diffs, v['meta']['id']))

print('build OK')
