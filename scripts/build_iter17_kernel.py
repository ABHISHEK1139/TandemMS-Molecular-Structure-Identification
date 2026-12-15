"""Rebuild a pinned public CASMI control with an independent submission receipt."""
from __future__ import annotations

import ast
import base64
import hashlib
import json
import lzma
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / 'artifacts/ref_kernels/casmi_20261214/3'
DEFAULT_OUTPUT = ROOT / 'artifacts/kaggle_v162_kernel'
SOURCE = 'cosmorin/how-to-reach-silver-casmi26-0-532-reproduction'
KERNEL = 'abhishek6545/casmi26-v162-iter17-control'
CODE_SHA = 'bbe7f570dbf5c138b33e2afedfb49188bb70c9cb2b53bd594b620e52e34810d8'
INPUT_SHA = '894dd6c3be102263ec885224ef413b015af1f0fc63992b5fde490403ec60c210'
SOURCES = ('dataset_sources', 'competition_sources', 'kernel_sources', 'model_sources')
INTRO = f'''# CASMI26 v162 Iter17 control

Private reproduction of [cosmorin's published Iter17](https://www.kaggle.com/code/{SOURCE}).
All 41 original code cells are preserved. The last cell records execution and validates the submission.
Upstream scores are author reports. Our score requires a separate Kaggle rerun.

Credit to José Pedro Solano (V66AG), dennis6886, koushikrudra, shalukumari456,
adityaraj0612, ahmedberatozer, kozykappa, jnliang (six scorers), Yunlong (12 neighbors),
ozertuu and sanpier (neural first choice), and cosmorin (12-model fusion).
'''

RECEIPT = '''# Record the variant without changing predictions.
def _v162_receipt():
    import collections, csv, hashlib, json
    from pathlib import Path
    root = Path('/kaggle/working')
    submission = root / 'submission.csv'
    with submission.open(encoding='utf8', newline='') as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == ['molecule_id', 'smiles']
        rows = list(reader)
    with (COMP / 'sample_submission.csv').open(encoding='utf8', newline='') as f:
        ids = [r['molecule_id'] for r in csv.DictReader(f)]
    assert len(rows) == len(set(ids)) == len(ids) and {r['molecule_id'] for r in rows} == set(ids)
    answers = [r['smiles'].split(';') for r in rows]
    assert all(1 <= len(a) <= 25 and all(x.strip() for x in a) for a in answers)
    digest = hashlib.sha256(submission.read_bytes()).hexdigest()
    assert digest == _v66ag_artifact['sha256']
    state = globals().get('_C2_E160_STATE') or {}
    audit = state.get('_audit') or {}
    report = dict(source_digest='__CODE_SHA__', rerun=bool(IS_RERUN), rows=len(rows),
                  sizes=dict(collections.Counter(map(len, answers))), sha256=digest,
                  analog_rows=_v66ag_n_analog, e160={k: audit.get(k) for k in
                  ('status','errors','n_v10_scored','n_v9_scored','n_cp_scored','n_v11_scored',
                   'n_ice_scored','n_gl_scored','n_pos_fused','n_neg_fused')})
    (root / 'v162_integrity.json').write_text(json.dumps(report, indent=2, default=str), encoding='utf8')
    print(report)
_v162_receipt()
'''.replace('__CODE_SHA__', CODE_SHA)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def check_cells(cells):
    texts = [''.join(c['source']) for c in cells if c['cell_type'] == 'code']
    hashes = [digest(source.encode()) for source in texts]
    if len(hashes) != 41 or digest(''.join(hashes).encode()) != CODE_SHA:
        raise ValueError('Unexpected upstream inference code or cell order')
    # Inspect compressed sources without executing downloaded notebook code locally.
    packed = 0
    for text in texts:
        tree = ast.parse(text)
        if '_v66ag_body =' in text:
            call = next(n for n in ast.walk(tree) if isinstance(n, ast.Call)
                        and isinstance(n.func, ast.Attribute) and n.func.attr == 'b85decode')
            ast.parse(lzma.decompress(base64.b85decode(ast.literal_eval(call.args[0]))).decode())
            packed += 1
        if '_E160_CELL35_Z =' in text:
            ast.parse(zlib.decompress(base64.b64decode(ast.literal_eval(tree.body[1].value))).decode())
            packed += 1
    assets = ast.literal_eval(next(n for n in ast.parse(texts[30]).body if isinstance(n, ast.For)).iter.func.value)
    for name, (expected, blob) in assets.items():
        data = lzma.decompress(base64.b85decode(blob))
        if digest(data) != expected:
            raise ValueError(f'Corrupt embedded analog asset {name}')
        if name.endswith('.py'):
            ast.parse(data.decode())
    return hashes, packed, {name: value[0] for name, value in assets.items()}


def build(source=DEFAULT_SOURCE, output=DEFAULT_OUTPUT):
    source, output = Path(source), Path(output)
    metadata = json.loads((source / 'kernel-metadata.json').read_bytes())
    inputs = {k: metadata[k] for k in SOURCES}
    if metadata['id'] != SOURCE or digest(json.dumps(inputs, sort_keys=True).encode()) != INPUT_SHA:
        raise ValueError('Unexpected Kaggle source or input mounts')
    filename = metadata['code_file']
    if Path(filename).name != filename or not filename.endswith('.ipynb'):
        raise ValueError('Invalid source filename')
    raw = (source / filename).read_bytes()
    notebook = json.loads(raw)
    hashes, packed, assets = check_cells(notebook['cells'])
    cells = [c for c in notebook['cells'] if c['cell_type'] == 'code']
    for idx, cell in enumerate(cells):
        cell.update(outputs=[], execution_count=None, id=f'iter17-{idx:02d}')
    ast.parse(RECEIPT)
    notebook['cells'] = [dict(cell_type='markdown', id='provenance', metadata={}, source=INTRO),
                         *cells, dict(cell_type='code', id='integrity', execution_count=None,
                                      outputs=[], metadata={}, source=RECEIPT)]
    name = KERNEL.split('/')[1] + '.ipynb'
    meta = dict(id=KERNEL, title='CASMI26 v162 Iter17 control', code_file=name, language='python',
                kernel_type='notebook', is_private=True, enable_gpu=True, enable_tpu=False,
                enable_internet=False, keywords=['gpu'], machine_shape='NvidiaTeslaT4', **inputs)
    payload = json.dumps(notebook, ensure_ascii=False, separators=(',', ':')).encode()
    if len(payload) > 1_048_576:
        raise ValueError('Notebook exceeds Kaggle source budget')
    manifest = dict(kernel=KERNEL, parent=SOURCE, parent_sha256=digest(raw), code_sha256=CODE_SHA,
                    inputs_sha256=INPUT_SHA, original_code_cells=len(hashes), cell_sha256=hashes,
                    unpacked_syntax_checks=packed, analog_assets=assets, notebook_sha256=digest(payload),
                    notebook_bytes=len(payload), receipt_sha256=digest(RECEIPT.encode()),
                    ranking_changes_from_parent=0, mounts_version_pinned=False, kaggle_score=None)
    files = {name: payload, 'kernel-metadata.json': json.dumps(meta, indent=2).encode(),
             'build-manifest.json': json.dumps(manifest, indent=2).encode()}
    output.mkdir(exist_ok=True, parents=True)
    for p in output.iterdir():
        if p.name not in files or not p.is_file() or p.read_bytes() != files[p.name]:
            raise FileExistsError(f'Regenerate in a fresh directory to preserve {p}')
    for filename, value in files.items():
        if not (output / filename).exists():
            with (output / filename).open('xb') as handle:
                handle.write(value)
    return manifest


if __name__ == "__main__":
    build()
