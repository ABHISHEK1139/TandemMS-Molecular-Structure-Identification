"""Build a private CPU port of the verified Choice79 notebook with identical model assets."""
from __future__ import annotations

import ast
import base64
import inspect
import json
import lzma
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.build_choice79_kernel import OUTPUT as GPU_FOLDER, build as build_gpu, digest, replace_once
from scripts.score_iter17_np import checked

OUTPUT = ROOT/'artifacts/kaggle_v169_cpu_kernel'
BOUNDED_OUTPUT = ROOT/'artifacts/kaggle_v169_cpu_bounded_kernel'
KERNEL = 'abhishek6545/casmi26-v169-choice79-cpu'
GPU_REPLAY = ROOT/'artifacts/validation/v169_offline_lock_20261214.json'
GPU_REPLAY_SHA = '9ba0a76d98b07c3edad7f8571ee56b90f697831e48ce912564fb014dc63745df'
INNER_SHA = 'd1e757c2b71b46e6e8a5777f14302a4737d0fdbcd56d8365093c039b93c5fd88'
E160_SHA = '767b33c3bba141b2ec4335e68b81afae956cc11460d7017315b7984dc7489d67'


def forward_plan(items, limit, priority=None):
    """Bound auxiliary predictions, retaining the query and all observed spectra for each item."""
    import re
    import numpy as np

    def conditions(item):
        keys = set()
        for sp in item['spectra']:
            if sp.get('mode') != 'positive' or sp.get('adduct') not in ('[M+H]+', '[M+Na]+'):
                continue
            energies = sp.get('ce_ev')
            if sp.get('ce_units') == 'NCE':
                energies = [float(x) for x in re.findall(r'[0-9]+\.?[0-9]*', str(sp.get('ce_orig')))]
            mean = float(np.mean(energies)) if energies else np.nan
            buckets = [max(5., float(np.round(mean/5.)*5.))] if np.isfinite(mean) else [20., 40., 60.]
            for ce in buckets:
                keys.add((sp['adduct'], sp.get('instrument'), ce))
        return len(keys)

    costs = [conditions(it) for it in items]
    sizes = [len(it['cands']) for it in items]
    demand = sum(c*n for c,n in zip(costs,sizes))
    info = dict(limit=limit, requested=demand, planned=demand, reduced_lists=0)
    if demand <= limit:
        return items, info
    # Allocate a candidate pair to every covered query before extending any list.
    # If the input is unusually large, keep one real candidate for coverage where possible.
    counts = [0 if cost else size for cost,size in zip(costs,sizes)]
    left = limit
    for _ in range(max(sizes)):
        progress = False
        for i, cost in enumerate(costs):
            if cost and cost <= left and counts[i] < sizes[i]:
                counts[i] += 1
                left -= cost
                progress = True
        if not progress:
            break
    result = []
    for it, n in zip(items,counts):
        candidates = it['cands']
        if n == len(candidates):
            result.append(it)
            continue
        preferred = (priority or {}).get(it['mid'], ())
        available = set(candidates)
        prefix = [s for s in preferred if s in available]
        selected = list(dict.fromkeys(prefix + candidates))[:n]
        if selected:
            result.append(dict(it, cands=selected))
        info['reduced_lists'] += 1
    info['planned'] = limit-left
    return result, info


def unpack(source):
    tree = ast.parse(source)
    call = next(n for n in ast.walk(tree) if isinstance(n, ast.Call) and
                isinstance(n.func,ast.Attribute) and n.func.attr=='b85decode')
    blob = ast.literal_eval(call.args[0])
    raw = lzma.decompress(base64.b85decode(blob))
    if digest(raw) != ast.literal_eval(tree.body[2].test.comparators[0]):
        raise ValueError('Unexpected embedded wrapper content')
    return blob, raw.decode()


def repack(source, transform):
    blob, text = unpack(source)
    new = transform(text)
    compile(new,'embedded_cpu_stage','exec')
    encoded = base64.b85encode(lzma.compress(new.encode(),preset=6)).decode()
    src = replace_once(source, blob, encoded)
    src = replace_once(src, digest(text.encode()), digest(new.encode()))
    assert unpack(src)[1]==new
    return src


def pipeline(text, bounded=False):
    encoded = next(ast.literal_eval(n.value) for n in ast.parse(text).body if isinstance(n,ast.Assign)
                   and getattr(n.targets[0],'id',None)=='FROZEN_B64')
    raw = base64.b64decode(encoded)
    if digest(raw) != INNER_SHA:
        raise ValueError('Unexpected base pipeline')
    nb = json.loads(raw)
    def change(i, edits):
        cell = nb['cells'][i]
        body = ''.join(cell['source'])
        for before, after in edits:
            body = replace_once(body, before, after)
        compile(body,f'cpu_pipeline_{i}','exec')
        cell['source'] = body.splitlines(keepends=True)
    change(28, [("    gpu = subprocess.check_output(\n        ['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'], text=True).strip()\n    assert gpu and gpu.strip(), gpu",
                  "    import torch\n    assert not torch.cuda.is_available(), 'Expected a CPU notebook'\n    gpu = 'none (CPU execution)'")])
    change(41, [("device='cuda', budget_s="+s, "device='cpu', budget_s="+s) for s in ('ICE_BUDGET','GL_BUDGET')] +
               [("'/kaggle/working/ice_site', 'cuda', []", "'/kaggle/working/ice_site', 'cpu', []")])
    change(50, [("meta['device'].startswith('cuda')", "meta['device'] == 'cpu'")])
    if bounded:
        change(30, [('    ICE_BUDGET = 300\n', '    ICE_BUDGET = 5400\n')])
        # The first pass uses ICE for the PubChem order and H1-blind fallback.
        # Its GLACIER scores on the original union also feed the two-engine fusion.
        start = '    ICE_SCORES = ice_fuse.run_ice(ICE_PKG, items,'
        end = '    GL_SCORES = gl_fuse.run_gl(GL_PKG, gl_items,'
        change(41, [('CLAW_ICE_HEALTH = \'ICE NOT RUN\'', inspect.getsource(forward_plan)+"\nCLAW_ICE_HEALTH = 'ICE NOT RUN'"),
                    (start, '''    _pc_priority = {str(m): p['pc'] for m,p in PC.items() if p and p.get('pc_form')}
    _ice_items, _ice_plan = forward_plan(items, 2600, _pc_priority)
    print('CPU ICE plan', _ice_plan, flush=True)
    ICE_SCORES = ice_fuse.run_ice(ICE_PKG, _ice_items,'''),
                     (end, '''    _gl_planned, _gl_plan = forward_plan(gl_items, 13000)
    Path('cpu_forward_plan.json').write_text(json.dumps(dict(ice=_ice_plan, gl=_gl_plan)))
    print('CPU GL plan', _gl_plan, flush=True)
    GL_SCORES = gl_fuse.run_gl(GL_PKG, _gl_planned,''')])
    new = json.dumps(nb,ensure_ascii=False,separators=(',',':')).encode()
    return replace_once(replace_once(text, encoded, base64.b64encode(new).decode()),INNER_SHA,digest(new))


def bounded_e160(source):
    blob = ast.literal_eval(ast.parse(source).body[1].value)
    data = zlib.decompress(base64.b64decode(blob, validate=True))
    if digest(data) != E160_SHA:
        raise ValueError('Unexpected e160 scoring source')
    src = replace_once(data.decode(), 'def _run_e143():', inspect.getsource(forward_plan)+'\ndef _run_e143():')
    src = replace_once(src, ' * 0.45)) if _is_rerun else 240.0', ' * 0.45)) if _is_rerun else 2400.0')
    anchor = "            _gl_items, _audit['gl_h1n1'] = _fw_gl_items_h1n1(_items, _items_all)"
    src = replace_once(src, anchor, anchor+'''
            _items, _audit['cpu_ice'] = forward_plan(_items, 1150)
            _gl_items, _audit['cpu_gl'] = forward_plan(_gl_items, 8500)''')
    compile(src, 'cpu_e160', 'exec')
    return replace_once(source, blob, base64.b64encode(zlib.compress(src.encode(), 9)).decode())


def neural_cpu(text):
    count = text.count(".parquet', 'cuda']")
    if count not in (1,2):
        raise ValueError('Unexpected scoring device selection')
    return text.replace(".parquet', 'cuda']", ".parquet', 'cpu']")


def build(output=None, *, bounded=False):
    output = output or (BOUNDED_OUTPUT if bounded else OUTPUT)
    gpu = build_gpu()
    ref = checked(GPU_REPLAY,GPU_REPLAY_SHA)
    # The offline v162 reconstruction omits the parent's markdown. Accept
    # only that exact alternate container. The GPU notebook, code, mounts,
    # checkpoint and every other recorded digest must still match.
    offline = dict(ref['manifest'], parent_sha256=
                   '8d03613c0b5f7864095624faf8e4517fea9a9c784a06c18e1eb9aa9766e94974')
    if gpu not in (ref['manifest'], offline) or ref['decision'] != 'KEEP for Kaggle':
        raise ValueError('CPU port requires the recorded GPU build')
    meta = json.loads((GPU_FOLDER/'kernel-metadata.json').read_bytes())
    nb = checked(GPU_FOLDER/meta['code_file'],gpu['notebook_sha256'])
    cells = [c for c in nb['cells'] if c['cell_type']=='code']
    patches = {5:lambda text: pipeline(text, bounded), 6:neural_cpu, 8:neural_cpu}
    for i, fn in patches.items():
        cells[i]['source'] = repack(cells[i]['source'],fn)
    if bounded:
        cells[35]['source'] = bounded_e160(cells[35]['source'])
    # CPU inference sessions have no NVIDIA accelerator. Limit nested parallelism.
    cells[0]['source'] = ("import os as _cpu_os\nfor _var in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):\n"
                          "    _cpu_os.environ[_var] = '2'\n" + cells[0]['source'])
    hashes = [digest(c['source'].encode()) for c in cells[:-1]]
    different = [i for i,(a,b) in enumerate(zip(gpu['cell_sha256'],hashes,strict=True)) if a!=b]
    assert different==([0,5,6,8,35] if bounded else [0,5,6,8]) and len(hashes)==41
    code_sha = digest(''.join(hashes).encode())
    receipt = replace_once(cells[-1]['source'],gpu['code_sha256'],code_sha)
    cells[-1]['source'] = receipt
    for i,c in enumerate(cells):
        compile(c['source'],f'choice79_cpu_{i}','exec')
    nb['cells'][0]['source'] += ('\n\nCPU edition. The nested preflight, forward-model device checks and neural '
                                  'scoring calls target CPU. Training, inputs, ranking and acquisition rules are unchanged.')
    if bounded:
        nb['cells'][0]['source'] += ('\n\nCPU workload revision. Large batches limit auxiliary ICEBERG and GLACIER '
                                       'predictions by condition count. This may change upstream order and membership. '
                                       'All retrieved lists still receive the original ranking rules.')
    name = KERNEL.split('/')[-1]+'.ipynb'
    meta.update(id=KERNEL, title='CASMI26 v169 Choice79 CPU', code_file=name,enable_gpu=False,keywords=[])
    meta.pop('machine_shape')
    payload = json.dumps(nb,ensure_ascii=False,separators=(',',':')).encode()
    if len(payload)>1048576:
        raise ValueError(f'Notebook too large at {len(payload)} bytes')
    manifest = dict(gpu,kernel=KERNEL, device='cpu', gpu_reference_sha256=GPU_REPLAY_SHA,
                    cpu_changes_from_gpu=different, changed_code_indices=[*different,39],
                    cell_sha256=hashes, code_sha256=code_sha, receipt_sha256=digest(receipt.encode()),
                    notebook_sha256=digest(payload), notebook_bytes=len(payload))
    if bounded:
        inner = unpack(cells[5]['source'])[1]
        sha = next(ast.literal_eval(n.value) for n in ast.parse(inner).body if isinstance(n,ast.Assign)
                   and getattr(n.targets[0],'id',None)=='FROZEN_SHA256')
        manifest.update(nested_sha256=sha, planner_sha256=digest(inspect.getsource(forward_plan).encode()),
                        forward_limits=dict(first=[2600,13000], e160=[1150,8500]), smoke_seconds=[5400,2400])
    files={name:payload,'kernel-metadata.json':json.dumps(meta,indent=2).encode(),
           'build-manifest.json':json.dumps(manifest,indent=2).encode()}
    output.mkdir(parents=True, exist_ok=True)
    for path in output.iterdir():
        if path.name not in files or path.read_bytes()!=files[path.name]:
            raise FileExistsError(f'Choose a fresh output folder to preserve {path}')
    for filename,data in files.items():
        if not (output/filename).exists():
            with (output/filename).open('xb') as f:
                f.write(data)
    return manifest
