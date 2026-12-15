"""Package the first-choice layer on the hash-checked Iter17 notebook."""
from __future__ import annotations

import ast
import inspect
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.build_iter17_kernel import (CODE_SHA, DEFAULT_SOURCE, INPUT_SHA, INTRO, RECEIPT,
                                         SOURCE, SOURCES, check_cells, digest)
from scripts.score_isomer_spectra import MODULE_SHA, WEIGHTS_SHA, single_logits

KERNEL = 'abhishek6545/casmi26-v168-isomer-choice'
OUTPUT = ROOT/'artifacts/kaggle_v168_kernel'
EVAL = ROOT/'artifacts/validation/isomer_choice_20261214.json'
EVAL_SHA = '4ac949fc7578c2cdb4dfc3b95c869f8624276bb69f29714c0b75cf0d6b6b7146'
CHOICE = ROOT/'src/inference/isomer_choice.py'
D2_SOURCE = 'ahmedberatozer/casmi26-dreamsfp-d2'
PREPARE = '''    # v168 uses the same single-spectrum items as the eight-model stage.
    _iso_by_mid, _iso_locks = {}, set()
    _iso_audit = dict(active=0, locked=0, changed=0, dream_spectra=0, status='inactive')
    audit['isomer_choice'] = _iso_audit
    if len(used_weights) == 8 and s_items:
        try:
            _iso_file = work_dir / 'c2a_real_audit.json'
            if _iso_file.exists():
                _iso_c2 = json.loads(_iso_file.read_bytes())
                if not _iso_c2.get('fallback_unchanged') and _iso_c2.get('written', 0):
                    _iso_locks = {str(r['mid']) for r in _iso_c2['fired']}
                    assert len(_iso_locks) == int(_iso_c2['written'])
            _iso_audit['locked'] = len(_iso_locks)
            _iso_ckpt = Path(n5._find_one(assets_root, 'dreamsfp_d2.pt'))
            _iso_values = single_logits(s_items, _iso_ckpt.with_name('dreams_model.py'),
                                        _iso_ckpt, fpnet6_mod.collate, device)
            _iso_by_mid = {m: _iso_values[a:b] for m,(a,b) in zip(active_mids,s_spans) if b > a}
            _iso_audit.update(status='ready', dream_spectra=len(_iso_values))
            n5._clear_cache(device)
        except Exception as exc:
            _iso_by_mid = {}
            _iso_audit.update(status='fallback', error=repr(exc)[:300])
            print('[isomer] upstream order retained', _iso_audit, flush=True)
            if not globals().get('IS_RERUN'):
                raise
'''

ORDER = '''        if mid in _iso_by_mid and mid not in _iso_locks and valid.all() and fm_map.get(top25[0]):
            _iso_same = np.array([fm_map.get(s) == fm_map[top25[0]] for s in top25])
            if _iso_same.sum() >= 2:
                _iso_names, _iso_x = iso_features(sig, mat, _iso_same, fp_by_mol[mid][0], _iso_by_mid[mid])
                _iso_original = order
                order = iso_order(_iso_x, _iso_names, ISO_WEIGHTS, _iso_same, order, ISO_MARGIN)
                _iso_audit['active'] += 1
                _iso_audit['changed'] += int(order != list(_iso_original))
                assert _iso_same[order[0]] and sorted(order) == list(range(K))
        if mid in _iso_locks:
            assert order[0] == 0
        reordered = [top25[i] for i in order]'''


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError('Upstream code changed at '+repr(old[:80]))
    return text.replace(old, new, 1)


def read_model():
    data = EVAL.read_bytes()
    ev = json.loads(data)
    if digest(data) != EVAL_SHA or not ev['pass_gate']:
        raise ValueError('Missing verified choice evaluation')
    for k, p in [('scorer', CHOICE), ('energy_code', ROOT/'scripts/score_isomer_spectra.py'),
                 ('evaluator', ROOT/'scripts/evaluate_isomer_choice.py')]:
        if digest(p.read_bytes()) != ev['hashes'][k]:
            raise ValueError(p)
    model = ev['fits']['d2_reserved']
    assert model['n_fit'] == 285 and set(model['test_keys']).isdisjoint(model['train_keys'])
    return model['weights']['full'], ev['margin']


def patch_fusion(source, weights, margin):
    # Insert shared inference code only. No identities, labels or fold assignments are exported.
    helpers = (f'\nISO_WEIGHTS = {weights!r}\nISO_MARGIN = {margin!r}\nMODULE_SHA = {MODULE_SHA!r}\n'
               f'WEIGHTS_SHA = {WEIGHTS_SHA!r}\n' + CHOICE.read_text(encoding='utf8') + '\n' +
               inspect.getsource(single_logits) + '\n')
    return inject_fusion(source, helpers, PREPARE, ORDER, 'v168')


def inject_fusion(source, helpers, prepare, order, version):
    anchor = 'def run_neon17_e160_12arch_fdb_fusion('
    source = replace_once(source, anchor, helpers+anchor)
    anchor = '    audit["models_used"] = used_weights'
    source = replace_once(source, anchor, prepare + anchor)
    source = replace_once(source, '        reordered = [top25[i] for i in order]\n'
                                 '        assert reordered[0] == top25[0], "KEEP1 SMILES violation!"', order)
    source = replace_once(source, '        assert a.split(";")[0] == b.split(";")[0], "Rank-1 changed under KEEP1!"',
                          '        assert len(sa) == len(sb)')
    source = replace_once(source, '        keep1=True,', '        keep1=False,')
    source = replace_once(source, '                assert _st_aud.get("r1_moved", -1) == 0, f"KEEP1 violation: {_st_aud}"',
                          '                assert _st_aud["isomer_choice"]["status"] == "ready", _st_aud')
    source = replace_once(source, '"r1_moved", "seconds"','"r1_moved", "seconds", "isomer_choice"')
    anchor = '        print("[neon17_cell39] commit dry run:", _j.dumps(_aud, default=str), flush=True)'
    source = replace_once(source, anchor, f'        (_P("/kaggle/working") / "{version}_commit.json").write_text(_j.dumps(_aud, default=str))\n'+anchor)
    source = replace_once(source, '        # STRICT KEEP1 = True (NEVER moves Rank 1!)',
                          '        # Compute the original ordering first, then apply guarded isomer choice.')
    ast.parse(source)
    return source


def build(output=OUTPUT, source=DEFAULT_SOURCE):
    weights, margin = read_model()
    return assemble(output, source, lambda text:patch_fusion(text, weights, margin), KERNEL,
                    'CASMI26 v168 Isomer Choice', 'v168', [D2_SOURCE], EVAL_SHA, digest(CHOICE.read_bytes()))


def assemble(output, source, patch, kernel, title, version, additional, evaluation_sha, feature_sha):
    meta = json.loads((source/'kernel-metadata.json').read_bytes())
    mounts = {k:meta[k] for k in SOURCES}
    assert meta['id'] == SOURCE and digest(json.dumps(mounts, sort_keys=True).encode()) == INPUT_SHA
    original = (source/meta['code_file']).read_bytes()
    nb = json.loads(original)
    hashes, _, _ = check_cells(nb['cells'])
    cells = [c for c in nb['cells'] if c['cell_type']=='code']
    for i,c in enumerate(cells):
        c.update(id=f'iso-{i:02}', execution_count=None, outputs=[], source=''.join(c['source']))
    cells[-2]['source'] = patch(cells[-2]['source'])
    new_hashes = [digest(c['source'].encode()) for c in cells]
    assert [i for i,(a,b) in enumerate(zip(hashes,new_hashes)) if a!=b] == [39]
    code_sha = digest(''.join(new_hashes).encode())
    description = ('One cell adds a conditional choice model for isomers.' if version == 'v168' else
                   'One cell ranks the candidates with a 79-feature model fitted on 285 reference-excluded queries.')
    intro = (f'# {title}\n\nBased on [Iter17](https://www.kaggle.com/code/'+SOURCE+'). '
             f'The original tail order is the fallback. {description} '
             'DreamsFP D2 fine-tuning by ahmedberatozer uses DreaMS by Bushuiev et al. (2025), '
             '[Zenodo 10997887](https://zenodo.org/records/10997887), CC BY 4.0.\n\nCredit to '+INTRO.split('Credit to ')[1])
    integrity = RECEIPT.replace('v162',version).replace(CODE_SHA, code_sha)
    compile(integrity, version+'_integrity', 'exec')
    nb['cells'] = [dict(cell_type='markdown', source=intro, metadata={}, id='attribution'), *cells,
                   dict(cell_type='code', source=integrity, id='integrity', metadata={}, outputs=[], execution_count=None)]
    mounts['dataset_sources'] = [*mounts['dataset_sources'], *additional]
    name = kernel.split('/')[-1]+'.ipynb'
    meta = dict(id=kernel, title=title, code_file=name, language='python', kernel_type='notebook',
                is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=False, keywords=['gpu'],
                machine_shape='NvidiaTeslaT4', **mounts)
    payload = json.dumps(nb, ensure_ascii=False, separators=(',',':')).encode('utf8')
    if len(payload) > 1048576:
        raise ValueError('Kaggle source budget exceeded')
    manifest = dict(kernel=kernel, parent=SOURCE, parent_sha256=digest(original), parent_code_sha256=CODE_SHA,
                    code_sha256=code_sha, cell_sha256=new_hashes, notebook_sha256=digest(payload), notebook_bytes=len(payload),
                    changed_code_indices=[39], receipt_sha256=digest(integrity.encode()), evaluation_sha256=evaluation_sha,
                    feature_sha256=feature_sha, checkpoint_sha256=WEIGHTS_SHA,
                    mount_manifest_sha256=digest(json.dumps(mounts,sort_keys=True).encode()), mounts_version_pinned=False)
    files = {name:payload, 'kernel-metadata.json':json.dumps(meta,indent=2).encode(),
             'build-manifest.json':json.dumps(manifest,indent=2).encode()}
    output.mkdir(parents=True, exist_ok=True)
    for p in output.iterdir():
        if p.name not in files or not p.is_file() or p.read_bytes() != files[p.name]:
            raise FileExistsError(f'Choose a fresh output folder to preserve {p}')
    for filename, content in files.items():
        if not (output/filename).exists():
            with (output/filename).open('xb') as f:
                f.write(content)
    return manifest


if __name__ == '__main__':
    print(json.dumps(build(), indent=2))
