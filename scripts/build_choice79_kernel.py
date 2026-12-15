"""Build the D2-only set ranker on the exact v162 control with a protected fallback."""
from __future__ import annotations

import ast
import inspect
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.build_isomer_kernel import (D2_SOURCE, DEFAULT_SOURCE, MODULE_SHA, PREPARE, WEIGHTS_SHA,
                                         assemble, digest, inject_fusion, replace_once, single_logits)
from scripts.score_iter17_np import checked
from scripts.score_iter17_tail import CODE

OUTPUT = ROOT/'artifacts/kaggle_v169_kernel'
BUNDLE = ROOT/'artifacts/choice79_v169'
EXPORT = ROOT/'artifacts/validation/v169_export_20261214.json'
EXPORT_SHA = '4eba4444f62ddc25ca80e3fd7f69903fd1e6906a8ba628677473bbfee2606c91'
KERNEL = 'abhishek6545/casmi26-v169-choice79'
DATASET = 'abhishek6545/casmi26-choice79-v169'

SETUP = '''            import hashlib as _h79, types as _types79
            _iso_path = Path(n5._find_one(assets_root, 'choice79.npz'))
            _iso_src = _iso_path.with_name('choice79.py').read_bytes()
            if (_h79.sha256(_iso_src).hexdigest() != ISO_SOURCE_SHA or
                    _h79.sha256(_iso_path.read_bytes()).hexdigest() != ISO_MODEL_SHA):
                raise ValueError('Unexpected choice79 assets')
            _iso_mod = _types79.ModuleType('frozen_choice79')
            exec(compile(_iso_src, 'choice79.py', 'exec'), _iso_mod.__dict__)
            _iso_model = _iso_mod.Choice79(_iso_path)
            _si, _ss, _mi, _ms, _bins = ranker_spectra(active_mids, active_spec_df, chem_mod, fpnet6_mod, merge_spectra)
            _iso_values = single_logits(_si+_mi, _iso_ckpt.with_name('dreams_model.py'),
                                        _iso_ckpt, fpnet6_mod.collate, device)
            _full = len(_si)
            for _idx, _mid in enumerate(active_mids):
                _a, _b = _ss[_idx]
                _ma, _mb = _ms[_idx]
                if _b > _a and _mb > _ma:
                    _tags = [(item['mode'],item['adduct_ix'],eb) for item,eb in zip(_si[_a:_b],_bins[_mid])]
                    _iso_by_mid[_mid] = (_iso_values[_a:_b], _iso_values[_full+_ma:_full+_mb], _tags)
            _iso_audit.update(status='ready', dream_spectra=_full, merged=len(_mi), cross_formula=0,
                              model_sha256=ISO_MODEL_SHA, source_sha256=ISO_SOURCE_SHA)
'''

ORDER = '''        if mid in _iso_by_mid and mid not in _iso_locks and valid.all():
            _c8 = np.column_stack([model_scores[n][mid] for n in _iso_mod.EIGHT_NAMES])
            _j4 = np.array([[(jn4_src.get(name, {}).get(mid) or {}).get(s) for name in _iso_mod.FOUR_NAMES]
                            for s in top25], dtype=np.float32)
            _iso_original = order
            order = _iso_mod.choice79_list(_iso_model, top25, _c8, _j4, fp_by_mol[mid][0], *_iso_by_mid[mid])
            assert sorted(order) == list(range(K))
            _iso_audit['active'] += 1
            _iso_audit['changed'] += int(order != list(_iso_original))
            _iso_audit['cross_formula'] += int(fm_map[top25[order[0]]] != fm_map[top25[0]])
        if mid in _iso_locks:
            assert order[0] == 0
        reordered = [top25[i] for i in order]'''


def function(path, sha, name):
    raw = path.read_bytes()
    if digest(raw) != sha:
        raise ValueError(path)
    src = raw.decode('utf8')
    node = next(n for n in ast.parse(src).body if getattr(n,'name',None)==name)
    return ast.get_source_segment(src, node)+'\n'


def check_bundle(folder=BUNDLE):
    ev = checked(EXPORT, EXPORT_SHA)
    if ev['dataset']!=DATASET or ev['ranking_mismatches'] or ev['max_score_difference']>1e-4:
        raise ValueError('Unverified bundle')
    if {p.name for p in folder.iterdir()} != set(ev['files']):
        raise ValueError('Unexpected bundle files')
    for name, sha in ev['files'].items():
        if digest((folder/name).read_bytes())!=sha:
            raise ValueError(f'Unexpected {name} digest')
    return ev['files']


def patch79(src):
    files = check_bundle()
    merge = function(CODE/'casmi/spectra.py','e2481761cdfb2515e8a945751f85f6b9e885680a8e974d7ac35c78bbf279ae74','merge_spectra')
    pack = function(ROOT/'scripts/build_v165_kernel.py','f1dbadb70546d435dac267b9157ce4dc46001f9bcd2d64a4a4c688f4b29daf04','ranker_spectra')
    helpers = (f'\nMODULE_SHA = {MODULE_SHA!r}\nWEIGHTS_SHA = {WEIGHTS_SHA!r}\n'
               f'ISO_SOURCE_SHA = {files["choice79.py"]!r}\nISO_MODEL_SHA = {files["choice79.npz"]!r}\n'+
               inspect.getsource(single_logits)+'\n'+merge+'\n'+pack+'\n')
    setup = PREPARE[PREPARE.index('    _iso_by_mid'):PREPARE.index('            _iso_values =')] + SETUP + PREPARE[PREPARE.index('            n5._clear_cache'):]
    body = inject_fusion(src, helpers, setup, ORDER, 'v169')
    return replace_once(body, '    _iso_by_mid, _iso_locks = {}, set()',
                        '    # D2 aggregate uses its original CE mask and adduct/polarity grouping.\n    _iso_by_mid, _iso_locks = {}, set()')


def build(output=OUTPUT, source=DEFAULT_SOURCE):
    files = check_bundle()
    return assemble(output, source, patch79, KERNEL, 'CASMI26 v169 Choice79', 'v169', [D2_SOURCE, DATASET],
                    EXPORT_SHA, files['choice79.py'])
