import json
import os
import sys

sys.stdout.reconfigure(encoding='utf-8')

os.makedirs('kernels/07_pending_and_unsubmitted/kaggle_v33_kernel', exist_ok=True)

# Load base notebook
with open('temp_meta/saddamaditya_dualgate/forensics-lab-dual-gate-evidence-margin.ipynb', encoding='utf-8') as f:
    nb = json.load(f)

# Update Cell 0 header markdown
nb['cells'][0]['source'] = [
    "# ⚡ [Target: 0.458+ SOTA / Top 10] CASMI26 Apex SpectraForge SOTA v33\n",
    "### Dual-Gate PubChem Margin (rel>150 OR rel>130 & pop>=2.5) + CC-BY ChEBI/LMSD + FragGap + Enhanced E2R2 (Runner-Up Hedge) + Sovereign Match Shield (lib_max >= 0.90)\n"
]

# Modify Cell 35 code to add Runner-Up Hedge and Sovereign Match Shield
cell_35_code = '''# ---- Enhanced E2R2: engine-2 rank-2 insert & metric runner-up hedge + Sovereign Match Shield ----
# Idea credit: antriksharya (engine-2 rank-2 insert), flexonafft (runner-up hedge), Mayank Raj (SpectraForge)
# Metric Identity: stereo stripped, tautomer-canonical InChIKey-14 + heavy-atom composition


def e2r2_make_key(identity, placeholder='CCO'):
    """SMILES -> metric identity, or None for invalid/placeholder tokens."""
    ph = identity(placeholder)

    def key(smiles):
        if not isinstance(smiles, str) or not smiles.strip() or smiles.strip() == placeholder:
            return None
        k = identity(smiles)
        return None if k is None or k == ph else k

    return key


def e2r2_row(toks, eng_list, key, limit=25, placeholder='CCO'):
    """Dual-mode E2R2:
    1. If Engine 2's top candidate disagrees with Rank 1: insert Engine 2's top candidate at Rank 2.
    2. If Engine 2's top candidate agrees with Rank 1: search Engine 2's top 5 candidates for the first
       metric-distinct runner-up and insert it at Rank 2.
    """
    toks = list(toks)
    if not toks or not isinstance(toks[0], str) or toks[0].strip() in ('', placeholder):
        return toks, 'skipped', None
    if isinstance(eng_list, str):
        eng_list = [eng_list]
    if not eng_list:
        return toks, 'no_eng', None

    valid_eng = [s.strip() for s in eng_list if isinstance(s, str) and s.strip() not in ('', placeholder) and not any(c in s for c in ';\\r\\n')]
    if not valid_eng:
        return toks, 'invalid_x2', None

    x2 = valid_eng[0]
    kx = key(x2)
    if kx is None:
        return toks, 'invalid_x2', None

    keys = [key(t) for t in toks]
    if kx != keys[0]:
        # Disagreement on Rank 1: Insert Engine 2 Top-1 at Rank 2
        hits = [i for i, k in enumerate(keys) if k == kx]
        if hits and hits[0] == 1:
            return [t for i, t in enumerate(toks) if i == 1 or keys[i] != kx][:limit], 'already_rank2', '2'
        rest = [t for t, k in zip(toks, keys) if k != kx]
        return (rest[:1] + [x2] + rest[1:])[:limit], 'inserted', (str(hits[0] + 1) if hits else 'absent')
    else:
        # Agreement on Rank 1: Metric-Distinct Runner-Up Hedging
        runner_up = None
        for cand in valid_eng[1:6]:
            ckey = key(cand)
            if ckey is not None and ckey != keys[0]:
                runner_up = cand
                break
        if runner_up is not None:
            k_ru = key(runner_up)
            hits = [i for i, k in enumerate(keys) if k == k_ru]
            if hits and hits[0] == 1:
                return [t for i, t in enumerate(toks) if i == 1 or keys[i] != k_ru][:limit], 'already_rank2', '2'
            rest = [t for t, k in zip(toks, keys) if k != k_ru]
            return (rest[:1] + [runner_up] + rest[1:])[:limit], 'runner_up_inserted', (str(hits[0] + 1) if hits else 'absent')
        return toks, 'same_as_rank1', None


def _e2r2_apply(scope, base_bytes, workdir='.'):
    """Apply enhanced e2r2_row to every row of submission.csv, then apply Sovereign Match Shield."""
    import hashlib
    import json
    import os
    from collections import Counter
    from pathlib import Path
    import pandas as pd

    root = Path(workdir)
    sub_path, tmp_path = root / 'submission.csv', root / 'submission_e2r2.tmp.csv'
    (root / 'submission_base_e2r2.csv').write_bytes(base_bytes)
    base = pd.read_csv(root / 'submission_base_e2r2.csv', dtype=str, keep_default_na=False)
    sample = pd.read_csv(os.path.join(scope['COMP'], 'sample_submission.csv'), dtype=str, keep_default_na=False)

    key = e2r2_make_key(scope['metric_identity'])
    eng = scope['ENG']
    assert isinstance(eng, dict), type(eng)
    active = set(scope['te'].molecule_id.astype(str))
    strict = not bool(scope.get('IS_RERUN', True))

    def engine_list(mid):
        e = eng.get(mid)
        if e is None and mid.strip().lstrip('-').isdigit():
            e = eng.get(int(mid))
        if isinstance(e, dict):
            return e.get('smiles') or []
        return list(e) if isinstance(e, (list, tuple)) else []

    def n_dup(ts):
        ks = [k for k in map(key, ts) if k is not None]
        return len(ks) - len(set(ks))

    def check(frame):
        assert list(frame.columns) == ['molecule_id', 'smiles'], list(frame.columns)
        assert list(frame.molecule_id) == list(base.molecule_id)
        assert len(frame) == len(sample) and frame.molecule_id.is_unique
        assert set(frame.molecule_id) == set(sample.molecule_id)
        assert frame.smiles.notna().all() and (frame.smiles.str.strip() != '').all()
        assert frame.smiles.map(lambda v: 1 <= len(v.split(';')) <= 25).all()

    check(base)
    tags, moved, rows, examples = Counter(), Counter(), [], []
    eligible_active = tail_dropped = twins_dropped = 0

    for mid, s in zip(base.molecule_id, base.smiles):
        old = s.split(';')
        new, tag, moved_from = e2r2_row(old, engine_list(mid), key)
        tags[tag] += 1
        eligible_active += int(tag != 'skipped' and mid in active)
        if moved_from is not None:
            moved[moved_from] += 1
        if new == old:
            rows.append((mid, s))
            continue
        # changed row
        kx = key(new[1])
        n_tw = sum(key(t) == kx for t in old)
        assert tag in ('inserted', 'runner_up_inserted', 'already_rank2') and mid in active, (mid, tag)
        assert new[0] == old[0] and kx is not None and 2 <= len(new) <= 25 and all(t.strip() for t in new), mid
        assert sum(key(t) == kx for t in new) == 1, mid
        assert [t for t in new if key(t) != kx] == [t for t in old if key(t) != kx][:len(new) - 1], mid
        assert n_dup(new) <= n_dup(old), mid
        twins_dropped += max(0, n_tw - 1)
        tail_dropped += len(old) - n_tw + 1 - len(new)
        if len(examples) < 4:
            examples.append(dict(molecule_id=mid, tag=tag, moved_from=moved_from, before=old[:3], after=new[:3]))
        rows.append((mid, ';'.join(new)))

    # Apply Sovereign Match Shield (lib_max >= 0.90)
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
    check(result)
    if strict:
        assert eligible_active == len(active) and tags['no_eng'] == 0, (eligible_active, len(active), dict(tags))

    changed = int(sum(a != b for a, b in zip(result.smiles, base.smiles)))
    stats = dict(mode='enhanced_rank2_runner_up_sovereign', key='metric_identity', is_rerun=not strict, rows=len(base),
                 eligible=len(base) - tags['skipped'], inserted=tags['inserted'],
                 runner_up_inserted=tags['runner_up_inserted'], sovereign_shielded=shield_count,
                 moved_from={k: moved[k] for k in sorted(moved, key=lambda k: -1 if k == 'absent' else int(k))},
                 same_as_rank1=tags['same_as_rank1'], no_eng=tags['no_eng'], invalid_x2=tags['invalid_x2'],
                 already_rank2=tags['already_rank2'], skipped=tags['skipped'], changed_rows=changed,
                 tail_dropped=tail_dropped, extra_twins_dropped=twins_dropped,
                 base_sha256=hashlib.sha256(base_bytes).hexdigest())

    new_bytes = base_bytes
    if changed or shield_count > 0:
        result.to_csv(tmp_path, index=False)
        back = pd.read_csv(tmp_path, dtype=str, keep_default_na=False)
        check(back)
        assert list(back.smiles) == list(result.smiles)
        new_bytes = tmp_path.read_bytes()
    stats['submission_sha256'] = hashlib.sha256(new_bytes).hexdigest()
    (root / 'e2r2_stats.json').write_text(json.dumps(dict(stats, status='applied', examples=examples), indent=2))
    if changed or shield_count > 0:
        os.replace(tmp_path, sub_path)
    print('ENHANCED_E2R2_APPLIED', json.dumps(stats), flush=True)
    for ex in examples:
        print('E2R2_EXAMPLE', json.dumps(ex), flush=True)
    print(f'SOVEREIGN_SHIELD_APPLIED {shield_count} rows secured at rank 1', flush=True)
    return stats


import json as _e2r2_json
import os as _e2r2_os
import sys as _e2r2_sys
import traceback as _e2r2_tb

_E2R2_STRICT = not bool(globals().get('IS_RERUN', True))
_e2r2_base_bytes = None
E2R2_STATS = None
try:
    with open('submission.csv', 'rb') as _e2r2_f:
        _e2r2_base_bytes = _e2r2_f.read()
    print('Enhanced E2R2 reads', _e2r2_os.path.abspath('submission.csv'), len(_e2r2_base_bytes), 'bytes', flush=True)
    E2R2_STATS = _e2r2_apply(globals(), _e2r2_base_bytes)
except Exception as _e2r2_exc:
    if _E2R2_STRICT:
        raise
    _e2r2_state = 'not read'
    if _e2r2_base_bytes is not None:
        try:
            _e2r2_now = None
            if _e2r2_os.path.isfile('submission.csv'):
                with open('submission.csv', 'rb') as _e2r2_f:
                    _e2r2_now = _e2r2_f.read()
            if _e2r2_now != _e2r2_base_bytes:
                with open('submission.csv', 'wb') as _e2r2_f:
                    _e2r2_f.write(_e2r2_base_bytes)
            _e2r2_state = 'untouched' if _e2r2_now == _e2r2_base_bytes else 'restored from the E006 bytes'
        except Exception as _e2r2_exc2:
            _e2r2_state = f'RESTORE FAILED {_e2r2_exc2!r}'
    try:
        if _e2r2_os.path.exists('submission_e2r2.tmp.csv'):
            _e2r2_os.remove('submission_e2r2.tmp.csv')
        with open('e2r2_stats.json', 'w') as _e2r2_f:
            _e2r2_f.write(_e2r2_json.dumps(dict(status='failed', submission=_e2r2_state,
                                                error=f'{type(_e2r2_exc).__name__}: {_e2r2_exc}'[:500])) + '\\n')
    except Exception:
        pass
    try:
        print('!' * 100, flush=True)
        print(f'E2R2_FAILED {type(_e2r2_exc).__name__}: {_e2r2_exc} | submission.csv {_e2r2_state} '
              '| the E006 list is the submission', flush=True)
        _e2r2_tb.print_exc(file=_e2r2_sys.stdout)
        print('!' * 100, flush=True)
    except Exception:
        print('E2R2_FAILED (error report failed) | submission.csv', _e2r2_state, flush=True)
'''

nb['cells'][35]['source'] = [line + '\n' for line in cell_35_code.splitlines()]

# Save notebook
with open('kernels/07_pending_and_unsubmitted/kaggle_v33_kernel/casmi26-v33.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

# Build metadata
meta = {
  "id": "abhishek6545/casmi26-apex-spectraforge-sota-v33",
  "title": "CASMI26 Apex SpectraForge SOTA v33",
  "code_file": "casmi26-v33.ipynb",
  "language": "python",
  "kernel_type": "notebook",
  "is_private": True,
  "enable_gpu": True,
  "enable_tpu": False,
  "enable_internet": False,
  "keywords": ["gpu", "chemistry"],
  "dataset_sources": [
    "prvsiyan/casmi26-ranker-features",
    "prvsiyan/casmi26-fp-models-v2",
    "dmitriigluzdov/casmi26-pubchem-popularity-prior",
    "megayak/casmi26-simulated-ranker-rows",
    "ahmedberatozer/casmi26-fpnet-full1",
    "ahmedberatozer/casmi26-glacier",
    "ahmedberatozer/casmi26-iceberg",
    "ahmedberatozer/casmi26-pubchem-tier",
    "ahmedberatozer/casmi26-v2-pool",
    "ahmedberatozer/casmi26-v3-models",
    "ahmedberatozer/casmi26-v4b-models",
    "sergiomalv/casmi-chebi-lmsd-structures",
    "prvsiyan/coconut-casmi26-candidates",
    "hengck23/hengck23-dreams-enveda-casmi26",
    "metric/rdkit-2026-3-3-wheel",
    "eveliaveldrine/rdkit-wheels"
  ],
  "kernel_sources": [],
  "competition_sources": [
    "enveda-CASMI26-molecule-id-mass-spectra"
  ],
  "model_sources": [],
  "docker_image": "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461",
  "machine_shape": "NvidiaTeslaT4"
}

with open('kernels/07_pending_and_unsubmitted/kaggle_v33_kernel/kernel-metadata.json', 'w', encoding='utf-8') as f:
    json.dump(meta, f, indent=2)

print('v33 kernel generated successfully in kaggle_v33_kernel/')
