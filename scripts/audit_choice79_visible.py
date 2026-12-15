"""Compare the two visible Kaggle runs by competition identity without using labels."""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from rdkit import rdBase

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.record_choice79_outcome import Evidence, LOG_SHA, submit
from scripts.verify_choice79_commit import CONTROL_SHA, KERNEL, VAL, read_rows, require
from src.inference.mist_channel import official_key14

WORK = ROOT / 'artifacts/choice79_visible_stages_20261214'
RUNS = {
    'v162': ('abhishek6545/casmi26-v162-iter17-control', 1, 59848555, CONTROL_SHA,
             '3853ecce7f84a6e9f73844a793ffb5457290b6afe5fbb68770ba1f00cebab637',
             '163322cdcae51e57d1812b6102ff42312f5a09378cd3f4bb5cd6bfed671daad6'),
    'v169': (KERNEL, 2, 59885817, 'ba1e192c16abc1e121bec08d45a3c7774dba426498e1c568008eac7d1c12fe7f',
             LOG_SHA, '20cbe0ea65e137a1bd43d163910ce996161c0c50eaf689509915105d898f94f8'),
}
CSVS = ('baseline_submission', 'submission_reference', 'submission_e004_control',
        'submission_e006_control', 'submission_control_V2', 'submission_before_vt',
        'submission_pre_overlay', 'submission_pre_e160', 'submission_pre_strat', 'submission')
SOURCES = {'engine2': 'smiles', 'base_tail': None, 'pubchem': 'pc', 'prefusion': None, 'fusion_overflow': None}


def compare(before, after):
    """Count replacements once per molecule. Slot changes also include reordering."""
    require(before.keys() == after.keys(), 'Different processed molecules')
    changes = {}
    for mid, a in before.items():
        b = after[mid]
        require(len(a) == len(set(a)) == len(b) == len(set(b)) > 0, 'Duplicate or unequal candidate lists')
        if a == b:
            continue
        changes[mid] = dict(positions=[i for i, (x, y) in enumerate(zip(a, b, strict=True), 1) if x != y],
                            removed=sorted(set(a) - set(b)), added=sorted(set(b) - set(a)),
                            top5_replacements=len(set(a[:5]) - set(b[:5])))
    return dict(lists=len(before), candidates=sum(map(len, before.values())), changed_lists=len(changes),
                first_changes=sum(1 in x['positions'] for x in changes.values()),
                membership_changes=sum(bool(x['removed']) for x in changes.values()),
                replacements=sum(len(x['removed']) for x in changes.values()),
                changed_slots=sum(len(x['positions']) for x in changes.values()), changes=changes)


def read_run(files, run):
    kernel, version, _, final_sha, log_sha, receipt_sha = RUNS[run]
    base = WORK / run
    receipt = files.load(base / 'download-receipt.json', receipt_sha)
    require(receipt['kernel'] == kernel and receipt['requested_version_reference'] == version, 'Wrong run')
    files.read(base / (kernel.split('/')[-1] + '.log'), log_sha)
    hashes = {x['file']: x['sha256'] for x in receipt['downloaded']}
    for name, sha in hashes.items():
        files.read(base / name, sha)
    integrity = files.load(base / f'{run}_integrity.json')
    early = files.load(base / 'e004_verification.json')
    summary = files.load(base / 'v43_execution_receipt.json')
    overlay = files.load(base / 'rank2_overlay.json')
    require(hashes['submission.csv'] == integrity['sha256'] == final_sha and not integrity['rerun']
            and not early['is_full_run'] and not summary['scoring_rerun'], 'Unexpected scoring run or final file')
    require(all(early['hashes'][k] == hashes[k] for k in ('baseline_submission.csv', 'submission_reference.csv',
                                                         'e004_candidate_inputs.json')), 'E004 input mismatch')
    require(early['hashes']['submission.csv'] == hashes['submission_e004_control.csv'] ==
            summary['final_overlay']['control_sha256'] and summary['final_overlay']['same_run_control_reconstructed']
            and overlay == summary['rank2_overlay'] and summary['final_overlay']['submission_sha256'] ==
            hashes['submission_e006_control.csv'] == overlay['control_sha256'] and
            overlay['submission_sha256'] == summary['submission']['sha256'], 'Broken stage hashes')
    require(hashes['v43_mounted_input_hashes.json'] == summary['mounted_input_inventory']['sha256'], 'Inventory differs')
    ids = early['input_ids']
    mids = early['processed_ids']
    require(len(ids) == len(set(ids)) == 400 and mids == sorted(ids)[:12] == summary['processed_ids']
            and early['main_rdkit'] == summary['rdkit'] == rdBase.rdkitVersion == '2026.03.3', 'Wrong smoke cohort')
    payload = files.load(base / 'e004_candidate_inputs.json')
    stages = {}
    for key, field in SOURCES.items():
        require(set(payload[key]) == set(mids), 'Incomplete retrieval source')
        stages[key] = {m: row[field] if field else row for m, row in payload[key].items()}
    for stage in CSVS:
        rows = read_rows(base / f'{stage}.csv')
        require(set(rows) == set(ids) and all(len(rows[m]) == 25 if m in mids else rows[m] == ['CCO'] for m in ids),
                f'Unexpected smoke rows in {stage}')
        stages[stage] = {m: rows[m] for m in mids}
    return stages, summary


def audit():
    files = Evidence()
    for source in [Path(__file__), ROOT/'src/inference/mist_channel.py', ROOT/'scripts/verify_choice79_commit.py']:
        files.read(source)
    (gpu, a), (cpu, b) = [read_run(files, run) for run in RUNS]
    shared = ('mounted_input_inventory', 'mounted_datasets', 'mounted_files', 'processed_ids', 'train', 'test',
              'processed_test', 'source_manifest', 'determinism')
    require(all(a[k] == b[k] for k in shared), 'An inventoried input or seed setting differs')
    inventory = files.load(WORK/'v162/v43_mounted_input_hashes.json')
    require(len(inventory) == a['mounted_files'] == len({x['path'] for x in inventory}), 'Inventory count differs')
    full = sum(x['full'] for x in inventory)
    strings = {s for arm in (gpu, cpu) for stage in arm.values() for row in stage.values() for s in row}
    keys = {s: official_key14(s) for s in sorted(strings)}
    require(all(re.fullmatch('[A-Z]{14}', k) for k in keys.values()), 'Unresolved candidate identity')
    def canonical(rows):
        return {m: [keys[s] for s in row] for m, row in rows.items()}
    diffs = {stage: compare(canonical(gpu[stage]), canonical(cpu[stage])) for stage in gpu}
    def differences(stage, direction):
        return {(m, key) for m, row in diffs[stage]['changes'].items() for key in row[direction]}
    overlaps = {stage: {direction: len(differences(stage, direction) & differences('submission', direction))
                        for direction in ('removed', 'added')} for stage in diffs}
    return dict(utc=submit.now().isoformat(), rdkit=rdBase.rdkitVersion, unique_smiles=len(keys),
                runs={name: dict(kernel=x[0], version=x[1], ref=x[2]) for name, x in RUNS.items()},
                cohort='12 processed molecules and 388 checked placeholders excluded from each comparison.',
                matching_inputs={k: a[k] for k in shared}, inventory_full=full, inventory_partial=len(inventory)-full,
                stages=diffs, same_direction_as_final_by_molecule_and_key=overlaps,
                limits=['Inventory covers five mounts and three competition files. Large files have edge hashes only '
                        'in this inventory. Separate complete train and test hashes agree.',
                        'Current-output downloads matched the archived logs and final predictions. The API does '
                        'not bind these downloads to a version.',
                        'Source lists have different depths and can overlap. Matching changes do not establish causation.',
                        'No fitting, labels, validation metrics or inference about the hidden rerun.'],
                evidence_sha256=files.files)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=VAL/'v169_visible_stages_20261214.json')
    out = parser.parse_args().out
    if out.exists():
        raise FileExistsError(out)
    report = audit()
    submit.write(out, report)
    print('Distinct SMILES', report['unique_smiles'])
    for name, change in report['stages'].items():
        print(name, {k: v for k, v in change.items() if k != 'changes'},
              report['same_direction_as_final_by_molecule_and_key'][name])
