"""Replay the fixed first GLACIER limit on the twelve visible CPU queries, without labels."""
from __future__ import annotations

import argparse
import ast
import base64
import inspect
import io
import json
import math
import sys
from pathlib import Path

import pandas as pd
from rdkit import rdBase

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.audit_choice79_visible import RUNS, WORK, compare, read_run
from scripts.build_choice79_cpu import forward_plan, unpack
from scripts.record_choice79_outcome import Evidence, submit
from scripts.verify_choice79_commit import PUSH, PUSH_SHA, REMOTE, REMOTE_SHA, VAL, digest, require
from src.inference.mist_channel import molecular_formula, official_key14

V1 = ROOT/'artifacts/v169_cpu_v1_workload_20261214'
V2 = ROOT/'artifacts/choice79_retrieval_20261214'
ARCHIVES = {V1: (1, '90d25c42ae5a0eaeeb72bf96307b78dd4a0842abcc758ffe47a982475fb62fa6'),
            V2: (2, '70050c672388eed4c747940583aba2049dbbc9abe65388768284cc62294cc11c')}


def fusion(files):
    """Load just the identity and metric-fusion definitions from the verified CPU notebook."""
    push = files.load(PUSH, PUSH_SHA)['manifest']
    pull = files.load(REMOTE, REMOTE_SHA)
    require(pull['push_sha256'] == PUSH_SHA and pull['notebook_sha256'] == push['notebook_sha256'] and
            digest(inspect.getsource(forward_plan).encode()) == push['planner_sha256'], 'Build or planner changed')
    name = RUNS['v169'][0].split('/')[-1]
    nb = files.load(ROOT/pull['folder']/(name+'.ipynb'), push['notebook_sha256'])
    wrapper = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code'][5]
    body = ast.parse(unpack(wrapper)[1]).body
    encoded, = [ast.literal_eval(n.value) for n in body if isinstance(n, ast.Assign)
                and getattr(n.targets[0], 'id', None) == 'FROZEN_B64']
    cells = json.loads(base64.b64decode(encoded))['cells']
    identity, rules = [''.join(cells[i]['source']) for i in (47, 49)]
    # Keep RDKit diagnostics on. Do not run the notebook's I/O or initialization stages.
    definitions = [n for n in ast.parse(identity).body if isinstance(n, (ast.ImportFrom, ast.Assign, ast.FunctionDef))]
    method, = [n for n in ast.parse(rules).body if isinstance(n, ast.FunctionDef) and n.name == 'metric_fusion']
    scope = {}
    exec(compile(ast.Module(body=definitions+[method], type_ignores=[]), '<pinned metric fusion>', 'exec'), scope)
    return scope['metric_fusion'], scope['metric_identity']


def archive(files):
    stages, summary = read_run(files, 'v169')
    kernel, _, _, final_sha, log_sha, _ = RUNS['v169']
    for folder, (version, sha) in ARCHIVES.items():
        receipt = files.load(folder/'download-receipt.json', sha)
        require((receipt['kernel'], receipt['requested_version_reference']) == (kernel, version), 'Wrong archive')
        for item in receipt['downloaded']:
            files.read(folder/item['file'], item['sha256'])
    files.read(V2/(kernel.split('/')[-1]+'.log'), log_sha)
    files.read(V2/'submission.csv', final_sha)
    for target, source in [('v169_integrity.json', 'v169_integrity.json'),
                           ('submission_baseline0465.csv', 'submission_e006_control.csv')]:
        require(files.read(V2/target) == files.read(WORK/'v169'/source), 'Different v2 outputs')
    payload = files.load(WORK/'v169/e004_candidate_inputs.json')
    require(files.load(V1/'eng_lists.json') == payload['engine2'] and
            files.load(V1/'pc_lists.json') == payload['pubchem'] and
            not any('pc_form' in p for p in payload['pubchem'].values()), 'Different retrieval or PubChem branch')
    inputs = files.load(V1/'gl_work/gl_in.json')
    full = files.load(V1/'gl_work/gl_out.json')
    require(len(inputs) == len(full) == 11 and set(full) == {x['mid'] for x in inputs} and
            all(set(x['cands']) == set(full[x['mid']]) for x in inputs) and
            sum(map(len, full.values())) == summary['stages']['gl']['n_scored'] == 798 and
            all(math.isfinite(v) for scores in full.values() for v in scores.values()), 'Incomplete GLACIER scores')
    rows = pd.read_parquet(io.BytesIO(files.read(V2/'frozen_candidate_evidence.parquet')))
    active = rows[rows.processed].sort_values(['molecule_id', 'baseline_rank'])
    require(active.groupby('molecule_id').smiles.agg(list).to_dict() == stages['submission_e006_control'] and
            active.library_max.eq(1.).all() and not active.proxy_gl.any(), 'Unexpected frozen evidence')
    scores = pd.Series([full.get(r.molecule_id, {}).get(r.smiles) for r in active.itertuples()], index=active.index)
    require(scores.notna().sum() == 269 and scores.equals(active.gl), 'Archived first-pass score mismatch')
    return stages, inputs, full, files.load(V2/'cpu_forward_plan.json')['gl']


def audit():
    files = Evidence()
    for name in [__file__, 'scripts/build_choice79_cpu.py', 'scripts/audit_choice79_visible.py',
                 'scripts/verify_choice79_commit.py', 'src/inference/mist_channel.py']:
        files.read(name)
    files.read('artifacts/ref_datasets/glacier/gl_fuse.py',
               'ea390f5f29705c015f39c509cc2b86e6a360d0bb90db61c87c507068f38ae58e')
    from artifacts.ref_datasets.glacier.gl_fuse import rerank_multi

    metric_fusion, identity = fusion(files)
    stages, inputs, full, plan = archive(files)
    first = stages['prefusion']
    expected = stages['submission_e004_control']
    fallback, = set(first) - set(full)
    require(set(full) <= set(first) and {m for m in first if expected[m] != stages['submission_e006_control'][m]}
            == {fallback}, 'Unexpected fallback cohort')
    require(forward_plan(inputs, 13000)[1] == plan, 'Full-runner workload changed')
    proposals, partial = forward_plan(inputs, plan['limit']*len(first)//400)
    limited = {x['mid']: {s: full[x['mid']][s] for s in x['cands']} for x in proposals}
    require(full.keys() == limited.keys() and all(limited.values()), 'Forward coverage changed')
    before, after, counts = {}, {}, {}
    for mid, main in first.items():
        cands, ranks, _ = metric_fusion([s for s in main if s and s != 'CCO'], stages['engine2'][mid], identity)
        keys = [official_key14(s) for s in cands]
        formulas = [molecular_formula(s) for s in cands]
        require(len(cands) == len(set(keys)) >= 25 and all(len(k) == 14 for k in keys), 'Tail fill required')
        def rerank(evidence):
            order = rerank_multi(cands, keys, ranks, formulas, [{}, evidence], [1., 1.], top_n=len(cands))
            return [cands[i] for i in order[:25]]
        original = rerank(full.get(mid, {}))
        require(original == expected[mid], f'Unrestricted E004 differs for {mid}')
        if mid == fallback:
            # Keep the recorded fragment result fixed, with no forward coverage in either arm.
            original = revised = stages['submission_e006_control'][mid]
        else:
            revised = rerank(limited[mid])
        before[mid] = list(map(official_key14, original))
        after[mid] = list(map(official_key14, revised))
        counts[mid] = dict(window=len(cands), full=len(full.get(mid, {})), limited=len(limited.get(mid, {})),
                           scored_in_window=[sum(s in col.get(mid, {}) for s in cands) for col in (full, limited)])
    change = compare(before, after)
    return dict(utc=submit.now().isoformat(), rdkit=rdBase.rdkitVersion, kernel=RUNS['v169'][0], version=2,
                parent_submission_ref=59885817, submission_ref=None, kaggle_score=None,
                baseline='Visible v2 E004 reproduced exactly. E006 fragment fallback held fixed on one query.',
                change='Mask first-pass GLACIER scores to the deployed planner budget multiplied by 12/400.',
                version1_scores_matched_in_version2=269, missing_in_both=31, exact_e004_slots=300,
                full=plan, limited=partial, full_candidates=sum(map(len, full.values())),
                limited_candidates=sum(map(len, limited.values())), unscored_fallback=fallback,
                per_molecule=counts, difference=change, before=before, after=after,
                limits=['Version 1 supplied first-pass GLACIER scores. Only 269 scores overlap saved v2 evidence.',
                        'All 12 queries have library maximum 1. No labels, fitting, weak matches or proxy-adduct rows.',
                        'Fixed engine lists. No new model batches, ICEBERG treatment or downstream reranking.',
                        'Current-output downloads lack version binding. This replay cannot measure accuracy or runtime.'],
                decision='KEEP as a sensitivity diagnostic only. No change to the submitted notebook.',
                evidence_sha256=files.files)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=VAL/'v169_retrieval_sensitivity_20261214.json')
    output = parser.parse_args().out
    if output.exists():
        raise FileExistsError(output)
    report = audit()
    submit.write(output, report)
    print(report['full_candidates'], report['limited_candidates'], report['limited'])
    print(report['difference'])
