"""Deployment, input alignment and first-choice accounting for Choice79."""
import json
import shutil
import ast
import base64
import copy
import zlib
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import build_choice79_kernel as builder
from scripts import build_choice79_cpu as cpu
from scripts.build_isomer_kernel import EVAL
from scripts.verify_isomer_kernel import by_formula
from src.inference import choice79


def test_correct_tier_denominator_and_first_choice_cost():
    def row(old, new_order, category):
        return dict(old=old, top=list('abc'), base=[0,1,2], variant=new_order, category=category)
    result = by_formula([row(2,[1,0,2],'same'), row(1,[2,1,0],'different'),
                         row(3,[0,2,1],'retained'),row(-1,[0,1,2],'retained')])
    assert result['same']['rescues']==1 and result['different']['damage']==1
    assert result['retained']['n']==2 and result['retained']['damage']==0
    assert result['retained']['contribution']==pytest.approx((1/2-1/3)/4)
    assert sum(s['contribution'] for s in result.values()) == pytest.approx(0)


def test_misaligned_spectrum_groups_rejected():
    with pytest.raises(ValueError, match='Unmatched'):
        choice79.choice79_list(None, [], [], [], [], np.eye(3), np.eye(3), [])


def test_group_and_polarity_weights_and_first_margin(monkeypatch):
    raw = np.array([[1.,2.], [2.,0.], [0.,1.]])
    merged = np.array([[3.,4.]])
    tags = [(1,1,10), (1,1,20), (1,1,20)]
    fps = np.array([[1,0],[0,1],[1,1]])
    def extra(groups, singles, f, valid):
        assert groups==tags and np.array_equal(singles,raw) and valid.all()
        return 'groups'
    def features(top, eight, four, tan, cos, d2_e1):
        assert d2_e1=='groups'
        np.testing.assert_allclose(cos, [2.,2.5,4.5/np.sqrt(2)])
        assert np.isfinite(tan).all()
        return 1, None, 2
    monkeypatch.setattr(choice79,'compute_d2_e1_from_logits',extra,raising=False)
    monkeypatch.setattr(choice79,'build_features_v2',features,raising=False)
    model = SimpleNamespace(score=lambda x,e:np.array([0.,.35,.36]))
    result = choice79.choice79_list(model,list('abc'),[],[],fps,raw,merged,tags)
    assert result==[2,0,1]


def require_bundle():
    if not (builder.EXPORT.is_file() and builder.BUNDLE.exists() and EVAL.is_file() and
            (builder.DEFAULT_SOURCE/'kernel-metadata.json').is_file()):
        pytest.skip('requires the recorded frozen fit and downloaded parent')


def test_bundle_integrity_and_privacy(tmp_path):
    require_bundle()
    files = builder.check_bundle()
    assert set(files)=={'choice79.npz','choice79.py','dataset-metadata.json'}
    with np.load(builder.BUNDLE/'choice79.npz',allow_pickle=False) as data:
        assert all(data[k].dtype.kind in 'fiu' for k in data.files)
        assert all('net%d_in_proj.0.weight'%i in data.files for i in range(5))
        assert data['lr_w'].shape==(79,)
    bad = tmp_path/'bundle'
    shutil.copytree(builder.BUNDLE,bad)
    (bad/'training_data').touch()
    with pytest.raises(ValueError,match='Unexpected bundle'):
        builder.check_bundle(bad)
    corrupt = tmp_path/'corrupt'
    shutil.copytree(builder.BUNDLE,corrupt)
    with (corrupt/'choice79.npz').open('ab') as f:
        f.write(b'changed')
    with pytest.raises(ValueError,match='digest'):
        builder.check_bundle(corrupt)


def test_packaged_notebook_uses_only_approved_changes(tmp_path):
    require_bundle()
    out = tmp_path/'build'
    manifest = builder.build(output=out)
    assert builder.build(output=out)==manifest
    meta = json.loads((out/'kernel-metadata.json').read_bytes())
    assert meta['is_private'] and meta['enable_gpu'] and not meta['enable_internet']
    assert meta['dataset_sources'][-2:]==[builder.D2_SOURCE,builder.DATASET]
    assert manifest['changed_code_indices']==[39] and manifest['notebook_bytes'] <= 1048576
    nb = (out/meta['code_file']).read_bytes()
    assert builder.digest(nb)==manifest['notebook_sha256']
    cells = [c['source'] for c in json.loads(nb)['cells'] if c['cell_type']=='code']
    assert len(cells)==42
    for i,src in enumerate(cells):
        compile(src, f'cell_{i}', 'exec')
    assert [builder.digest(c.encode()) for c in cells[:-1]]==manifest['cell_sha256']
    fusion = cells[39]
    for k,sha in builder.check_bundle().items():
        if k!='dataset-metadata.json':
            assert sha in fusion
    assert 'mid not in _iso_locks' in fusion and 'valid.all()' in fusion
    assert 'v169_commit.json' in fusion and 'assert sa == sb' in fusion
    assert 'v169_integrity.json' in cells[-1] and manifest['code_sha256'] in cells[-1]
    fit = json.loads(EVAL.read_bytes())['fits']['d2_reserved']
    assert not any(k in fusion for k in fit['train_keys']+fit['test_keys'])


@pytest.mark.parametrize('rerun', [False, True])
def test_missing_bundle_fails_smoke_and_preserves_rerun(tmp_path, rerun):
    require_bundle()
    out = tmp_path/'build'
    builder.build(output=out)
    meta = json.loads((out/'kernel-metadata.json').read_bytes())
    fusion = json.loads((out/meta['code_file']).read_bytes())['cells'][40]['source']
    a = fusion.index('    _iso_by_mid, _iso_locks = {}, set()')
    b = fusion.index('    audit["models_used"] = used_weights',a)
    scope = dict(audit={}, used_weights=range(8), s_items=[1], work_dir=tmp_path, assets_root=tmp_path,
                 n5=SimpleNamespace(_find_one=lambda root,name:None), Path=type(tmp_path), IS_RERUN=rerun)
    src = 'if True:\n'+fusion[a:b]
    if rerun:
        exec(src,scope)
        assert not scope['_iso_by_mid'] and scope['audit']['isomer_choice']['status']=='fallback'
    else:
        with pytest.raises(TypeError):
            exec(src,scope)


def _inner_notebook(src):
    _, text = cpu.unpack(src)
    constants = {n.targets[0].id:ast.literal_eval(n.value) for n in ast.parse(text).body
                 if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)}
    data = base64.b64decode(constants.pop('FROZEN_B64'), validate=True)
    assert builder.digest(data) == constants.pop('FROZEN_SHA256')
    return json.loads(data)['cells'], constants


def test_cpu_passes_same_integrity_and_ranking_checks(tmp_path):
    require_bundle()
    if not cpu.GPU_REPLAY.is_file():
        pytest.skip('requires recorded control replay')
    out = tmp_path/'cpu'
    manifest = cpu.build(out)
    assert cpu.build(out) == manifest
    def read_build(root):
        meta = json.loads((root/'kernel-metadata.json').read_bytes())
        nb = json.loads((root/meta['code_file']).read_bytes())
        return meta, [c['source'] for c in nb['cells'] if c['cell_type']=='code']
    ref, gpu = read_build(builder.OUTPUT)
    meta, cells = read_build(out)
    assert meta['id']==cpu.KERNEL and meta['is_private'] and 'machine_shape' not in meta
    assert not any(meta[k] for k in ('enable_gpu','enable_tpu','enable_internet'))
    assert all(meta[k]==ref[k] for k in ref if k.endswith('_sources'))
    assert [i for i,(a,b) in enumerate(zip(gpu,cells,strict=True)) if a!=b] == [0,5,6,8,41]
    assert manifest['notebook_bytes'] <= 1048576
    assert manifest['code_sha256'] in cells[-1] and 'v169_integrity.json' in cells[-1]
    assert manifest['notebook_sha256']==builder.digest((out/meta['code_file']).read_bytes())
    for i,n in [(6,2),(8,1)]:
        _, src = cpu.unpack(cells[i])
        assert src.count(".parquet', 'cpu']") == n
        assert src.replace(".parquet', 'cpu']", ".parquet', 'cuda']")==cpu.unpack(gpu[i])[1]
    original, a = _inner_notebook(gpu[5])
    port, b = _inner_notebook(cells[5])
    assert a==b and [i for i,(x,y) in enumerate(zip(original,port,strict=True)) if x!=y]==[28,41,50]
    pre, calls, post = (''.join(port[i]['source']) for i in (28,41,50))
    assert 'assert not torch.cuda.is_available()' in pre and 'nvidia-smi' not in pre
    assert calls.count("device='cpu', budget_s=") == 2 and "'/kaggle/working/ice_site', 'cpu', []" in calls
    assert "assert meta['status'] == 'ok' and meta['device'] == 'cpu'" in post
    assert "assert meta['rdkit'] == '2025.03.6'" in post and 'n_pred_fail' in post
    assert post.replace("meta['device'] == 'cpu'", "meta['device'].startswith('cuda')")==''.join(original[50]['source'])


def test_cpu_port_rejects_unexpected_pipeline_and_device_call():
    with pytest.raises(ValueError,match='base pipeline'):
        cpu.pipeline("FROZEN_B64 = 'e30='")
    with pytest.raises(ValueError,match='scoring device'):
        cpu.neural_cpu('new_upstream_path()')


def test_remote_smoke_requires_actual_model_activity():
    from scripts.verify_choice79_commit import check_models
    models = {str(i):1/8 for i in range(8)}
    local = dict(audit=dict(models_used=models))
    assets = {'choice79.py':'module', 'choice79.npz':'weights'}
    layer = dict(status='ready', active=4, dream_spectra=12, merged=5,
                 source_sha256='module', model_sha256='weights')
    smoke = dict(status='written', device='cpu', models_used=models, all_eight_self_ok=True,
                 n_jn4_full4=4, n_jn4_used=4, fp_stats={'rdkit_fail':0}, graph_fail=0, isomer_choice=layer)
    check_models(smoke, local, assets)
    for invalid in (dict(device='cuda'),dict(models_used={}),dict(n_jn4_full4=3),dict(graph_fail=1),
                    dict(isomer_choice=dict(layer,active=0)),dict(isomer_choice=dict(layer,status='fallback')),
                    dict(isomer_choice=dict(layer,model_sha256='unexpected'))):
        with pytest.raises(ValueError):
            check_models(dict(smoke,**invalid), local, assets)


def test_forward_model_success_requires_nonempty_coverage():
    from scripts.verify_choice79_commit import check_forward
    meta = dict(status='ok', device='cpu', rdkit='2025.03.6', n_mols_scored=11, n_mols_covered=11, n_scored=22,
                n_bad_smiles=0, n_pred_fail=0, errors=[])
    check_forward(meta)
    for invalid in (dict(status='budget'),dict(rdkit='2026.03.3'),dict(n_mols_scored=9),
                    dict(n_mols_scored=0,n_mols_covered=0),dict(n_scored=0),dict(n_pred_fail=1),
                    dict(n_bad_smiles=1),dict(n_feat_fail=1),dict(errors=['inference'])):
        with pytest.raises(ValueError):
            check_forward(dict(meta,**invalid))


def test_verify_untrimmed_smoke_and_real_proxy_work():
    from scripts.verify_choice79_commit import check_plan, check_proxy
    plan = dict(limit=2600, planned=1611, requested=1611, reduced_lists=0)
    for count in (1600,1611):  # The predictor may reuse cached conditions.
        check_plan(plan, dict(n_pred=count), 2600)
    for invalid in (dict(planned=1500),dict(requested=1750),dict(reduced_lists=1),dict(limit=1150)):
        with pytest.raises(ValueError):
            check_plan(dict(plan,**invalid), dict(n_pred=1500), 2600)
    for n in (0,1612):
        with pytest.raises(ValueError):
            check_plan(plan, dict(n_pred=n), 2600)
    meta = dict(status='ok', device='cpu', rdkit='2025.03.6', fake=False, errors=[], n_mols=11,
                n_mols_done=11, n_pred=1951, n_pred_fail=0, n_feat_fail=0, n_bad_smiles=0)
    check_proxy(meta)
    for invalid in (dict(fake=True),dict(n_pred=0),dict(n_mols_done=10),dict(n_feat_fail=1)):
        with pytest.raises(ValueError):
            check_proxy(dict(meta,**invalid))


def test_commit_csv_checks_keys_and_lists(tmp_path):
    from scripts.verify_choice79_commit import read_rows
    path = tmp_path/'predictions.csv'
    path.write_text('molecule_id,smiles\na,CC;CO\nb,CCO\n')
    assert read_rows(path)=={'a':['CC','CO'],'b':['CCO']}
    for body in ('a,CC\na,CO\n','a,CC;CC\n','a,CC;\n','a,CC,CO\n',',CC\n'):
        path.write_text('molecule_id,smiles\n'+body)
        with pytest.raises(ValueError):
            read_rows(path)


def test_commit_verification_rejects_inconsistent_stage_evidence(tmp_path):
    """Exercise the output reader in a temporary directory with simulated v2 fields."""
    from scripts import verify_choice79_commit as verifier
    if not all(p.is_file() for p in (verifier.CONTROL, verifier.CPU, verifier.PUSH)):
        pytest.skip('requires control and push receipts')
    require_bundle()
    control = verifier.CONTROL
    manifest = verifier.checked(verifier.PUSH,verifier.PUSH_SHA)['manifest']
    replay = verifier.checked(verifier.CPU,verifier.CPU_SHA)
    ids = sorted(verifier.read_rows(control))[:12]
    shutil.copyfile(control,tmp_path/'submission.csv')
    def load(name):
        return json.loads((control.parent/name).read_bytes())
    def put(name, obj):
        path = tmp_path/name
        path.parent.mkdir(exist_ok=True,parents=True)
        path.write_text(json.dumps(obj),encoding='utf8')
    def verify():
        file_list = [dict(file=n, sha256=verifier.digest((tmp_path/n).read_bytes())) for n in verifier.OUTPUTS]
        put('download-receipt.json',dict(kernel=verifier.KERNEL, requested_version_reference=2, downloaded=file_list))
        return verifier.verify(tmp_path,replay)
    put('000-v66ag-proof.json', load('000-v66ag-proof.json'))
    put('c2a_real_audit.json', load('c2a_real_audit.json'))
    put('v169_integrity.json',dict(load('v162_integrity.json'),source_digest=manifest['code_sha256']))
    put('execution_receipt.json',dict(source_sha256=manifest['nested_sha256'],mode='submission',
        candidate_promotion_fix=True,source_adaptations=[],is_full_run=False,processed_molecules=12))
    selftest = copy.deepcopy(replay['audit'])
    selftest.update(n_jn4_full4=4,n_jn4_used=4)
    selftest['isomer_choice']['active'] = 4
    put('v169_commit.json',dict(commit_selftest=selftest))
    first, plan = {}, {}
    audit_name = 'e160_0524_strat_k1_6p_h1n1_audit.json'
    e = load(audit_name)
    for i, name in enumerate(('ice','gl')):
        first[name] = dict(status='ok', device='cpu', rdkit='2025.03.6', n_mols_covered=11,
                           n_mols_scored=11, n_pred=1611, n_scored=798, seconds=625,
                           n_pred_fail=0,n_bad_smiles=0,errors=[])
        plan[name] = dict(limit=manifest['forward_limits']['first'][i],requested=1611,planned=1611,reduced_lists=0)
        e['cpu_'+name] = dict(limit=manifest['forward_limits']['e160'][i],requested=550,planned=550,reduced_lists=0)
        put(f'{name}_work/{name}_out.json.meta.json',dict(first[name],n_pred=550,n_scored=275,seconds=175))
    put('n1_work/n1_out.json.meta.json',dict(first['gl'],fake=False,n_mols=11,n_mols_done=11,n_feat_fail=0))
    put('cpu_forward_plan.json',plan)
    put(audit_name,e)
    v43 = dict(scoring_rerun=False,main_errors=0,rdkit='2026.03.3',engine2_nonempty=12,
               pubchem_nonempty=12,processed_ids=ids,stages=first,elapsed_seconds=1812)
    put('v43_execution_receipt.json',v43)
    put('e004_verification.json',dict(stages=first,base_errors=0,base_nonempty=12,processed_ids=ids))
    result = verify()
    assert result['forward']['ice']['n_pred'] == [1611,550] and result['processed']==12
    assert result['changed_firsts_vs_visible_control']==result['changed_lists_vs_visible_control']==0
    first['ice']['status'] = 'budget'
    put('v43_execution_receipt.json',v43)
    with pytest.raises(ValueError,match='first-pass'):
        verify()
    put('e004_verification.json',dict(stages=first,base_errors=0,base_nonempty=12,processed_ids=ids))
    with pytest.raises(ValueError,match='reached budget'):
        verify()
    (tmp_path/'ice_work/ice_out.json.meta.json').unlink()
    with pytest.raises(FileNotFoundError):
        verifier.verify(tmp_path,replay)


def test_forward_plan_shares_work_without_mutating_candidates():
    spectrum = dict(mode='positive', adduct='[M+H]+', ce_ev=[20.0], instrument='timsTOF')
    items = [dict(mid='a', cands=list('abcdef'), spectra=[spectrum, dict(spectrum, ce_ev=[20.1])]),
             dict(mid='b', cands=list('uvwx'), spectra=[dict(spectrum, ce_ev=None)]),
             dict(mid='c', cands=list('ijk'), spectra=[dict(spectrum, mode='negative')])]
    before = copy.deepcopy(items)
    assert cpu.forward_plan(items, 18)[0] is items
    limited, info = cpu.forward_plan(items, 9, {'a':['missing','d','d','e']})
    assert info == dict(requested=18, planned=9, limit=9, reduced_lists=2)
    assert [x['cands'] for x in limited] == [list('dea'),list('uv'),list('ijk')]
    assert items == before and [x['spectra'] for x in limited] == [x['spectra'] for x in items]
    assert cpu.forward_plan([], 1)[0] == []


def test_forward_plan_counts_adducts_and_missing_energies():
    sp = dict(mode='positive', adduct='[M+H]+', ce_units='NCE', ce_orig='20-60')
    spectra = [sp, dict(sp,ce_orig='40'), dict(sp,adduct='[M+Na]+'), dict(sp,ce_orig=None)]
    items = [dict(mid=str(i), cands=['CC','CO','CN'], spectra=spectra) for i in range(400)]
    result, info = cpu.forward_plan(items, 2600)
    assert info['requested'] == 400*3*4 and info['planned'] == 2600
    assert len(result)==400 and all(1 <= len(r['cands']) <= 2 for r in result)
    assert cpu.forward_plan(items, 2600) == (result, info)


def test_bounded_cpu_preserves_models_and_smoke_checks(tmp_path):
    require_bundle()
    if not cpu.GPU_REPLAY.is_file():
        pytest.skip('requires recorded control replay')
    ref, rev = tmp_path/'ref', tmp_path/'rev'
    old = cpu.build(ref)
    new = cpu.build(rev,bounded=True)
    assert new['notebook_bytes'] <= 1048576
    assert (ref/'kernel-metadata.json').read_bytes() == (rev/'kernel-metadata.json').read_bytes()
    assert [i for i,(a,b) in enumerate(zip(old['cell_sha256'],new['cell_sha256'],strict=True)) if a!=b]==[5,35]
    def sources(d):
        path = d/json.loads((d/'kernel-metadata.json').read_bytes())['code_file']
        return [c['source'] for c in json.loads(path.read_bytes())['cells'] if c['cell_type']=='code']
    first, second = sources(ref), sources(rev)
    assert first[39]==second[39] and new['code_sha256'] in second[-1]
    parent, a = _inner_notebook(first[5])
    revised, b = _inner_notebook(second[5])
    assert a == b and [i for i,(x,y) in enumerate(zip(parent,revised,strict=True)) if x!=y] == [30,41]
    assert 'ICE_BUDGET = 5400' in ''.join(revised[30]['source'])
    assert 'assert _stage_meta' in ''.join(revised[48]['source'])
    def unpack35(s):
        return zlib.decompress(base64.b64decode(ast.literal_eval(ast.parse(s).body[1].value))).decode()
    old35, new35 = unpack35(first[35]), unpack35(second[35])
    for src in (''.join(revised[41]['source']),new35):
        func = next(n for n in ast.parse(src).body if getattr(n,'name',None)=='forward_plan')
        assert builder.digest((ast.get_source_segment(src,func)+'\n').encode())==new['planner_sha256']
    assert new35[new35.index('        # 6. STRICT'):]==old35[old35.index('        # 6. STRICT'):]
    assert 'if _is_rerun else 2400.0' in new35
    assert 'cpu_ice' in new35 and 'cpu_gl' in new35
    assert new35[new35.index('def _run_e143'):new35.index('        # 5. Run ICEBERG')] == \
        old35[old35.index('def _run_e143'):old35.index('        # 5. Run ICEBERG')]


def test_sensitivity_scores_follow_planned_candidates_only():
    from scripts.evaluate_choice79_forward import masked
    sp = dict(mode='positive', adduct='[M+H]+', ce_ev=[20])
    items = [dict(mid=k, cands=['CC', 'CO'], spectra=s) for k,s in [('a',[sp]),('b',[sp]),('c',[])]]
    scores = {'a':{'CC':0.0,'CO':.5}, 'b':{'CC':1.0,'CO':.2}, 'c':{'CC':None,'CO':None}}
    before = copy.deepcopy(scores)
    result, audit = masked(items, scores, 1)
    assert result == {'a':{'CC':0.0}, 'b':{}, 'c':scores['c']} and scores == before
    assert audit['after'] == dict(scores=1, lists=1, single=1)
    assert masked(items, scores, 4)[0] == scores
    with pytest.raises(AssertionError):
        masked(items, dict(scores, a={'CC':0.0,'CN':.5}), 1)


def test_sensitivity_includes_protected_lists_once():
    from scripts.score_choice79_forward import supplementary
    def row(mid, key, d_max):
        return dict(mid=mid, raw_truth_key14=key, ordered_smiles=['CC','CO'], d_max=d_max)
    rows = [row('a','A',.7),row('b','A',.85),row('c','B',.825),row('d','B',.99)]
    new = supplementary(rows, dict(mapping={'a':'list0'}))
    assert new == dict(mapping={'c':'protected0','d':'protected0'}, slates={'protected0':['CC','CO']},
                       reuse={'b':'list0'})


def test_submission_refuses_duplicates_deadline_or_exhaustion():
    from scripts.submit_choice79 import eligible, now
    from datetime import timedelta
    dt = now()
    snap = dict(disabled=False, deadline=(dt+timedelta(minutes=1)).isoformat(), limit=5, today=[1], matches=[])
    eligible(snap,dt)
    for change in (dict(matches=[{'ref':123}]), dict(disabled=True), dict(deadline=dt.isoformat()),
                   dict(today=list(range(5)))):
        with pytest.raises(ValueError):
            eligible(dict(snap, **change),dt)


@pytest.mark.parametrize('interrupted',[True,False])
def test_single_pinned_submission_without_network(tmp_path,interrupted):
    from datetime import timedelta
    from scripts.submit_choice79 import COMP, KERNEL, MESSAGE, VERSION, now, submit_once
    calls = []
    class Response:
        ref = 123
        def __str__(self):
            return '{"ref":123}'
    def send(**kwargs):
        calls.append(kwargs)
        if interrupted:
            raise TimeoutError('Request outcome unknown')
        return Response()
    row = SimpleNamespace(ref=123,date=now(),description=MESSAGE,url=f'/code/{KERNEL}?scriptVersionId=42',
                          status=SimpleNamespace(name='PENDING'),public_score='',error_description='')
    api = SimpleNamespace(competition_submit_code=send,competition_submissions=lambda *a,**kw:[row])
    snap = dict(disabled=False,deadline=(now()+timedelta(minutes=1)).isoformat(),limit=5,today=[1],matches=[])
    proof = dict(snapshot=snap,proof_sha256='fixture')
    if interrupted:
        with pytest.raises(TimeoutError):
            submit_once(api,proof,tmp_path)
    else:
        submit_once(api,proof,tmp_path)
    with pytest.raises(ValueError,match='Previous submission attempt'):
        submit_once(api,proof,tmp_path)
    assert calls == [dict(competition=COMP,file_name='submission.csv',kernel=KERNEL,kernel_version=VERSION,
                          message=MESSAGE)] and VERSION == 2


def test_official_choice79_result_requires_score_and_completed_run():
    from scripts.record_choice79_outcome import decision
    control = dict(public_score=.532)
    for status in ('PENDING','ERROR'):
        assert decision(dict(status=status,public_score='.999'),control)[:2] == (None,None)
    for score,delta in [('.532',0),('.530',-.002),('.535',.003)]:
        assert decision(dict(status='COMPLETE',public_score=score,error=None),control)[:2] == (float(score),delta)
    for score in (None,'','NaN','1.1'):
        with pytest.raises(ValueError):
            decision(dict(status='COMPLETE',public_score=score,error=None),control)


def test_outcome_cross_checks_official_url_reference_and_public_score():
    from scripts.record_choice79_outcome import KERNEL, VERSION, reconcile, submit
    first = dict(ref=42,url=f'/code/{KERNEL}?scriptVersionId=123',description=submit.MESSAGE,
                 date='2026-12-14T19:00:00Z',status='PENDING',public_score=None,error=None)
    scored = dict(first,status='COMPLETE',public_score='.531')
    record = dict(kernel=KERNEL,version=VERSION,event=dict(utc='2026-12-15T01:00:00Z',**scored),
                  snapshot=dict(matches=[scored]))
    assert reconcile(first,None,42) == first
    assert reconcile(first,record,42) == scored
    for change in (dict(version=1),dict(event=dict(scored,public_score='.555')),
                   dict(snapshot=dict(matches=[dict(scored,ref=40)]))):
        with pytest.raises(ValueError):
            reconcile(first,dict(record,**change),42)
    with pytest.raises(ValueError):
        reconcile(dict(first,url=first['url']+'4'),record,42)
    with pytest.raises(ValueError):
        reconcile(dict(scored,public_score='.550'),record,42)
