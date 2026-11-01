"""Synthetic provenance/plumbing checks; not native neuronal validation."""
import copy,json,zipfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from behavioral.pilot.common import sha,THRESHOLDS
from behavioral.research.case_intrinsic_control_grid import make_plan
from tools import collect_case_control_images as collector


class Capsule:
    def __init__(self,k):
        self.classes=tuple(range(k));self.cases={'causal-kernel':dict(mapping_sha256='a'*64)}
    def gain_hz(self,name,multiplier):return 40.*multiplier/2
    def evidence(self,*args):raise AssertionError('Technical controls must not inspect images')


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value),encoding='utf-8');return path


def rows_for(plan,k,ref='owner/controls'):
    rows=[]
    for batch in plan['batches']:
        for h in THRESHOLDS:
            for slot,item in enumerate(batch['items']):
                blank=item['control']=='background'
                choice=-1 if blank else item['preferred'] if item['control']=='preferred' else 0
                rows.append(dict(task=f'{k}class',candidate=batch['setting']['id'],setting=batch['setting'],
                    threshold_hz=h,phase=batch['phase'],batch=batch['index'],slot=slot,**item,
                    choice=choice,tie=False,timeout=blank,L_s=None if blank else .3,gap_hz=None if blank else 10.,
                    physical_native_path=dict(ref=ref,version=1,batch=batch['index'],slot=slot,seed=1729)))
    return rows


def control_fixture(tmp_path,k=3):
    plan=make_plan(Capsule(k),f'{k}class');rows=rows_for(plan,k)
    endpoint=tmp_path/'controls.jsonl'
    endpoint.write_text(''.join(json.dumps(z)+'\n' for z in rows),encoding='utf-8')
    bundle=tmp_path/'control-source.zip';bundle.write_bytes(b'synthetic control source identity')
    job=dict(job='controls',kernel_slug='owner/controls',tasks=[f'{k}class'],n_choices=k,
        native_plan=plan,bundle_path=str(bundle),bundle_sha256=sha(bundle))
    manifest=write(tmp_path/'control_jobs.json',dict(run_id='synthetic-controls',jobs=[job]))
    state=write(tmp_path/'control_state.json',dict(run_id='synthetic-controls',jobs={'controls':dict(status='COMPLETE',version_number=1,ref=job['kernel_slug'])}))
    inv=write(tmp_path/'control_inventory.json',dict(backup_complete=True,ref=job['kernel_slug'],version_number=1))
    bg,pref=collector.control_statistics(rows,plan['candidates'],k)
    summary=dict(task=f'{k}class',ref=job['kernel_slug'],version=1,status='verified',errors=[],verified_batches=32,
        native_trials=640,image_trials=0,human_fitting_allowed=False,inventory_sha256=sha(inv),
        endpoint_path=str(endpoint),endpoint_sha256=sha(endpoint),plan_sha256=plan['plan_sha256'],
        source_bundle_sha256=job['bundle_sha256'],background_crossings=bg,preferred_controls=pref,
        threshold_eligibility={c:{h:bg[c][h]<=1 and pref[c][h]['eligible'] for h in bg[c]} for c in bg})
    proof=write(tmp_path/'control_proof.json',dict(schema='case_intrinsic_controls_verified_bank_v1',status='verified',
        run_id='synthetic-controls',jobs_manifest_sha256=sha(manifest),deployment_sha256=sha(state),jobs=[summary]))
    selection=collector.protocol.select_coordinates(summary,f'{k}class',plan['candidates'])
    binding=dict(proof=str(proof),proof_sha256=sha(proof),job_manifest=str(manifest),job_manifest_sha256=sha(manifest),
        state=str(state),state_sha256=sha(state),inventory=str(inv),inventory_sha256=sha(inv),
        endpoint_path=str(endpoint),endpoint_sha256=sha(endpoint),ref=job['kernel_slug'],version=1,task=f'{k}class',
        selection=selection,selected_coordinates=selection['selected_coordinates'],
        qualifying_policies={p['control_candidate_id']:p['qualifying_thresholds_hz'] for p in selection['selected_coordinates']})
    image=dict(job='images',kernel_slug='owner/images',tasks=[f'{k}class'],n_choices=k,
        case_control_selection=binding,case_control_feasible_image_search=True,frozen_case_comparison=False,
        kernel_comparison=False,recurrent_fitting=True,snn_training=False,human_data_uploaded=False,human_fitting=False,
        snn_case='original',varied_intrinsic_dimensions=['w_plus','inhibition_scale'],
        native_plan=dict(stage=collector.protocol.STAGE,sources_per_class=10,
            candidates=collector.protocol.candidates(summary,f'{k}class',plan['candidates'])))
    return SimpleNamespace(image=image,control_job=job,plan=plan,rows=rows,summary=summary,
        proof=proof,state=state,manifest=manifest,inventory=inv,endpoint=endpoint,bundle=bundle)


def rebind_endpoints(fixture,rows):
    """Rebind hashes to test semantic guards,rather than only hash rejection."""
    fixture.endpoint.write_text(''.join(json.dumps(z)+'\n' for z in rows),encoding='utf-8')
    proof=json.loads(fixture.proof.read_text());proof['jobs'][0]['endpoint_sha256']=sha(fixture.endpoint)
    write(fixture.proof,proof);b=fixture.image['case_control_selection']
    b['endpoint_sha256']=sha(fixture.endpoint);b['proof_sha256']=sha(fixture.proof)


@pytest.mark.parametrize('k',(3,4))
def test_all4480_control_endpoints_reproduce_same_background_preferred_gates(k):
    plan=make_plan(Capsule(k),f'{k}class');rows=rows_for(plan,k)
    assert len(rows)==4480
    bg,pref=collector.control_statistics(rows,plan['candidates'],k)
    assert len(bg)==len(pref)==16
    assert all(v==0 for a in bg.values() for v in a.values())
    assert all(p['eligible'] and p['preferred_accuracy']==p['unique_fraction']==1. for a in pref.values() for p in a.values())
    assert {p['n'] for a in pref.values() for p in a.values()}=={20-20//(k+1)}
    first=plan['candidates'][0]['id'];rows=copy.deepcopy(rows)
    changed=[z for z in rows if z['candidate']==first and z['threshold_hz']==10. and z['control']=='background']
    changed[0].update(timeout=False,choice=0,L_s=.3,gap_hz=10.)
    one,_=collector.control_statistics(rows,plan['candidates'],k);assert one[first]['10.0']==1
    changed[1].update(timeout=False,choice=0,L_s=.3,gap_hz=10.)
    two,_=collector.control_statistics(rows,plan['candidates'],k);assert two[first]['10.0']==2


@pytest.mark.parametrize('k',(3,4))
def test_exact_completed_control_source_yields_geometry_and_frozen_scope(tmp_path,k):
    f=control_fixture(tmp_path,k);summary,candidates,selection=collector.checked_control(f.image)
    assert summary==f.summary and candidates==f.plan['candidates']
    assert selection==f.image['case_control_selection']['selection']
    assert selection['human_outcomes_used'] is selection['image_scores_used'] is False
    assert selection['additional_intrinsic_coordinate_values']==0
    scope=collector.scope(f.image)
    assert scope['original_full_neuron_count_preserved'] and scope['image_or_human_scores_used_for_coordinate_selection'] is False
    assert scope['full_human_fit_acceptance_met'] is False


@pytest.mark.parametrize('mutation',('short','duplicate','wrong_condition','unexpected_candidate'))
def test_control_statistics_reject_missing_duplicate_and_mixed_conditions(mutation):
    plan=make_plan(Capsule(3),'3class');rows=rows_for(plan,3)
    if mutation=='short':rows.pop()
    elif mutation=='duplicate':rows[-1]=rows[-2]
    elif mutation=='wrong_condition':rows[0]['control']='preferred'
    else:rows[0]['candidate']='unregistered'
    with pytest.raises(ValueError):collector.control_statistics(rows,plan['candidates'],3)


@pytest.mark.parametrize('fields',[
    dict(choice=3),dict(choice=-2),dict(choice=True),dict(choice=0.),dict(tie=1),dict(timeout=np.bool_(False)),
    dict(choice=0,tie=True,timeout=False),dict(choice=0,tie=False,timeout=True),
    dict(choice=-1,tie=False,timeout=False),dict(choice=-1,tie=True,timeout=True),
    dict(L_s=None),dict(L_s=-.1),dict(gap_hz=float('nan')),dict(gap_hz=True)])
def test_control_statistics_reject_impossible_or_nonliteral_outcomes(fields):
    plan=make_plan(Capsule(3),'3class');rows=rows_for(plan,3)
    row=next(r for r in rows if r['control']=='preferred');row.update(fields)
    with pytest.raises(ValueError):collector.control_statistics(rows,plan['candidates'],3)


def test_rehashed_impossible_outcome_is_rejected_by_checked_control(tmp_path):
    f=control_fixture(tmp_path);rows=copy.deepcopy(f.rows)
    next(r for r in rows if r['control']=='preferred')['choice']=3
    rebind_endpoints(f,rows)
    with pytest.raises(ValueError,match='disjoint'):collector.checked_control(f.image)


@pytest.mark.parametrize('field',('proof','state','job_manifest','inventory','endpoint_path'))
def test_changed_bound_control_file_fails_closed_before_selection(tmp_path,field):
    f=control_fixture(tmp_path);p=Path(f.image['case_control_selection'][field]);p.write_bytes(p.read_bytes()+b' ')
    with pytest.raises(ValueError):collector.checked_control(f.image)


@pytest.mark.parametrize('mutation',('slot','source_identity','preferred','candidate','setting','phase','threshold','native_ref','native_version'))
def test_rehashed_endpoint_must_still_match_exact_control_plan_slot_and_native_path(tmp_path,mutation):
    f=control_fixture(tmp_path);rows=copy.deepcopy(f.rows)
    index=next(i for i,r in enumerate(rows) if r.get('control')=='preferred');r=rows[index]
    if mutation=='slot':r['slot']=20
    elif mutation=='source_identity':r['source_id']='an-image'
    elif mutation=='preferred':r['preferred']=(r['preferred']+1)%3
    elif mutation=='candidate':r['candidate']=f.plan['candidates'][1]['id']
    elif mutation=='setting':r['setting']=copy.deepcopy(r['setting']);r['setting']['gain']=16.
    elif mutation=='phase':r['phase']='intrinsic_search'
    elif mutation=='threshold':r['threshold_hz']=13.
    elif mutation=='native_ref':r['physical_native_path']['ref']='another/source'
    else:r['physical_native_path']['version']=2
    rebind_endpoints(f,rows)
    with pytest.raises(ValueError):collector.checked_control(f.image)


def test_rehashed_state_inventory_and_selection_cannot_relax_control_guards(tmp_path):
    f=control_fixture(tmp_path);b=f.image['case_control_selection'];state=json.loads(f.state.read_text())
    state['jobs']['controls']['version_number']=2;write(f.state,state)
    proof=json.loads(f.proof.read_text());proof['deployment_sha256']=sha(f.state);write(f.proof,proof)
    b.update(state_sha256=sha(f.state),proof_sha256=sha(f.proof))
    with pytest.raises(ValueError,match='exact completed'):collector.checked_control(f.image)
    state['jobs']['controls']['version_number']=1;write(f.state,state)
    proof['deployment_sha256']=sha(f.state);write(f.proof,proof);b.update(state_sha256=sha(f.state),proof_sha256=sha(f.proof))
    b['selection']['selected_coordinates'][0]['w_plus']=1.4
    with pytest.raises(ValueError,match='Coordinates'):collector.checked_control(f.image)


def parent_fixture(tmp_path,monkeypatch):
    root=tmp_path/'repo';root.mkdir();monkeypatch.setattr(collector,'ROOT',root)
    plan_path=root/collector.PLAN_MODULE;plan_path.parent.mkdir(parents=True);plan_path.write_bytes(b'registered image plan')
    files={'decision/model.py':b'full native neuron source','bridge/frozen_case_capsule.py':b'unchanged frozen reader',
        'validation_evidence/tunable/report.json':b'preserved full-neuron validation'}
    import hashlib
    hashes={n:hashlib.sha256(b).hexdigest() for n,b in files.items()}
    parent=tmp_path/'parent.zip'
    def zipped(path,payloads,source):
        with zipfile.ZipFile(path,'w') as z:
            for n,b in payloads.items():z.writestr(n,b)
            z.writestr('source_manifest.json',json.dumps(source))
    zipped(parent,files,dict(files=hashes))
    child_files=dict(files,**{collector.PLAN_MODULE:plan_path.read_bytes()})
    child_source=dict(files=dict(hashes,**{collector.PLAN_MODULE:sha(plan_path)}),
        image_parent_bundle_sha256=sha(parent),image_retained_files_sha256=hashes)
    child=tmp_path/'child.zip';zipped(child,child_files,child_source)
    base=dict(job='parent',kernel_slug='owner/parent',tasks=['3class'],snn_case='original',snn_case_identity=dict(identity='frozen'),
        expected_checkpoint_sha256={'3class':'a'*64},evidence_capsule=dict(manifest_sha256='b'*64),bundle_path=str(parent),bundle_sha256=sha(parent))
    jobs=write(tmp_path/'parent_jobs.json',dict(run_id='parent-run',jobs=[base]))
    run=root.parent/'work/kaggle_parallel_vision/parent-run'
    state=write(run/'deployment.json',dict(jobs={'parent':dict(status='COMPLETE',version_number=1,ref=base['kernel_slug'])}))
    inv=write(run/'artifact_inventory/parent.json',dict(backup_complete=True))
    ep=tmp_path/'parent_endpoints.jsonl';ep.write_text('independently reviewed endpoints')
    summary=dict(ref=base['kernel_slug'],status='verified',version=1,errors=[],source_bundle_sha256=sha(parent),
        inventory_sha256=sha(inv),endpoint_path=str(ep),endpoint_sha256=sha(ep))
    proof=write(tmp_path/'parent_proof.json',dict(schema='matched_frozen_SNN_wang_verified_bank_v1',status='verified',
        run_id='parent-run',jobs_manifest_sha256=sha(jobs),deployment_sha256=sha(state),jobs=[summary]))
    job=dict(base,bundle_path=str(child),bundle_sha256=sha(child),native_parent_bundle_path=str(parent),native_parent_bundle_sha256=sha(parent),
        native_parent_jobs_manifest=str(jobs),native_parent_jobs_manifest_sha256=sha(jobs),
        native_parent_proof=str(proof),native_parent_proof_sha256=sha(proof),native_parent_ref=base['kernel_slug'])
    return SimpleNamespace(job=job,source=child_source,files=child_files,zipped=zipped,child=child,proof=proof,state=state,inv=inv,ep=ep,plan=plan_path)


def test_entire_parent_payload_retained_and_only_one_registered_plan_module_added(tmp_path,monkeypatch):
    f=parent_fixture(tmp_path,monkeypatch);result=collector.parent_lineage(f.job)
    assert result['all_parent_files_preserved'] and result['retained_files']==3


@pytest.mark.parametrize('mutation',('bundle_hash','payload','changed_parent_digest','extra_file','missing_parent','retained_map','local_plan','duplicate_zip_member'))
def test_parent_lineage_rejects_actual_child_payload_or_declared_source_substitutions(tmp_path,monkeypatch,mutation):
    f=parent_fixture(tmp_path,monkeypatch)
    if mutation=='bundle_hash':f.job['bundle_sha256']='0'*64
    elif mutation=='local_plan':f.plan.write_bytes(b'changed local interpretation')
    elif mutation=='duplicate_zip_member':
        with zipfile.ZipFile(f.child,'a') as archive,pytest.warns(UserWarning):
            archive.writestr('decision/model.py',f.files['decision/model.py'])
        f.job['bundle_sha256']=sha(f.child)
    else:
        files,source=copy.deepcopy(f.files),copy.deepcopy(f.source)
        if mutation=='payload':files['decision/model.py']=b'lighter neurons but unchanged declared digest'
        elif mutation in ('extra_file','changed_parent_digest'):
            import hashlib
            name='decision/light.py' if mutation=='extra_file' else 'decision/model.py'
            files[name]=b'new neuron approximation';source['files'][name]=hashlib.sha256(files[name]).hexdigest()
        elif mutation=='missing_parent':files.pop('decision/model.py');source['files'].pop('decision/model.py')
        else:source['image_retained_files_sha256'].pop('decision/model.py')
        f.zipped(f.child,files,source);f.job['bundle_sha256']=sha(f.child)
    with pytest.raises(ValueError):collector.parent_lineage(f.job)


@pytest.mark.parametrize('field',('state','inv','ep'))
def test_independently_verified_parent_state_inventory_and_endpoints_remain_bound(tmp_path,monkeypatch,field):
    f=parent_fixture(tmp_path,monkeypatch);p=getattr(f,field);p.write_bytes(p.read_bytes()+b' ')
    with pytest.raises(ValueError):collector.parent_lineage(f.job)


def test_numerical_body_code_identity_and_only_two_copied_globals_change():
    before=dict(collector.native.verify.__globals__);auditor=collector.numerical_auditor()
    assert auditor.__code__ is collector.native.verify.__code__
    assert auditor.__defaults__ is collector.native.verify.__defaults__
    assert auditor.__globals__ is not collector.native.verify.__globals__
    assert set(auditor.__globals__)==set(before)
    changed={k for k in before if auditor.__globals__[k] is not before[k]}
    assert changed=={'controlled_coupling_scope','reconstruct_plan'}
    assert auditor.__globals__['controlled_coupling_scope'] is collector.scope
    assert auditor.__globals__['reconstruct_plan'] is collector.reconstruct_plan
    assert all(collector.native.verify.__globals__[k] is v for k,v in before.items())
    assert sha(collector.native.__file__)==collector.KERNEL_SHA256


def test_changed_kernel_hash_cannot_create_an_auditor(monkeypatch):
    monkeypatch.setattr(collector,'sha',lambda path:'0'*64)
    with pytest.raises(ValueError,match='kernel changed'):collector.numerical_auditor()


@pytest.mark.parametrize('saved',({'status':'RUNNING','version_number':1},{'status':'COMPLETE','version_number':2}))
def test_image_worker_must_be_exact_terminal_v1_before_artifact_access(tmp_path,monkeypatch,saved):
    monkeypatch.setattr(collector,'scope',lambda job:None);monkeypatch.setattr(collector,'budget_scope',lambda job:None)
    monkeypatch.setattr(collector,'parent_lineage',lambda job:{})
    auditor=collector.numerical_auditor();original_inventory=collector.native.Inventory
    auditor.__globals__['Inventory']=lambda *a:pytest.fail('No artifacts before exactv1completion')
    monkeypatch.setattr(collector,'numerical_auditor',lambda:auditor)
    value=dict(tasks=['3class'],n_choices=3,kernel_slug='owner/images',job='images')
    result=collector.verify(value,saved,tmp_path,tmp_path)
    assert result['status']=='invalid' and 'exact v1' in result['errors'][0]
    assert collector.native.Inventory is original_inventory


def test_partial_image_backup_and_budget_failure_have_no_valid_endpoints(tmp_path,monkeypatch):
    monkeypatch.setattr(collector,'scope',lambda job:None);monkeypatch.setattr(collector,'budget_scope',lambda job:None)
    monkeypatch.setattr(collector,'parent_lineage',lambda job:{})
    auditor=collector.numerical_auditor();auditor.__globals__['Inventory']=lambda *a:SimpleNamespace(value={'backup_complete':False})
    monkeypatch.setattr(collector,'numerical_auditor',lambda:auditor)
    value=dict(tasks=['3class'],n_choices=3,kernel_slug='owner/images',job='images')
    result=collector.verify(value,dict(status='COMPLETE',version_number=1),tmp_path,tmp_path)
    assert result['status']=='invalid' and 'preserved' in result['errors'][0]
    assert 'endpoint_path' not in result
    def denied(job):raise ValueError('Budget authorization changed')
    monkeypatch.setattr(collector,'budget_scope',denied)
    result=collector.verify(value,dict(status='COMPLETE',version_number=1),tmp_path,tmp_path)
    assert result['status']=='invalid' and 'Budget authorization' in result['errors'][0]
    assert not list(tmp_path.glob('*endpoints*'))
