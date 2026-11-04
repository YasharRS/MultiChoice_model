"""Finite adaptive reservations reuse immutable source and real-score contracts."""
import ast
import base64
from copy import deepcopy
import hashlib
import json
import lzma

import numpy as np
import pytest

from behavioral.research import goal32_gp_search as search
from behavioral.research.joint_intrinsic_domain import key
from tools import build_goal32_adaptive_jobs as builder


def synthetic_history():
    history=search.new_history(dict(task='3class',context='source_0',head_sha256='a'*64,
        objective_sha256='b'*64,support_sha256='c'*64,noise_assumption='unresolved_R1_prior',
        assumed_R1_observation_variance=.01))
    for index,point in enumerate(search.initial_points()):
        row=dict(id=f'initial-{index}',unit_point=point,parameter_key=key('3class','source_0',point),
            evaluation_key=search.evaluation_key(history['identity'],point),
            identity_sha256=history['identity_sha256'],status='valid',held_outcomes_used=False,
            native_measurement_verified=True,measurement_sha256='d'*64,
            objective=float(1+np.sum((np.asarray(point)-.45)**2)),noise_variance=None,
            noise_status='unresolved_R1',constraints={n:0. for n in search.CONSTRAINTS})
        history=search.append_record(history,row)
    return history


def proposal(history,point):
    return search._proposal(history,point,'noise_aware_constrained_native_GP',acquisition=.1)


def test_real_GP_batch_preserves_measurements_and_reserves_only_diverse_unmeasured_points():
    history=synthetic_history();before=deepcopy(history)
    result=builder.propose_batch(history,'3class',3,pool_power=7)
    assert result['status']=='qualified_pending_native_batch'
    assert history==before and result['objective_values_created']==0
    final=result['snapshots'][-1]
    assert final['records'][:3]==history['records']
    assert all(r['status']=='pending' and r['objective'] is None and not r['native_measurement_verified']
               for r in final['records'][3:])
    points=np.array([p['unit_point'] for p in result['proposals']])
    distances=np.linalg.norm(points[:,None,:]-points[None,:,:],axis=2)
    assert np.all(distances[np.triu_indices(3,k=1)]>=.05)
    assert result==builder.propose_batch(history,'3class',3,pool_power=7)


def test_dispatch_guard_reseeds_only_redundant_new_points_without_fantasy_labels(monkeypatch):
    history=synthetic_history();calls=[]
    def fake(current,task,context,**kwargs):
        calls.append((kwargs['seed'],deepcopy(current['records'])))
        if len(current['records'])==3:return proposal(current,[.65]*6)
        if kwargs['seed']==8:return proposal(current,[.65001]*6)
        return proposal(current,[.4]*6)
    monkeypatch.setattr(search,'propose',fake)
    result=builder.propose_batch(history,'3class',2)
    assert result['status']=='qualified_pending_native_batch'
    assert [c[0] for c in calls]==[0,8,9]
    assert len(result['rejected_proposals'])==1
    rejection=result['rejected_proposals'][0]
    assert rejection['reason']=='within_batch_antiredundancy_distance'
    assert rejection['unit_point']==[.65001]*6
    for _,rows in calls:
        assert sum(r['status']=='valid' for r in rows)==3
        assert all(r['objective'] is None for r in rows if r['status']=='pending')


def test_dispatch_guard_stops_after_eight_trials_without_fabricating_a_point(monkeypatch):
    calls=[]
    def fake(current,*args,**kwargs):
        calls.append(kwargs['seed']);return proposal(current,[.65]*6)
    monkeypatch.setattr(search,'propose',fake)
    result=builder.propose_batch(synthetic_history(),'3class',2)
    assert calls==[0,*range(8,16)]
    assert result['status']=='needs_review_before_dispatch'
    assert result['reason']=='finite_diversity_trials_exhausted'
    assert result['qualified_points']==1 and result['new_native_jobs']==0
    assert len(result['rejected_proposals'])==8


def test_failed_center_pending_requests_and_round_limit_do_not_trigger_blind_proposals():
    history=synthetic_history();history['records'][0].update(status='invalid_objective',objective=None,
        reason='numerical nonconvergence')
    with pytest.raises(ValueError,match='fresh center'):builder.propose_batch(history,'3class')
    history=synthetic_history();p=proposal(history,[.7]*6)
    pending=dict(id='pending',unit_point=p['unit_point'],parameter_key=p['parameter_key'],
        identity_sha256=history['identity_sha256'],status='pending',objective=None,held_outcomes_used=False)
    history=search.append_record(history,pending)
    with pytest.raises(ValueError,match='pending native'):builder.propose_batch(history,'3class')
    result=builder.propose_batch(synthetic_history(),'3class',max_points=3)
    assert result['reason']=='operational_round_point_limit' and result['proposals']==[]
    assert result['new_native_jobs']==0


def test_exact_initial_bootstrap_is_retained_except_for_encoded_job_literal():
    old=dict(job='old',bundle_sha256='a'*64)
    token=base64.b64encode(lzma.compress(json.dumps(old).encode())).decode()
    body='import base64,json,lzma\nJOB=json.loads(lzma.decompress(base64.b64decode('+repr(token)+')))\n'
    body+="assert JOB['bundle_sha256']=='"+'a'*64+"'\n# frozen stepping bootstrap\n"
    new=dict(job='new',bundle_sha256='a'*64)
    replaced=builder.replace_notebook_job(body,new)
    tree=ast.parse(replaced);literal=tree.body[1].value.args[0].args[0].args[0]
    actual=json.loads(lzma.decompress(base64.b64decode(ast.literal_eval(literal))))
    assert actual==new
    assert replaced.splitlines()[0]==body.splitlines()[0]
    assert replaced.splitlines()[2:]==body.splitlines()[2:]


def test_portable_reuse_cannot_add_new_code_and_preserves_initial_hashes(tmp_path,monkeypatch):
    work=tmp_path/'work';work.mkdir();monkeypatch.setattr(builder,'WORK',work)
    source=work/'initial';source.mkdir();(source/'decision').mkdir()
    code=source/'decision/model.py';code.write_bytes(b'# frozen original physical model\n')
    manifest=dict(files={'decision/model.py':builder.sha(code),'wheelhouse/immutable.whl':'a'*64})
    (source/'source_manifest.json').write_text(json.dumps(manifest))
    # A later observer file alongside the source is deliberately uninventoried.
    (source/'new_observer.py').write_text('DO_NOT_COPY=True\n')
    destination=work/'adaptive/3class'
    binding=builder.clone_portable(source,destination)
    assert binding==builder.bind(destination/'source_manifest.json')
    assert (destination/'decision/model.py').read_bytes()==code.read_bytes()
    assert not (destination/'new_observer.py').exists()
    assert not (destination/'wheelhouse/immutable.whl').exists()
    with pytest.raises(ValueError,match='fresh source'):builder.clone_portable(source,destination)


def test_active_initial_stage_blocks_future_preparation_before_any_output(tmp_path,monkeypatch):
    work=tmp_path/'work';work.mkdir();monkeypatch.setattr(builder,'WORK',work)
    jobs=tmp_path/'jobs.json';jobs.write_text(json.dumps(dict(run_id='initial-active')))
    folder=work/'kaggle_parallel_vision/initial-active';folder.mkdir(parents=True)
    (folder/'goal32_native_controller.json').write_text('{"status":"running"}')
    before=set(tmp_path.rglob('*'))
    with pytest.raises(ValueError,match='not terminal'):builder.initial_stage(jobs)
    assert set(tmp_path.rglob('*'))==before


def terminal_fixture(tmp_path,monkeypatch):
    """Small synthetic receipt graph; no neural paths or human data are fit."""
    from behavioral.research import goal32_native_objective as native
    monkeypatch.setattr(native,'native_provenance',lambda *args:dict(status='synthetic_test_only'))
    objective=tmp_path/'objective.json';objective.write_text('{}')
    identity=dict(task='3class',context='source_0',head_sha256='a'*64,
        objective_sha256=builder.sha(objective),support_sha256='c'*64,
        noise_assumption='unresolved_R1_prior',assumed_R1_observation_variance=.01)
    initial=search.new_history(identity)
    for i,p in enumerate(search.initial_points()):
        initial=search.append_record(initial,dict(id=str(i),unit_point=p,
            parameter_key=key('3class','source_0',p),evaluation_key=search.evaluation_key(identity,p),
            identity_sha256=initial['identity_sha256'],status='pending',objective=None,held_outcomes_used=False))
    initial_path=tmp_path/'initial.json';initial_path.write_text(json.dumps(initial))
    design=tmp_path/'design.json';design.write_text(json.dumps(dict(bindings=dict(objective_registration=builder.bind(objective)))))
    manifest=tmp_path/'manifest.json';manifest.write_text('{"run_id":"synthetic"}')
    state=tmp_path/'state.json';state.write_text('{"run_id":"synthetic"}')
    endpoint=tmp_path/'endpoints.jsonl';endpoint.write_text('synthetic receipt bytes only\n')
    entries=[dict(task='3class',parameter_key=r['parameter_key'],unit_point=r['unit_point'],
        candidate=dict(mapping_sha256='a'*64),native_paths=540,native_repeats_per_image=1,
        endpoint_path=str(endpoint),endpoint_sha256=builder.sha(endpoint)) for r in initial['records']]
    bank=tmp_path/'bank.json';bank.write_text(json.dumps(dict(schema='verified_six_intrinsic_full_noisy_R1_v30',
        status='verified',design=builder.bind(design),jobs_manifest=builder.bind(manifest),
        terminal_state=builder.bind(state),candidates=entries)))
    history=deepcopy(initial)
    for r in initial['records']:
        folder=tmp_path/r['id'];folder.mkdir();result_path=folder/'result.json'
        result=dict(status='valid',task='3class',context='source_0',parameter_key=r['parameter_key'],
            registration=builder.bind(objective),actual_native_objective=True,score_is_surrogate_prediction=False,
            held_human_outcomes_read=False,native_bank=builder.bind(bank),reference_bank=builder.bind(bank),
            objective=1.,independent_observer_replay_passed=True,all_required_mean_groups_predicted=True,
            choice_metrics={name:{n:0. for n in search.CONSTRAINTS} for name in ('candidate','reference')},
            noise_variance=None)
        result_path.write_text(json.dumps(result))
        (folder/'controller.json').write_text(json.dumps(dict(status='terminal_valid',result=builder.bind(result_path))))
        done=dict(r,status='valid',objective=1.,noise_variance=None,noise_status='unresolved_R1',
            native_measurement_verified=True,measurement_sha256=builder.sha(result_path),
            measurement=builder.bind(result_path),constraints={n:0. for n in search.CONSTRAINTS})
        history=search.resolve_record(history,r['id'],done)
    path=tmp_path/'terminal.json';path.write_text(json.dumps(history))
    stage=dict(design=dict(reserved_histories={'3class':builder.bind(initial_path)}),objective=builder.bind(objective))
    return path,history,stage


def test_history_accepts_only_resolved_preserved_score_receipts(tmp_path,monkeypatch):
    path,history,stage=terminal_fixture(tmp_path,monkeypatch)
    assert builder.verify_terminal_history(path,'3class',stage)==history
    # Self-consistent history chaining still cannot replace an actual J.
    changed=deepcopy(history);changed['records'][1]['objective']=999.
    changed['transitions'][1]['terminal_record_sha256']=search.fingerprint(changed['records'][1])
    path.write_text(json.dumps(changed))
    with pytest.raises(ValueError,match='valid J'):builder.verify_terminal_history(path,'3class',stage)


def test_history_cannot_claim_zero_measured_R1_variance(tmp_path,monkeypatch):
    path,history,stage=terminal_fixture(tmp_path,monkeypatch)
    history['records'][1]['noise_variance']=0.
    history['transitions'][1]['terminal_record_sha256']=search.fingerprint(history['records'][1])
    path.write_text(json.dumps(history))
    with pytest.raises(ValueError,match='unresolved R1'):builder.verify_terminal_history(path,'3class',stage)


def test_single_task_and_six_job_preparations_cannot_reserve_same_history_twice(tmp_path,monkeypatch):
    monkeypatch.setattr(builder,'WORK',tmp_path)
    first=tmp_path/'3class.json';first.write_text('{}')
    second=tmp_path/'4class.json';second.write_text('{}')
    stage=dict(manifest_binding=dict(path='initial-stage',sha256='a'*64))
    prepared={'3class':dict(history_path=first),'4class':dict(history_path=second)}
    receipt=builder.reserve_preparation_intents(stage,{'3class':prepared['3class']},'single-task')
    original=receipt['3class'].read_bytes()
    with pytest.raises(FileExistsError,match='terminal task history'):
        builder.reserve_preparation_intents(stage,prepared,'six-jobs')
    assert receipt['3class'].read_bytes()==original
    # The failed overlapping attempt must not reserve the other task.
    second_receipt=builder.reserve_preparation_intents(stage,{'4class':prepared['4class']},'other-task')
    assert builder.read(second_receipt['4class'])['run_id']=='other-task'
