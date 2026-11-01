"""Synthetic prospective planning/budget/source checks; no actual preparation."""
from copy import deepcopy
import hashlib,io,json
from pathlib import Path
import zipfile
import numpy as np
import pytest
from behavioral.pilot.common import THRESHOLDS,NOISES,sha
from behavioral.pilot.gpu import validate_plan
from behavioral.research.case_intrinsic_control_grid import candidates as control_grid
from behavioral.research.case_control_feasible_image_plan import (
    STAGE,select_coordinates,candidates,make_plan,ALREADY_IMAGE_TESTED)
from behavioral.research.connector_gpu import batch_input
from decision.config import WangConfig
from decision.extended import ExtendedCircuit
from tools.prepare_control_feasible_case_images import (
    source_bundle,approved_budget,timing_forecast,verified_source,prepare,PLAN_MODULE,PHASE,ACCOUNTS,BUDGET_ROUNDS)


def summary(k=3):
    value=dict(task=f'{k}class',version=1,status='verified',errors=[],verified_batches=32,native_trials=640,
        image_trials=0,human_fitting_allowed=False,background_crossings={},preferred_controls={},threshold_eligibility={})
    for candidate in control_grid():
        name=candidate['id'];value['background_crossings'][name]={str(h):0 for h in THRESHOLDS}
        value['preferred_controls'][name]={str(h):dict(n=20-20//(k+1),unique_fraction=1.,
            preferred_accuracy=1.,recall=[1.]*k,eligible=True) for h in THRESHOLDS}
        value['threshold_eligibility'][name]={str(h):True for h in THRESHOLDS}
    return value


class Capsule:
    def __init__(self,k,case='original'):
        self.classes=tuple('class'+str(i) for i in range(k));self.k=k
        self.cases={'causal-kernel':dict(mapping_sha256=case+'-frozen-mapping')}
        self.samples={'test_noisy':[dict(source_id=f'class{label}/{image}',label=label,noise_level=noise)
            for label in range(k) for image in range(36) for noise in NOISES]}
    def gain_hz(self,name,multiplier):return 40.*multiplier
    def evidence(self,name,item):
        assert name=='causal-kernel';row=self.samples[item['split']][item['index']]
        assert all(item[key]==row[key] for key in ('source_id','label','noise_level'))
        e=np.full((30,self.k),.02);e[:,row['label']]=.1
        return e


def pair(candidate):return tuple(candidate['circuit'][key] for key in ('w_plus','inhibition_scale'))


def test_geometry_then_two_registered_gains_never_control_loss_or_id_parsing():
    s=summary();grid=control_grid();selection=select_coordinates(s,'3class',grid)
    assert [(c['w_plus'],c['inhibition_scale']) for c in selection['selected_coordinates']]==[(1.8,1.2),(1.5,1.2)]
    assert all(tuple(c['circuit'][key] for key in ('w_plus','inhibition_scale')) not in ALREADY_IMAGE_TESTED
        for c in selection['selected_coordinates'])
    rows=candidates(s,'3class',grid)
    assert len(rows)==4 and [r['gain'] for r in rows]==[8.,16.,8.,16.]
    assert pair(rows[0])==pair(rows[1]) and pair(rows[2])==pair(rows[3])
    assert all(r['contrast']==1 and r['window_ms']==1000 for r in rows)
    # Weaken passing controls without changing feasibility. Geometry must not
    # start ranking these candidates by preferred-control performance.
    other=deepcopy(s)
    for name,thresholds in other['preferred_controls'].items():
        for response in thresholds.values():response.update(unique_fraction=.9,preferred_accuracy=.8,recall=[.8]*3)
        other['background_crossings'][name]={str(h):1 for h in THRESHOLDS}
    assert [(r['w_plus'],r['inhibition_scale']) for r in select_coordinates(other,'3class',grid)['selected_coordinates']]==[
        (r['w_plus'],r['inhibition_scale']) for r in selection['selected_coordinates']]
    # IDs need not encode parameters: only bound dictionary values may do so.
    renamed=deepcopy(grid);renamed_summary=deepcopy(s)
    for number,row in enumerate(renamed):
        old=row['id'];row['id']='opaque-'+str(number)
        for field in ('background_crossings','preferred_controls','threshold_eligibility'):
            renamed_summary[field][row['id']]=renamed_summary[field].pop(old)
    assert [pair(r) for r in candidates(renamed_summary,'3class',renamed)]==[pair(r) for r in rows]


def test_background_flag_is_not_mistaken_for_all_class_preferred_eligibility():
    s=summary();grid=control_grid();bad=grid[-1]['id']
    for response in s['preferred_controls'][bad].values():
        response.update(unique_fraction=1.,preferred_accuracy=2/3,recall=[0.,1.,1.],eligible=False)
    # Some collectors expose BACKGROUND-ONLY true at this point. It must not
    # bypass the separate requirement for positive recall in every class.
    assert all(s['threshold_eligibility'][bad].values())
    selection=select_coordinates(s,'3class',grid)
    assert not selection['all_control_witnesses'][bad]['qualifying_thresholds_hz']
    assert bad not in {r['control_candidate_id'] for r in selection['selected_coordinates']}
    # A collector exposing the combined flag instead yields identical choices.
    other=deepcopy(s);other['threshold_eligibility'][bad]={str(h):False for h in THRESHOLDS}
    rebuilt=select_coordinates(other,'3class',grid)
    assert selection['selected_coordinates']==rebuilt['selected_coordinates']
    assert selection['all_control_witnesses']==rebuilt['all_control_witnesses']
    assert selection['control_summary_sha256']!=rebuilt['control_summary_sha256']


def test_no_feasible_untested_point_stops_without_relaxing_gates_and_one_point_means_two_settings():
    s=summary();grid=control_grid()
    for name in s['background_crossings']:s['background_crossings'][name]={str(h):2 for h in THRESHOLDS}
    with pytest.raises(ValueError,match='No untested'):select_coordinates(s,'3class',grid)
    # The already tested default and inhibition point do not warrant another
    # image job, even when they are the only technically successful points.
    for row in grid:
        if pair(row) in ALREADY_IMAGE_TESTED:s['background_crossings'][row['id']]={str(h):0 for h in THRESHOLDS}
    with pytest.raises(ValueError,match='No untested'):select_coordinates(s,'3class',grid)
    name=grid[0]['id'];s['background_crossings'][name]={str(h):0 for h in THRESHOLDS}
    assert len(candidates(s,'3class',grid))==2
    assert len(make_plan(Capsule(3),'3class',s,grid)['batches'])==24


@pytest.mark.parametrize('k',(3,4))
def test_complete_paired_plan_and_actual_schedule_keep_full_circuit_and_frozen_case(k):
    s=summary(k);grid=control_grid();cap=Capsule(k)
    plan=make_plan(cap,f'{k}class',s,grid);validate_plan(plan)
    assert plan['stage']==STAGE and len(plan['batches'])==48
    assert plan['coverage']['image_trials']==4*50*k
    assert plan['coverage']['native_control_paths']==160
    assert plan['coverage']['native_paths']==4*(50*k+40)
    assert plan['coverage']['padded_slots']==(200 if k==3 else 0)
    assert plan['coverage']['native_repeats_per_image']==1
    assert not plan['full_human_fit_acceptance_met'] and plan['human_outcomes_included'] is False
    assert plan['fixed_neural']==dict(neurons_per_replica=2000,batch_size=20,dt_ms=.1,duration_ms=3000.,
        stimulus_on_ms=50.,method='euler',dtype='float64')
    assert all([b['items'] for b in plan['batches'][offset:offset+12]]==[b['items'] for b in plan['batches'][:12]]
        for offset in (12,24,36))
    trained=make_plan(Capsule(k,'trained'),f'{k}class',s,grid)
    assert trained['coordinate_selection']==plan['coordinate_selection']
    assert trained['sources']==plan['sources'] and [b['items'] for b in trained['batches']]==[b['items'] for b in plan['batches']]
    assert trained['batches'][0]['setting']['mapping_sha256']!=plan['batches'][0]['setting']['mapping_sha256']
    cfg=WangConfig(k,batch_size=20,stim_on_ms=50,stim_off_ms=1050)
    assert (cfg.n_e,cfg.n_i,cfg.pool_size,cfg.dt_ms)==(1600,400,240,.1)
    for offset in (0,12):
        evidence,gain,slots,p,schedule=batch_input(cap,plan['batches'][offset],cfg)
        assert slots==list(range(20)) and not schedule.any() and not evidence.any()
        assert p.to_dict()==plan['batches'][offset]['setting']['circuit']
    # Physical control Hz remain identical when the conversion gain changes.
    left=batch_input(cap,plan['batches'][1],cfg)[-1]
    right=batch_input(cap,plan['batches'][13],cfg)[-1]
    np.testing.assert_array_equal(left,right)
    # Image input gain really doubles; no per-image normalization erases it.
    image8=batch_input(cap,plan['batches'][2],cfg)[-1]
    image16=batch_input(cap,plan['batches'][14],cfg)[-1]
    np.testing.assert_array_equal(image16,2*image8)
    assert not image8[:500].any() and not image8[10500:].any()


@pytest.mark.parametrize('change',[dict(status='running'),dict(native_trials=639),dict(verified_batches=31),
                                 dict(image_trials=1),dict(human_fitting_allowed=True)])
def test_incomplete_or_wrong_scope_controls_rejected(change):
    s=summary();s.update(change)
    with pytest.raises(ValueError,match='verified640'):select_coordinates(s,'3class',control_grid())


def test_changed_fixed_circuit_generator_and_missing_thresholds_rejected():
    s=summary();grid=control_grid();wrong=deepcopy(grid);wrong[0]['circuit']['background_scale']=1.1
    with pytest.raises(ValueError,match='registered control grid'):select_coordinates(s,'3class',wrong)
    wrong=deepcopy(grid);wrong[0]['gain']=16
    with pytest.raises(ValueError,match='registered control grid'):select_coordinates(s,'3class',wrong)
    wrong=deepcopy(s);del wrong['preferred_controls'][grid[0]['id']]['25.0']
    with pytest.raises(ValueError,match='seven'):select_coordinates(wrong,'3class',grid)
    wrong=deepcopy(s);wrong['preferred_controls'][grid[0]['id']]['20.0']['eligible']=False
    with pytest.raises(ValueError,match='flag differs'):select_coordinates(wrong,'3class',grid)
    wrong=deepcopy(s);wrong['background_crossings'][grid[0]['id']]['20.0']=True
    with pytest.raises(ValueError,match='counts'):select_coordinates(wrong,'3class',grid)


def archive(files):
    stream=io.BytesIO()
    with zipfile.ZipFile(stream,'w') as z:
        for name,data in files.items():z.writestr(name,data)
        z.writestr('source_manifest.json',json.dumps(dict(files={n:hashlib.sha256(v).hexdigest() for n,v in files.items()})))
    return stream.getvalue()


def test_source_adds_one_module_and_preserves_every_parent_runtime_capsule_and_fixture_byte():
    files={'decision/extended.py':b'full2000native','validation_evidence/tunable/a.npz':b'CPU reference',
        'behavioral/research/connector_gpu.py':b'native runtime','bridge/evidence_capsule.py':b'parent reader',
        'evidence_inputs/manifest.json':b'exact case capsule','wheelhouse/pinned.whl':b'pinned wheels'}
    base=archive(files);digest=hashlib.sha256(base).hexdigest();raw,source=source_bundle(base,digest,b'new plan only')
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        assert set(z.namelist())==set(files)|{PLAN_MODULE,'source_manifest.json'}
        assert all(z.read(n)==value for n,value in files.items())
        assert z.read(PLAN_MODULE)==b'new plan only' and z.testzip() is None
    assert source['image_retained_files_sha256']=={n:hashlib.sha256(v).hexdigest() for n,v in files.items()}
    assert source['image_parent_bundle_sha256']==digest and source['image_neuronal_runtime_changed'] is False
    assert source_bundle(base,digest,b'new plan only')[0]==raw
    with pytest.raises(ValueError,match='bundle'):source_bundle(base,'changed',b'plan')
    duplicate=archive(dict(files,**{PLAN_MODULE:b'old plan'}))
    with pytest.raises(ValueError,match='overwrite'):source_bundle(duplicate,hashlib.sha256(duplicate).hexdigest(),b'new')


def approval(path,**changed):
    record=dict(schema='research_phase_budget_authorization_v1',phase=PHASE,user_approved=True,accounts=list(ACCOUNTS),
        account_cap_seconds=18000,per_notebook_cap_seconds=3600,reserved_save_seconds=300,related_budget_rounds=list(BUDGET_ROUNDS),
        earlier_attempts_remain_charged=True,existing_submitted_jobs_unchanged=True,approval_source='Explicit user response: بله، سقف ۵ ساعت برای هر حساب')
    record.update(changed);path.write_text(json.dumps(record,ensure_ascii=False),encoding='utf-8');return sha(path)


def test_approved_five_hour_phase_keeps_all_costs_and_requires_complete_forecast(tmp_path):
    path=tmp_path/'approval.json';digest=approval(path)
    budget,binding=approved_budget(path,digest,'aahm18766',12000.,2720)
    assert budget==3600 and binding['sha256']==digest
    with pytest.raises(ValueError,match='budget'):approved_budget(path,digest,'aahm18766',16000.,2720)
    with pytest.raises(ValueError,match='budget'):approved_budget(path,digest,'aahm18766',0.,3601)
    approval(path,account_cap_seconds=18001)
    with pytest.raises(ValueError,match='changed'):approved_budget(path,digest,'aahm18766',12000.,2720)
    with pytest.raises(ValueError,match='five-hour'):approved_budget(path,sha(path),'aahm18766',12000.,2720)


class TimingInventory:
    def __init__(self,root,wall,times):
        self.files={'remote_job_manifest.json':dict(notebook_wall_seconds=wall),
                    'human_outputs/result.json':dict(status='complete',batches=[dict(wall_seconds=t) for t in times])}
        self.root=root
        for n,value in self.files.items():
            p=self.root/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(value))
    def json(self,name):return self.files[name]
    def get(self,name):return self.root/name


def test_measured_setup_and_batch_slowdowns_cannot_be_lowered_to_pass_budget(tmp_path):
    parent=dict(kernel_slug='test/native',native_plan=dict(batches=[None]*20))
    inv=TimingInventory(tmp_path/'fast',1000.,[30.]*20)
    forecast,evidence=timing_forecast(inv,parent,48)
    assert forecast==2720 and evidence['retained_setup_seconds']==500 and evidence['forecast_batch_seconds']==40
    slow=TimingInventory(tmp_path/'slow',2500.,[60.]*20)
    forecast,evidence=timing_forecast(slow,parent,48)
    assert forecast==5056 and evidence['retained_setup_seconds']==1300 and evidence['forecast_batch_seconds']==72
    digest=approval(tmp_path/'approval.json')
    with pytest.raises(ValueError,match='budget'):approved_budget(tmp_path/'approval.json',digest,'yasharrs',0.,forecast)
    invalid=TimingInventory(tmp_path/'invalid',10.,[30.]*20)
    with pytest.raises(ValueError,match='measured'):timing_forecast(invalid,parent,48)


def test_active_unverified_sources_fail_before_any_inventory_or_preparation(tmp_path):
    from behavioral.pilot.common import write
    jobs=tmp_path/'jobs.json';state=tmp_path/'state.json';proof=tmp_path/'proof.json'
    write(jobs,dict(run_id='still-active',jobs=[]));write(state,dict(run_id='still-active',jobs={}))
    write(proof,dict(schema='case_intrinsic_controls_verified_bank_v1',status='running'))
    before={p for p in tmp_path.rglob('*')}
    with pytest.raises(ValueError,match='verified native'):verified_source(jobs,state,proof,'3class',controls=True)
    assert {p for p in tmp_path.rglob('*')}==before
    # Invalid explicit profile/part is rejected before any file or account I/O.
    with pytest.raises(ValueError,match='isolated account/profile'):
        prepare(task='3class',case='trained',account='yasharrshahir',profile='yasharrs',part='bad-part',
            control_jobs=jobs,control_state=state,control_proof=proof,parent_jobs=jobs,parent_state=state,
            parent_proof=proof,qualification_proof=proof,approval=proof,approval_sha256='unused')
