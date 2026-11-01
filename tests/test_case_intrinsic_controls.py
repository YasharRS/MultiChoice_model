from copy import deepcopy
import hashlib,io,json,zipfile
import numpy as np
import pytest
from behavioral.pilot.gpu import validate_plan
from behavioral.pilot.common import sha
from behavioral.research.case_intrinsic_control_grid import STAGE,candidates,make_plan,point_accounting
from behavioral.research.connector_gpu import batch_input
from decision.config import WangConfig
from decision.extended import ExtendedCircuit
from tools.prepare_case_intrinsic_controls import approved_budget,source_bundle,PLAN_MODULE,PHASE,ACCOUNTS,BUDGET_ROUNDS


class Capsule:
    def __init__(self,k):self.classes=tuple(range(k));self.cases={'causal-kernel':dict(mapping_sha256='unchanged-mapping')}
    def gain_hz(self,name,value):return 40.*value
    def evidence(self,*args):raise AssertionError('Technical controls may not read image features')


@pytest.mark.parametrize('k',[3,4])
def test_full_control_plan_is_paired_complete_and_contains_no_image_trials(k):
    cap=Capsule(k);plan=make_plan(cap,f'{k}class');validate_plan(plan)
    assert plan['stage']==STAGE and len(plan['candidates'])==16 and len(plan['batches'])==32
    assert plan['coverage']['native_control_paths']==640 and plan['coverage']['image_trials']==0
    assert not plan['human_fitting_allowed'] and not plan['full_human_fit_acceptance_met']
    assert len({tuple(c['circuit'][p] for p in ('w_plus','inhibition_scale')) for c in plan['candidates']})==16
    cfg=WangConfig(k,batch_size=20,stim_on_ms=50,stim_off_ms=1050)
    assert cfg.n_e==1600 and cfg.n_i==400 and cfg.pool_size==240
    for phase in (0,1):
        expected=plan['batches'][phase]['items']
        assert all(b['items']==expected for b in plan['batches'][phase::2])
        assert all('control' in r and 'split' not in r for r in expected)
        e,gain,slots,params,schedule=batch_input(cap,plan['batches'][phase],cfg)
        assert slots==list(range(20)) and schedule.shape==(30000,20,k)
        assert not schedule[:500].any() and not schedule[10500:].any()
        if phase==0:assert not schedule.any()
        else:
            for slot,item in enumerate(expected):
                hz=np.full(k,40.)
                if item['control']=='preferred':hz[:]=40*(1-.256/(k-1));hz[item['preferred']]=40*1.256
                np.testing.assert_allclose(schedule[500:10500,slot],np.broadcast_to(hz,(10000,k)),rtol=1e-12)
    bad=deepcopy(candidates());bad[0]['circuit']['background_scale']=1.1
    with pytest.raises(ValueError,match='prespecified'):make_plan(cap,f'{k}class',bad)


def test_only_two_intrinsic_parameters_vary_and_new_points_are_not_double_counted():
    rows=candidates();a=point_accounting()
    assert (a['previous_distinct'],a['registered_grid_points'],a['rechecked_points'],a['new_unique_intrinsic_parameter_points'],a['total_current_case_intrinsic_points'])==(3,16,2,14,17)
    for row in rows:
        p=ExtendedCircuit.from_dict(row['circuit'])
        assert p.tau_nmda_ms==100 and p.background_scale==1 and p.selective_recurrence_scale==1 and p.excitatory_tau_ms==20
        assert row['window_ms']==1000 and row['gain']==8 and row['contrast']==1


def archive(files):
    stream=io.BytesIO()
    with zipfile.ZipFile(stream,'w') as z:
        for name,value in files.items():z.writestr(name,value)
        z.writestr('source_manifest.json',json.dumps(dict(files={n:hashlib.sha256(v).hexdigest() for n,v in files.items()})))
    return stream.getvalue()


def test_every_existing_native_and_capsule_byte_is_preserved():
    files={'decision/model.py':b'full2000neuron solver','validation_evidence/tunable/a.npz':b'CPU fixture',
           'behavioral/research/connector_gpu.py':b'native driver','bridge/evidence_capsule.py':b'frozen reader',
           'evidence_inputs/manifest.json':b'exact input identity','wheelhouse/pinned.whl':b'pinned wheel'}
    base=archive(files);digest=hashlib.sha256(base).hexdigest();raw,source=source_bundle(base,digest,b'new16pointplan')
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        assert set(z.namelist())==set(files)|{PLAN_MODULE,'source_manifest.json'}
        assert all(z.read(n)==v for n,v in files.items()) and z.read(PLAN_MODULE)==b'new16pointplan'
        assert source['control_retained_files_sha256']=={n:hashlib.sha256(v).hexdigest() for n,v in files.items()}
        assert z.testzip() is None and not source['control_neuronal_runtime_changed']
    assert source_bundle(base,digest,b'new16pointplan')[0]==raw
    with pytest.raises(ValueError,match='bundle'):source_bundle(base,'wrong',b'plan')
    with pytest.raises(ValueError,match='overwrite'):source_bundle(archive({**files,PLAN_MODULE:b'existing'}),hashlib.sha256(archive({**files,PLAN_MODULE:b'existing'})).hexdigest(),b'plan')


def approval(path,**changed):
    value=dict(schema='research_phase_budget_authorization_v1',phase=PHASE,user_approved=True,accounts=list(ACCOUNTS),
        account_cap_seconds=18000,per_notebook_cap_seconds=3600,reserved_save_seconds=300,related_budget_rounds=list(BUDGET_ROUNDS),
        earlier_attempts_remain_charged=True,existing_submitted_jobs_unchanged=True,approval_source='Explicit user response: بله، سقف ۵ ساعت برای هر حساب')
    value.update(changed);path.write_text(json.dumps(value,ensure_ascii=False),encoding='utf-8');return value


def test_real_authorization_hash_and_all_prior_costs_bound_the_budget(tmp_path):
    path=tmp_path/'approval.json';approval(path);digest=sha(path)
    budget,forecast,record=approved_budget(path,digest,'yasharrs',10000.)
    assert budget==3600 and forecast==2030 and record['sha256']==digest and record['record']['account_cap_seconds']==18000
    with pytest.raises(ValueError,match='budget'):approved_budget(path,digest,'yasharrs',17000.)
    approval(path,earlier_attempts_remain_charged=False)
    with pytest.raises(ValueError,match='changed'):approved_budget(path,digest,'yasharrs',10000.)
    with pytest.raises(ValueError,match='approval'):approved_budget(path,sha(path),'yasharrs',10000.)
