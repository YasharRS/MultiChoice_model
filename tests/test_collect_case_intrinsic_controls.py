"""Scope/input/source checks; synthetic fixtures are not neural validation."""
import copy,json
from types import SimpleNamespace
import numpy as np
import pytest
from behavioral.pilot.common import sha
from behavioral.research.case_intrinsic_control_grid import candidates,make_plan
from tools import collect_case_intrinsic_controls as collector


class Capsule:
    def __init__(self,k):
        self.classes=tuple(range(k));self.cases={'causal-kernel':dict(mapping_sha256='a'*64)}
    def gain_hz(self,name,multiplier):return 40.*multiplier/2
    def evidence(self,*args):raise AssertionError('Controls must never read image evidence')


def job(k=3):
    return dict(tasks=[f'{k}class'],n_choices=k,job='controls',kernel_slug='owner/controls',
        case_intrinsic_controls=True,stage='research_case_intrinsic_controls',frozen_case_comparison=False,
        kernel_comparison=False,recurrent_fitting=True,varied_intrinsic_dimensions=['w_plus','inhibition_scale'],
        varied_sensory_dimensions=[],snn_training=False,human_data_uploaded=False,human_fitting=False,
        new_unique_intrinsic_parameter_points=14,total_current_case_intrinsic_points=17,
        native_plan=make_plan(Capsule(k),f'{k}class'))


@pytest.mark.parametrize('k',[3,4])
def test_full_new_control_scope_has16points32batches640real_slots_and_no_images(k):
    value=job(k);scope=collector.controls_scope(value)
    assert scope['candidates']==16 and scope['batches']==32 and scope['native_control_paths']==640
    assert scope['image_trials']==0 and not scope['human_fitting_allowed']
    plan=value['native_plan']
    assert len({c['circuit']['w_plus'] for c in plan['candidates']})==4
    assert len({c['circuit']['inhibition_scale'] for c in plan['candidates']})==4
    assert all(len(batch['items'])==20 and all(item['label']==-1 for item in batch['items']) for batch in plan['batches'])


@pytest.mark.parametrize('corruption',['legacy480','legacy12','image','human','dimension','pointcount'])
def test_legacy_or_mixed_image_human_scopes_cannot_become_valid_controls(corruption):
    value=job()
    if corruption=='legacy480':value['native_plan']['coverage']['native_control_paths']=480
    elif corruption=='legacy12':value['native_plan']['candidates']=value['native_plan']['candidates'][:12]
    elif corruption=='image':value['native_plan']['batches'][0]['items'][0].update(label=0,noise_level=.68,index=0,split='test_noisy')
    elif corruption=='human':value['human_fitting']=True
    elif corruption=='dimension':value['varied_sensory_dimensions']=['gain']
    else:value['new_unique_intrinsic_parameter_points']=16
    with pytest.raises(ValueError):collector.controls_scope(value)


@pytest.mark.parametrize('k',[3,4])
def test_known_hz_control_inputs_are_independent_of_gain_and_preserve_zero(k):
    plan=make_plan(Capsule(k),f'{k}class');blank=plan['batches'][0]['items'];rotating=plan['batches'][1]['items']
    assert np.array_equal(collector.control_evidence(blank,k,3.),np.zeros((20,30,k)))
    left=collector.control_evidence(rotating,k,3.)*3.;right=collector.control_evidence(rotating,k,800.)*800.
    np.testing.assert_allclose(left,right,rtol=1e-14,atol=1e-14)
    np.testing.assert_allclose(left.mean(2),40.,rtol=1e-14,atol=1e-14)
    for slot,item in enumerate(rotating):
        np.testing.assert_array_equal(left[slot],np.broadcast_to(left[slot,0],(30,k)))
        if item['control']=='preferred':assert left[slot,0,item['preferred']]==pytest.approx(40*1.256)


def test_control_input_rejects_real_image_rows_missing_slots_and_invalid_gain():
    rows=make_plan(Capsule(3),'3class')['batches'][1]['items']
    bad=copy.deepcopy(rows);bad[0].update(label=0,noise_level=.68,split='test_noisy',index=0)
    for items,gain in [(bad,3.),(rows[:19],3.),(rows,0.),(rows,float('nan'))]:
        with pytest.raises(ValueError):collector.control_evidence(items,3,gain)


def test_all_parent_bytes_are_retained_and_only_new_plan_module_is_added():
    parent={'decision/model.py':'a'*64,'validation_evidence/tunable/report.json':'b'*64,'bridge/evidence_capsule.py':'c'*64}
    new=dict(parent,**{collector.PLAN_MODULE:'d'*64})
    collector.retained_source_check(parent,new,parent)
    changed=dict(new);changed['decision/model.py']='e'*64
    with pytest.raises(ValueError,match='parent neuronal'):collector.retained_source_check(parent,changed,parent)
    changed=dict(new,**{'decision/light_model.py':'e'*64})
    with pytest.raises(ValueError,match='Only the new'):collector.retained_source_check(parent,changed,parent)
    with pytest.raises(ValueError,match='complete parent'):collector.retained_source_check(parent,new,{})


def budget(tmp_path):
    record=dict(user_approved=True,phase='retained',related_budget_rounds=['previous','retained'],account_cap_seconds=18000,
                accounts=['owner'],per_notebook_cap_seconds=3600,reserved_save_seconds=300)
    path=tmp_path/'approval.json';path.write_text(json.dumps(record))
    return dict(phase_budget_authorization=dict(path=str(path),sha256=sha(path),record=record),round_id='retained',
                budget_related_rounds=['previous','retained'],round_account_budget_seconds=18000,account='owner',
                wall_seconds=3600,prior_gpu_wall_seconds=14000,reserved_save_seconds=300)


def test_explicit5hour_approval_retains_prior_costs_and_notebook_save_limits(tmp_path):
    value=budget(tmp_path);collector.budget_scope(value)
    for field,invalid in [('prior_gpu_wall_seconds',14500),('wall_seconds',3601),('reserved_save_seconds',0),('round_id','new-phase')]:
        changed=copy.deepcopy(value);changed[field]=invalid
        with pytest.raises(ValueError):collector.budget_scope(changed)
    value['phase_budget_authorization']['record']['user_approved']=False
    with pytest.raises(ValueError,match='authorization'):collector.budget_scope(value)


@pytest.mark.parametrize('saved',[{'status':'RUNNING','version_number':1},{'status':'COMPLETE','version_number':2}])
def test_nonterminal_or_wrong_version_outputs_are_not_scientifically_valid(tmp_path,monkeypatch,saved):
    monkeypatch.setattr(collector,'budget_scope',lambda value:None)
    monkeypatch.setattr(collector,'Inventory',lambda *a:pytest.fail('Artifact access must follow exact-v1 completion'))
    result=collector.verify(job(),saved,tmp_path,tmp_path)
    assert result['status']=='invalid' and result['verified_batches']==0 and result['native_trials']==0
    assert not result['human_fitting_allowed'] and not result['full_human_fit_acceptance_met']
    assert 'exact version1' in result['errors'][0]


def test_partial_backup_cannot_create_valid_control_endpoints(tmp_path,monkeypatch):
    monkeypatch.setattr(collector,'budget_scope',lambda value:None)
    monkeypatch.setattr(collector,'Inventory',lambda *a:SimpleNamespace(value={'backup_complete':False}))
    result=collector.verify(job(),dict(status='COMPLETE',version_number=1),tmp_path,tmp_path)
    assert result['status']=='invalid' and 'backed up' in result['errors'][0]
    assert 'endpoint_path' not in result and not list(tmp_path.glob('*endpoints*'))
