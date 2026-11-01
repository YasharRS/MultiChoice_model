"""Preserve historical data and causal decisions when adding real circuits."""
import ast
import json
from copy import deepcopy
from pathlib import Path
import numpy as np
import pytest
from behavioral.pilot.common import sha
from tools import build_control_image_human_bank as build
from tools.control_image_human_bank_data import check_prefix
from tools.control_image_fit_budget import checked_budget


def arrays(n,rows=2):
    return dict(choice=np.full((n,rows),-1,np.int16),tie=np.zeros((n,rows),bool),
        timeout=np.ones((n,rows),bool),neural_latency_ms=np.full((n,rows),np.nan),
        confidence_rate_gap_hz=np.full((n,rows),np.nan))


def test_extension_preserves_exact_prefix_including_nan_payload():
    old=arrays(880);old['neural_latency_ms'].view(np.uint64)[0,0]=0x7ff8000000000007
    names=[f'm{i}' for i in range(8)];new={n:arrays(57) for n in names}
    result=build.append_arrays(old,new,names,2)
    for f in build.FIELDS:
        assert result[f].shape==(1336,2)
        assert result[f][:880].tobytes()==old[f].tobytes()
    assert result['neural_latency_ms'].view(np.uint64)[0,0]==0x7ff8000000000007


@pytest.mark.parametrize('fault',['missing_model','wrong_rows','wrong_policy_count','unsafe_choice_cast'])
def test_extension_rejects_incomplete_or_lossy_paths(fault):
    names=[f'm{i}' for i in range(8)];old=arrays(880);new={n:arrays(57) for n in names}
    if fault=='missing_model':names=names[:-1]
    elif fault=='wrong_rows':new['m0']=arrays(57,3)
    elif fault=='wrong_policy_count':new['m0']=arrays(56)
    else:new['m0']['choice']=np.full((57,2),40000,np.int64)
    with pytest.raises((ValueError,KeyError)):build.append_arrays(old,new,names,2)


@pytest.mark.parametrize('task',['3class','4class'])
def test_policies_keep_all_three_registered_families(task):
    policies=build.policy_specs(task,'c','original',{'window_ms':1000})
    assert len(policies)==len({p['id'] for p in policies})==57
    assert policies[0]['rule']=='legacy_threshold_gate'
    assert len([p for p in policies if p['rule']=='gated_sustained_same_winner'])==32
    assert len([p for p in policies if p['rule']=='gap_integral_same_winner'])==24
    assert all(p['physical_candidate']=='c' and p['snn_case']=='original' for p in policies)


def setting_job(tmp_path):
    path=tmp_path/'capsule.json';path.write_text(json.dumps({'cases':{'causal-kernel':{'mapping_sha256':'mapping'}}}))
    candidate=dict(id='joint',evidence_case='causal-kernel',gain=8.,contrast=1.,window_ms=1000.,circuit={'w_plus':1.8},
        proposal='technical-control geometry, not an executed model parameter',control_coordinate_id='coord')
    setting={k:candidate[k] for k in ('id','evidence_case','gain','contrast','window_ms','circuit')};setting['mapping_sha256']='mapping'
    job=dict(native_plan=dict(batches=[{'setting':deepcopy(setting)} for _ in range(12)]),
        evidence_origin_manifest=str(path),evidence_origin_manifest_sha256=sha(path))
    return candidate,setting,job


def test_annotations_and_runtime_mapping_do_not_hide_all_physical_batches(tmp_path):
    candidate,setting,job=setting_job(tmp_path)
    assert candidate!=setting and build.runtime_setting(job,candidate)==setting


@pytest.mark.parametrize('fault',['gain','circuit','mapping','mixed','missing','extra'])
def test_runtime_physics_and_connector_must_match_the_registered_proposal(tmp_path,fault):
    candidate,setting,job=setting_job(tmp_path)
    if fault=='gain':candidate['gain']=16.
    elif fault=='circuit':candidate['circuit']={'w_plus':1.5}
    elif fault=='mapping':
        for b in job['native_plan']['batches']:b['setting']['mapping_sha256']='another'
    elif fault=='mixed':job['native_plan']['batches'][0]['setting']['gain']=16.
    elif fault=='missing':job['native_plan']['batches'].pop()
    else:
        for b in job['native_plan']['batches']:b['setting']['unknown_dynamic']=1
    with pytest.raises(ValueError):build.runtime_setting(job,candidate)


def test_zero_native_counts_never_create_decisions_or_report_times():
    clock=np.arange(30000)*.1;counts=np.zeros((20,3,30000),np.uint8)
    _,values,canonical=build.batch_values(counts,clock,'3class','c','original',{'window_ms':1000})
    assert values['choice'].shape==(57,20)
    assert np.all(values['choice']==-1) and values['timeout'].all() and not values['tie'].any()
    assert np.isnan(values['neural_latency_ms']).all()
    assert np.isnan(values['confidence_rate_gap_hz']).all()
    assert canonical['timeout'].all()


@pytest.mark.parametrize('fault',['shape','dtype','count','clock'])
def test_native_geometry_and_time_units_are_checked(fault):
    clock=np.arange(30000)*.1;counts=np.zeros((20,3,30000),np.uint8)
    if fault=='shape':counts=counts[:19]
    elif fault=='dtype':counts=counts.astype(float)
    elif fault=='count':counts[0,0,0]=241
    else:clock=clock/1000
    with pytest.raises(ValueError):build.batch_values(counts,clock,'3class','c','original',{'window_ms':1000})


def canonical():
    item=dict(source_id='cow/x',label=0,noise_level=.8,repeat=0,control=None)
    batch=dict(index=4,phase='intrinsic_search',setting={'id':'physical'},items=[item])
    row=dict(item,task='3class',setting=batch['setting'],phase=batch['phase'],batch=4,slot=0,
             choice=0,tie=False,timeout=False,L_s=.2,gap_hz=8.)
    stored=dict(choice=np.array([0]),tie=np.array([False]),timeout=np.array([False]),
                neural_latency_ms=np.array([200.]),confidence_rate_gap_hz=np.array([8.]))
    return row,item,batch,stored


@pytest.mark.parametrize('field',['label','source_id','noise_level','slot','phase','setting','choice','L_s','gap_hz'])
def test_no_image_label_slot_or_neural_outcome_substitution(field):
    row,item,batch,stored=canonical();row[field]={'label':1,'source_id':'dog/x','noise_level':.92,'slot':1,
        'phase':'background_control','setting':{'id':'other'},'choice':1,'L_s':.201,'gap_hz':9}[field]
    with pytest.raises(ValueError):build.check_canonical(row,item,batch,stored,0,'a/job','3class')


def test_native_path_uses_actual_ref_version_batch_slot_and_seed():
    row,item,batch,stored=canonical()
    value=build.check_canonical(row,item,batch,stored,0,'a/job','3class')
    assert value['physical_native_path']==dict(ref='a/job',version=1,batch=4,slot=0,seed=1729)
    assert 'physical_native_path' not in row


def test_prefix_loader_rejects_changed_label_and_changed_old_outcome(tmp_path):
    old=arrays(880);np.savez(tmp_path/'old.npz',**old)
    old_rows={'reference':[{'source_id':'cow/a','label':0}]};(tmp_path/'rows.json').write_text(json.dumps(old_rows))
    base=dict(task='3class',cohort_sha256='cohort',rows_per_model=2,models=['reference'],
        views=[{'id':str(i)} for i in range(880)],components={'reference':{'ref':'a/old'}},
        physical_rows=str(tmp_path/'rows.json'),outcomes=str(tmp_path/'old.npz'))
    current=dict(base,models=['reference'],new_models=[]);combined=arrays(1336)
    check_prefix(current,base,combined,old_rows)
    bad=deepcopy(old_rows);bad['reference'][0]['label']=1
    with pytest.raises(ValueError):check_prefix(current,base,combined,bad)
    combined['timeout'][0,0]=False
    with pytest.raises(ValueError):check_prefix(current,base,combined,old_rows)


def budget_files(tmp_path):
    def save(name,value):
        p=tmp_path/name;p.write_text(json.dumps(value));return p
    matched=save('matched_bank.json',{'id':'matched'})
    gap=save('gap_bank.json',{'base_bank_sha256':sha(matched)})
    bank=save('new_bank.json',{'base_bank':str(gap),'base_bank_sha256':sha(gap)})
    prior=[]
    for i,(bp,wall) in enumerate([(matched,806.),(gap,657.)]):
        result=save(f'fit{i}.json',dict(task='4class',status='complete',wall_seconds=wall,
            binding=dict(bank=str(bp),bank_sha256=sha(bp))))
        review=save(f'review{i}.json',dict(task='4class',status='verified',
            proof=dict(fit_result_sha256=sha(result),bank_sha256=sha(bp))))
        prior.append(dict(result=str(result),result_sha256=sha(result),review=str(review),review_sha256=sha(review),wall_seconds=wall))
    output=tmp_path/'fit_new';value=dict(schema='retained_control_image_fit_budget_v1',task='4class',cap_seconds=2700,
        planned_output=str(output.resolve()),allowance_seconds=1200.,prior=prior,charged_prior_seconds=1463.,automatic_retry=False)
    path=save('budget.json',value);return path,bank,output,value


def test_previous_fitting_costs_remain_charged(tmp_path):
    p,b,out,value=budget_files(tmp_path);checked=checked_budget(p,'4class',b,out,1200.)
    assert checked['charged_prior_seconds']==1463 and checked['remaining_after_full_allowance_seconds']==37


@pytest.mark.parametrize('fault',['reset','duplicate','changed_result','different_output','over_budget','missing_budget'])
def test_no_budget_reset_or_unreviewed_fit_reuse(tmp_path,fault):
    p,b,out,value=budget_files(tmp_path);seconds=1200.
    if fault=='reset':value['charged_prior_seconds']=0
    elif fault=='duplicate':value['prior'][1]=value['prior'][0]
    elif fault=='changed_result':Path(value['prior'][0]['result']).write_text('{}')
    elif fault=='different_output':out=tmp_path/'other'
    elif fault=='over_budget':seconds=1300.;value['allowance_seconds']=seconds
    else:p=None
    if p:p.write_text(json.dumps(value))
    with pytest.raises(ValueError):checked_budget(p,'4class',b,out,seconds)


def test_all_shared_nested_fitting_and_review_helpers_remain_identical():
    root=Path(__file__).resolve().parents[1]/'tools'
    def functions(path):return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef)}
    parent=functions(root/'fit_gap_integral_humans.py');new=functions(root/'fit_control_image_humans.py')
    for name in ('slim','mean_scores','complexity','best_record','physical_shortlist','inner_splits','choose_inner'):
        assert parent[name]==new[name]
    parent=functions(root/'review_gap_integral_humans.py');new=functions(root/'review_control_image_humans.py')
    for name in ('check_calibration','check_selection','source_predictions','pattern_report','curves','figures'):
        assert parent[name]==new[name]
