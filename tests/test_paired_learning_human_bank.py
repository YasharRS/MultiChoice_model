"""Synthetic corruption/lineage tests; no simulated or fitted human result."""
import ast,inspect
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from behavioral.pilot.common import read,write,sha
from tools import build_paired_learning_human_bank as build
from tools import paired_learning_human_bank_data as data
from tools import paired_learning_fit_budget as budget
from tools import fit_control_image_humans as parent_fit
from tools import fit_paired_learning_humans as paired_fit
from tools import review_control_image_humans as parent_review
from tools import review_paired_learning_humans as paired_review


def prefix_fixture(tmp_path):
    fields=build.FIELDS;n=3
    old={f:np.zeros((1336,n),dtype=np.int8 if f=='choice' else bool if f in ('tie','timeout') else np.float64) for f in fields}
    old['neural_latency_ms'][0,0]=np.nan
    old['confidence_rate_gap_hz'][1,2]=np.nan
    path=tmp_path/'old.npz';np.savez_compressed(path,**old)
    names=[f'old-{i}' for i in range(24)];new=[f'paired-{i}' for i in range(6)]
    physical={c:[dict(source_id='cow/1',label=0)] for c in names}
    components={c:dict(ref='old/'+c,views=1) for c in names}
    base=dict(task='3class',cohort_sha256='cohort',rows_per_model=n,models=names,
        views=[dict(id=str(i)) for i in range(1336)],components=components,physical_rows=str(tmp_path/'rows.json'),outcomes=str(path))
    write(base['physical_rows'],physical)
    added={c:{f:np.zeros((57,n),dtype=old[f].dtype) for f in fields} for c in new}
    combined=build.append_arrays(old,added,new,n)
    m=dict(base,models=names+new,new_models=new,views=base['views']+[{}]*342)
    return base,m,old,combined,physical


def test_all_historical_values_nan_bits_and_metadata_survive_append(tmp_path):
    base,m,old,combined,physical=prefix_fixture(tmp_path)
    data.check_prefix(m,base,combined,physical)
    for f in build.FIELDS:
        assert combined[f].shape==(1678,3)
        assert combined[f][:1336].tobytes()==old[f].tobytes()


@pytest.mark.parametrize('fault',['values','dtype','row-label','model-order','view-order','component'])
def test_historical_prefix_corruption_is_rejected(tmp_path,fault):
    base,m,old,combined,physical=prefix_fixture(tmp_path)
    m=deepcopy(m);physical=deepcopy(physical)
    if fault=='values':combined['choice'][2,0]=1
    elif fault=='dtype':combined['neural_latency_ms']=combined['neural_latency_ms'].astype(np.float32)
    elif fault=='row-label':physical['old-0'][0]['label']=1
    elif fault=='model-order':m['models'][0],m['models'][1]=m['models'][1],m['models'][0]
    elif fault=='view-order':m['views'][0],m['views'][1]=m['views'][1],m['views'][0]
    else:m['components']['old-0']['ref']='another-worker'
    with pytest.raises(ValueError):data.check_prefix(m,base,combined,physical)


def native_fixture(tmp_path,monkeypatch,case='sg'):
    identity=dict(learning_arm='stdp' if case=='class_stdp' else 'sg')
    origin=tmp_path/'origin.json';write(origin,dict(identity=identity))
    plan=dict(candidates=build.candidates(),sources_per_class=10,stage='robust_connector_search')
    job=dict(stage='research_paired_learning_wang',snn_case=case,required_GPU_workers=2,
        readout_kind='all_registered_thresholds',paired_learning_comparison=True,frozen_case_comparison=False,
        kernel_comparison=False,recurrent_fitting=True,varied_intrinsic_dimensions=['w_plus','inhibition_scale'],
        native_plan=plan,native_seed=1729,cohort_sha256='cohort',snn_case_identity=identity,
        evidence_origin_manifest=str(origin),evidence_origin_manifest_sha256=sha(origin),
        expected_checkpoint_sha256={'3class':'checkpoint'})
    parallel=dict(status='verified',schema='two_gpu_paired_learning_R1_v1',extra_replays_not_used_as_data=True,
        coverage=dict(canonical_trials=570,canonical_batches=36,extra_replay_paths_used_as_observations=0,
            physical_devices=['pci0','pci1']),physical_device_CPU_CUDA={'0':{},'1':{}},
        actual_input_replay={'0':{},'1':{}},measured_replay_overlap_seconds=1.)
    entry=dict(native_trials=570,verified_batches=36,parallel_native_verification=parallel,snn_case_identity=identity,
        sensory_reconstruction=dict(case=case,identity=identity,regenerated_from_verified_spike_caches=True,
            splits={'test_clean':dict(images=108),'test_noisy':dict(images=540)}))
    proof=tmp_path/'proof.json';value=dict(schema='paired_learning_SNN_wang_verified_bank_v1',status='verified',jobs=[{}],
        collector_sha256=sha(build.ROOT/'tools/collect_paired_learning_wang.py'),
        parallel_verifier_sha256=sha(build.ROOT/'tools/verify_paired_parallel_native.py'))
    write(proof,value)
    monkeypatch.setattr(build,'checked_source',lambda *args:(job,entry,None,{'ref':'actual'}))
    monkeypatch.setattr(build,'PairedLearningEvidenceCapsule',lambda *args:SimpleNamespace(manifest={'identity':identity}))
    monkeypatch.setattr(build,'reconstruct_plan',lambda *args:deepcopy(plan))
    return proof,value,job,entry


@pytest.mark.parametrize('case',['sg','class_stdp'])
def test_both_learning_arms_require_complete_two_device_real_native_scope(tmp_path,monkeypatch,case):
    proof,value,job,entry=native_fixture(tmp_path,monkeypatch,case)
    assert build.checked_new_source(proof,'3class',{'cohort_sha256':'cohort'})[0]['snn_case']==case


@pytest.mark.parametrize('fault',['schema','incomplete','collector','identity','device','gate','extra-replay',
    'coverage','overlap','sensory','cohort','plan','origin'])
def test_partial_forged_or_wrong_native_scope_cannot_enter_human_bank(tmp_path,monkeypatch,fault):
    proof,value,job,entry=native_fixture(tmp_path,monkeypatch)
    parallel=entry['parallel_native_verification']
    if fault=='schema':value['schema']='old_R10_or_single_GPU';write(proof,value)
    elif fault=='incomplete':value['status']='incomplete_or_invalid';write(proof,value)
    elif fault=='collector':value['collector_sha256']='changed';write(proof,value)
    elif fault=='identity':entry['snn_case_identity']={'learning_arm':'stdp'}
    elif fault=='device':parallel['coverage']['physical_devices']=['same','same']
    elif fault=='gate':parallel['physical_device_CPU_CUDA'].pop('1')
    elif fault=='extra-replay':parallel['coverage']['extra_replay_paths_used_as_observations']=20
    elif fault=='coverage':entry['native_trials']=550
    elif fault=='overlap':parallel['measured_replay_overlap_seconds']=0
    elif fault=='sensory':entry['sensory_reconstruction']['splits']['test_noisy']['images']=500
    elif fault=='cohort':job['cohort_sha256']='different humans'
    elif fault=='plan':monkeypatch.setattr(build,'reconstruct_plan',lambda *args:{'wrong':'input'})
    else:job['evidence_origin_manifest_sha256']='changed'
    with pytest.raises(ValueError):build.checked_new_source(proof,'3class',{'cohort_sha256':'cohort'})


def budget_fixture(tmp_path):
    banks=[];schemas=['matched_frozen_SNN_Wang_human_bank_v1','gap_integral_extended_human_bank_v1',
        'control_qualified_intrinsic_image_human_bank_v1','paired_learning_extended_human_bank_v1']
    for i,(schema,n) in enumerate(zip(schemas,[496,880,1336,1678])):
        p=tmp_path/f'bank{i}.json';value=dict(schema=schema,task='3class',views=[{}]*n)
        if banks:value.update(base_bank=str(banks[-1]),base_bank_sha256=sha(banks[-1]))
        write(p,value);banks.append(p)
    results=[];reviews=[]
    for i,cost in enumerate((400.,500.,659.5)):
        p=tmp_path/f'fit{i}.json';write(p,dict(task='3class',status='complete',wall_seconds=cost,
            binding=dict(bank=str(banks[i]),bank_sha256=sha(banks[i]))));results.append(p)
        p=tmp_path/f'review{i}.json';write(p,dict(status='verified',task='3class',
            proof=dict(fit_result_sha256=sha(results[-1]),bank_sha256=sha(banks[i]))));reviews.append(p)
    out=tmp_path/'newfit';allowance=tmp_path/'budget.json'
    budget.prepare(banks[-1],results,reviews,out,1000.,allowance)
    return banks,results,reviews,out,allowance


def test_all_three_historical_fit_costs_remain_charged(tmp_path):
    banks,_,_,out,path=budget_fixture(tmp_path)
    result=budget.checked_budget(path,'3class',banks[-1],out,1000.)
    assert result['charged_prior_seconds']==1559.5
    assert result['remaining_after_full_allowance_seconds']==140.5


def setup_failure_fixture(tmp_path):
    before=tmp_path/'prelaunch.json';write(before,{'prelaunch':'record'})
    folder=tmp_path/'failed_setup';folder.mkdir()
    error='FileNotFoundError: missing registered benchmark'
    write(folder/'progress.json',dict(status='failed_or_incomplete',error=error))
    write(folder/'controls.json',{'controls':'recorded before binding'})
    log=tmp_path/'failed.log';log.write_text('benchmark_sha256=sha(benchmark)\nFileNotFoundError: missing benchmark')
    def bound(p):return dict(path=str(p),sha256=sha(p),mtime_ns=p.stat().st_mtime_ns)
    bounds=dict(before=bound(before),after=bound(log));delta=bounds['after']['mtime_ns']-bounds['before']['mtime_ns']
    return dict(status='failed_before_optimization',output=str(folder),human_optimization_started=False,
        log=str(log),log_sha256=sha(log),progress_sha256=sha(folder/'progress.json'),controls_sha256=sha(folder/'controls.json'),
        fitter_sha256=sha(budget.ROOT/'tools/fit_paired_learning_humans.py'),error=error,interval_bounds=bounds,
        charged_seconds=(delta+999999999)//1000000000+2)


def test_preoptimization_path_failure_is_charged_without_resetting_the_cap(tmp_path):
    banks,results,reviews,out,path=budget_fixture(tmp_path);record=setup_failure_fixture(tmp_path)
    new=tmp_path/'corrected_budget.json'
    checked=budget.prepare(banks[-1],results,reviews,out,1000.,new,setup_failures=[record])
    assert checked['charged_prior_seconds']==1559.5+record['charged_seconds']
    assert checked['charged_setup_seconds']==record['charged_seconds']
    assert checked['budget_code_sha256']==sha(budget.__file__)


@pytest.mark.parametrize('fault',['amount','optimization','source','log','unbounded-end'])
def test_path_correction_cannot_hide_an_optimizer_attempt_or_its_cost(tmp_path,fault):
    record=setup_failure_fixture(tmp_path)
    if fault=='amount':record['charged_seconds']=0
    elif fault=='optimization':write(Path(record['output'])/'protocol.json',{'optimizer':'may have started'})
    elif fault=='source':record['fitter_sha256']='changed'
    elif fault=='log':record['log_sha256']='changed'
    else:record['interval_bounds']['after']=record['interval_bounds']['before']
    with pytest.raises(ValueError):budget.checked_setup_charge(record,tmp_path/'actual_new_fit')


@pytest.mark.parametrize('fault',['missing','duplicate','duration','review','bank','cap','output','schema','excess'])
def test_timestamp_or_new_family_cannot_reset_human_fit_budget(tmp_path,fault):
    banks,results,reviews,out,path=budget_fixture(tmp_path);value=read(path);seconds=1000.
    if fault=='missing':value['prior'].pop()
    elif fault=='duplicate':value['prior'][2]=value['prior'][1]
    elif fault=='duration':value['prior'][2]['wall_seconds']=1.
    elif fault=='review':value['prior'][2]['review_sha256']='unreviewed'
    elif fault=='bank':value['bank_sha256']='another-bank'
    elif fault=='cap':value['cap_seconds']=5400
    elif fault=='output':value['planned_output']=str(tmp_path/'other-timestamp')
    elif fault=='schema':value['schema']='fresh45minute-budget'
    else:seconds=1200.;value['allowance_seconds']=seconds
    write(path,value)
    with pytest.raises(ValueError):budget.checked_budget(path,'3class',banks[-1],out,seconds)


class NumericalRules(ast.NodeTransformer):
    """Only explicit provenance/label changes may differ from the parent."""
    mapping={
        'tools/fit_control_image_humans.py':'tools/fit_paired_learning_humans.py',
        'tools/control_image_human_bank_data.py':'tools/paired_learning_human_bank_data.py',
        'nested_control_qualified_intrinsic_human_fit_v1':'nested_paired_learning_human_fit_v1',
        'verified_nested_control_qualified_intrinsic_human_review_v1':'verified_nested_paired_learning_human_review_v1',
        'GAP_INTEGRAL_FIT ':'PAIRED_LEARNING_FIT ',
        'Preserved880views plus8 actual control-qualified intrinsic image settings x57 policies; fixed historical linear reference':'Preserved1336views plus SG/class-modulated-STDP x3 actual full-Wang settings x57 policies; fixed historical linear reference',
        'Five outer source folds + five outer subject folds; threefold inner selection of SNN/input/intrinsic/readout/confidence; paired R1 paths; coordinates qualified only by technical controls':'Five outer source folds + five outer subject folds; threefold inner selection of frozen SNN/input/intrinsic/readout/confidence; paired SG/class-STDP R1 paths; unchanged seven-parameter observation model',
    }
    def visit_Constant(self,node):
        if isinstance(node.value,str):
            if node.value.startswith('Conditional adaptive nestedR1 screen:'):node.value='EXPLICIT_ADAPTIVE_SCOPE'
            else:node.value=self.mapping.get(node.value,node.value)
        return node


@pytest.mark.parametrize('name',['slim','mean_scores','complexity','best_record','physical_shortlist','inner_splits','choose_inner','run'])
def test_fitter_preserves_parent_numerical_selection_calibration_and_outer_split_rules(name):
    before=NumericalRules().visit(ast.parse(inspect.getsource(getattr(parent_fit,name))))
    after=NumericalRules().visit(ast.parse(inspect.getsource(getattr(paired_fit,name))))
    assert ast.dump(before,include_attributes=False)==ast.dump(after,include_attributes=False)


@pytest.mark.parametrize('name',['same_scores','check_calibration','check_selection','source_predictions','curves','pattern_report','review'])
def test_independent_review_preserves_all_parent_score_and_no_fake_response_checks(name):
    before=NumericalRules().visit(ast.parse(inspect.getsource(getattr(parent_review,name))))
    after=NumericalRules().visit(ast.parse(inspect.getsource(getattr(paired_review,name))))
    assert ast.dump(before,include_attributes=False)==ast.dump(after,include_attributes=False)
