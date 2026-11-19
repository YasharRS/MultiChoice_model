"""Preregister an unchanged full raw/scalar audit for the one global-gain point."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

B=Path(r'C:\Users\YRS\Documents\ChatGPT\Multi alternative decision making project')
R=Path(r'C:\Users\YRS\Documents\ChatGPT\Multi Alternative Decision-Making\Multichoice_goal38_restart')
O=B/'output/filtered_wang_fit_20261118_01'
I=B/'output/filtered_wang_fit_20261118_01_independent'
P=Path(__file__).resolve().parent
Q=B/'work/K3_CowDog24_probe_preparation_01'


def pin(p):
    p=Path(p).resolve();raw=p.read_bytes()
    return dict(path=str(p),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))


def read(p):return json.loads(Path(p).read_bytes())


def put(p,value):
    with Path(p).open('x',encoding='utf8',newline='\n') as stream:
        json.dump(value,stream,indent=2);stream.write('\n')
    return pin(p)


def put_source(p,source):
    compile(source,str(p),'exec')
    with p.open('x',encoding='utf8',newline='\n') as stream:stream.write(source)
    return pin(p)


def rename(source):
    return source.replace('K3_cowdog24p','K3_global_gain').replace('cowdog24p','globalgain')


def main():
    d=Path(read(P/'preparation_receipt_01.json')['result']['deployment']['path'])
    s=(I/'review_actual_K3_cowdog24p_R1_02.py').read_text(encoding='utf8')
    s=s.replace('yasharkhiabanian/t11-cowdog24p-7186ccf48ed9',read(d)['job']['kernel_slug'])
    s=s.replace('acb53e766ccc909bcce8306940b83afda61ecc137180f97aac79fda5579a3447',pin(d)['sha256'])
    s=rename(s)
    s=s.replace("['candidate']['coordinates']==[-.01,.06]","['candidate']['coordinates']==[0.,.05]")
    s=s.replace("registry['fixed_specs'][2]==sealed['request']['class_gain_spec_by_role']['candidate']",
        "registry['fixed_specs'][1]==sealed['request']['class_gain_spec_by_role']['candidate']")
    marker="            assert params['reference']==params['candidate']"
    assert s.count(marker)==1
    s=s.replace(marker,marker+"\n            assert sealed['request']['global_sensory_gain_by_role']=={'reference':1.,'candidate':.5}")
    marker="                assert records[role]['intrinsic_parameters']==params[role] and records[role]['repeat_ids']==[0]"
    assert s.count(marker)==1
    s=s.replace(marker,marker+"\n                assert records[role]['global_sensory_gain']==sealed['request']['global_sensory_gain_by_role'][role]")
    s=s.replace('physical_parameters_by_role=params,class_gain_specs_by_role=',
        "physical_parameters_by_role=params,global_sensory_gains_by_role=sealed['request']['global_sensory_gain_by_role'],class_gain_specs_by_role=")
    source=put_source(I/'review_actual_K3_global_gain_R1_01.py',s)
    oldplan=read(Q/'prospective_independent_review_plan_02.json')
    paths=[d,d.with_name('local_preparation.json'),d.with_name('official_start_attestation.json'),
        P/'study_registration_01.json',P/'source_preparation_01.json',O/'K3_global_gain_expected_request_01.json',
        O/'K3_global_gain_finalization_plan_01.json',O/'K3_global_gain_packet_review_01/report.json',
        O/'native_parameter_gate_review_03/report.json',R/'research/K3_GLOBAL_SENSORY_GAIN_PROPOSAL_20261119.json',
        O/'prepared.json',O/'K3_half_tau24_independent_review_02/report.json',
        Path(oldplan['registered_gain_registry']['path']),Path(oldplan['half_support']['path'])]
    paths+=sorted((R/'tools').glob('*shared_half_globalgain*.py'))
    plan={k:oldplan[k] for k in ('launcher','lifecycle','scalar_helper','half_support','approved_repo',
        'coordination_root','numerical_python','local_readonly_diagnostic_only','no_new_parameter_or_mapping_selection',
        'worker_acquires_numerical_slot','maximum_global_single_thread_workers','threads_per_worker','worker_watchdog_seconds')}
    plan.update(schema='K3_globalgain_prospective_independent_native_R1_review_v1',registered_at=datetime.now(timezone.utc).isoformat(),
        source=source,collector=pin(R/'tools/collect_shared_half_globalgain.py'),
        registered_gain_registry=oldplan['registered_gain_registry'],output=str(O/'K3_global_gain_independent_review_01'),
        original_finalization_plan=pin(O/'K3_global_gain_finalization_plan_01.json'),
        required_reference_comparisons=3,global_gain_is_separately_decoded_not_part_of_relative_class_spec=True,
        pins=[pin(x) for x in paths],accepted=False)
    planpin=put(P/'prospective_independent_review_plan_01.json',plan)
    s=(Q/'freeze_terminal_cowdog24p_review_01.py').read_text(encoding='utf8')
    s=s.replace('yasharkhiabanian/t11-cowdog24p-7186ccf48ed9',read(d)['job']['kernel_slug'])
    s=rename(s).replace('prospective_independent_review_plan_02.json','prospective_independent_review_plan_01.json')
    registrar=put_source(P/'freeze_terminal_globalgain_review_01.py',s)
    s=rename((Q/'finish_independent_actual_cowdog24p_review_01.py').read_text(encoding='utf8'))
    controller=put_source(P/'finish_independent_actual_globalgain_review_01.py',s)
    reg=dict(schema='one_K3_globalgain_terminal_independent_review_controller_v1',registered_at=datetime.now(timezone.utc).isoformat(),
        controller=controller,registrar=registrar,prospective_review_plan=planpin,
        output=str(O/'K3_global_gain_independent_controller_01'),
        original_finalizer_runtime=str(O/'K3_global_gain_finalizer_01/runtime.json'),
        terminal_review_registration=str(P/'terminal_independent_review_registration_01.json'),
        operational_wait_watchdog_seconds=43200,submissions_allowed=0,accepted=False)
    regpin=put(P/'independent_review_controller_registration_01.json',reg)
    test=(I/'test_review_actual_K3_cowdog24p_R1_02.py').read_text(encoding='utf8')
    test=test.replace('review_actual_K3_cowdog24p_R1_02.py','review_actual_K3_global_gain_R1_01.py')
    testpin=put_source(P/'test_independent_result_review_01.py',test)
    print(json.dumps(dict(plan=planpin,controller_registration=regpin,tests=testpin)))


if __name__=='__main__':main()
