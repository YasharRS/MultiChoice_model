"""Preregister the unchanged full raw/scalar checks for the Cow/Dog probe."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json

B = Path(r'C:\Users\YRS\Documents\ChatGPT\Multi alternative decision making project')
R = Path(r'C:\Users\YRS\Documents\ChatGPT\Multi Alternative Decision-Making\Multichoice_goal38_restart')
O = B/'output/filtered_wang_fit_20261118_01'
I = B/'output/filtered_wang_fit_20261118_01_independent'
Q = Path(__file__).resolve().parent


def pin(path):
    path=Path(path).resolve();data=path.read_bytes()
    return dict(path=str(path),sha256=hashlib.sha256(data).hexdigest(),bytes=len(data))


def save(path,value):
    with Path(path).open('x',encoding='utf8',newline='\n') as stream:
        json.dump(value,stream,indent=2);stream.write('\n')


def main():
    old=I/'review_actual_K3_gain24_R1_01.py'
    assert pin(old)['sha256']=='f46d83458376b93221aa0bc37e26616593d42143316ee29b6679efbe1974d23e'
    source=old.read_text(encoding='utf8')
    def replace(before,after,count=1):
        nonlocal source
        assert source.count(before)==count,(before,source.count(before))
        source=source.replace(before,after)
    replace("FINAL=O/'K3_gain24_collector_recovery_01'","FINAL=O/'K3_cowdog24p_finalizer_01'")
    replace("runtime=read(Path(str(FINAL)+'_operational_01')/'runtime.json')","runtime=read(FINAL/'runtime.json')")
    replace("runtime['status']=='readonly_diagnostic_complete'","runtime['status']=='native_R1_bank_verified_pending_independent_review'")
    replace("reg['collector_recovery']","reg['collector']")
    replace("completion=read(FINAL/'report.json');bank=checked(completion['verified_bank'])","completion=read(FINAL/'completion_record.json');bank=checked(completion['native_bank'])")
    replace("completion_record=pin(FINAL/'report.json')","completion_record=pin(FINAL/'completion_record.json')")
    replace("verified_bank=completion['verified_bank']","verified_bank=completion['native_bank']")
    replace("dc53e3b5b4b2cee7e1b4e56b3a8dbfa9d16723e9b0a0b8edf86d8b9b5bbad964","acb53e766ccc909bcce8306940b83afda61ecc137180f97aac79fda5579a3447")
    replace("yasharkhiabanian/t11-gain24-7f6d2b8da15b","yasharkhiabanian/t11-cowdog24p-7186ccf48ed9")
    source=source.replace('gain24','cowdog24p')
    replace("assert sealed['request']['class_gain_spec_by_role']==class_gain_specs()",
        "assert sealed['request']['class_gain_spec_by_role']==class_gain_specs()\n"
        "            registry=checked(reg['registered_gain_registry'])\n"
        "            assert sealed['request']['registered_gain_registry_sha256']==reg['registered_gain_registry']['sha256']\n"
        "            assert sealed['request']['class_gain_spec_by_role']['candidate']['coordinates']==[-.01,.06]\n"
        "            assert sealed['request']['class_gain_spec_by_role']['candidate']['multipliers'][2]==sealed['request']['class_gain_spec_by_role']['reference']['multipliers'][2]\n"
        "            assert registry==json.loads(Path(reg['registered_gain_registry']['path']).read_bytes())")
    replace("both_dual_reference_R1_point_screens_passed=dual,",
        "all_registered_reference_R1_point_screens_passed=dual,reference_comparisons_required=['paired_working_reference','archived_original_neutral_R0','same_half_tau20_R0'],")
    new=I/'review_actual_K3_cowdog24p_R1_01.py'
    with new.open('x',encoding='utf8',newline='\n') as stream:stream.write(source)
    tests=(I/'test_review_actual_K3_half_tau24_R1_02.py').read_text(encoding='utf8')
    tests=tests.replace('review_actual_K3_half_tau24_R1_02.py','review_actual_K3_cowdog24p_R1_01.py').replace('tau24_review_under_test','cowdog24p_review_under_test')
    with (I/'test_review_actual_K3_cowdog24p_R1_01.py').open('x',encoding='utf8',newline='\n') as stream:stream.write(tests)
    finalplan=json.loads((O/'K3_cowdog24p_finalization_plan_01.json').read_bytes())
    prior=json.loads((B/'work/K3_gain24_native_preparation_01/independent_review_registration_01.json').read_bytes())
    reg={k:prior[k] for k in ['launcher','lifecycle','scalar_helper','half_support','approved_repo','coordination_root','numerical_python','local_readonly_diagnostic_only','no_new_parameter_or_mapping_selection','worker_acquires_numerical_slot','maximum_global_single_thread_workers','threads_per_worker','worker_watchdog_seconds','accepted']}
    reg.update(schema='K3_cowdog24p_prospective_independent_native_R1_review_v1',registered_at=datetime.now(timezone.utc).isoformat(),
        source=pin(new),collector=pin(R/'tools/collect_shared_half_cowdog24p.py'),
        registered_gain_registry=pin(Q/'registered_cowdog24_gains.json'),
        output=str(O/'K3_cowdog24p_independent_review_01'),
        original_finalization_plan=pin(O/'K3_cowdog24p_finalization_plan_01.json'),
        reused_independent_reviewer_source=pin(old),required_reference_comparisons=3,
        registry_equality_is_additional_not_weakened_raw_array_guard=True)
    pins=finalplan['bindings']+[reg[k] for k in ['collector','registered_gain_registry','scalar_helper','half_support','reused_independent_reviewer_source','original_finalization_plan']]
    reg['pins']=list({p['path']:p for p in pins}.values())
    save(Q/'prospective_independent_review_plan_01.json',reg)
    print(json.dumps(dict(status='prospective_full_review_prepared_no_execution',source=pin(new),plan=pin(Q/'prospective_independent_review_plan_01.json'))))


if __name__=='__main__':main()
