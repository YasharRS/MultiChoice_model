"""Capture an exact expected/actual bootstrap diff; never pass the collector gate."""
import difflib,hashlib,inspect,json,sys
from pathlib import Path
R=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
A=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_approved_c119e37')
B=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
P=Path(__file__).resolve().parent
sys.path.insert(0,str(R))
from tools import collect_shared_half_gain24 as collector
from tools.monitor_intrinsic_filtered_wang import numerical_slot
from tools.kaggle_parallel_vision import state_lock
D=B/'work/K3_gain24_R1_01/yasharkhiabanian/t11-gain24-7f6d2b8da15b/deployment.json'
class Captured(Exception):pass
with numerical_slot(state_lock,R.parent/'work/native_intrinsic_observer_coordination'):
    half=collector.support(B/'output/filtered_wang_fit_20261118_01_independent/half_rank_one_preparation_01/half_rank_one_support_01.py')
    ns,sources,_,_=collector.collector(half)
    (P/'failed_bootstrap_verifier_source_01.py').write_text(sources['verify_bootstrap'],encoding='utf8')
    def capture(deploy,sealed,uploaded,inputs):
        # Use the exact same generated verifier until its final comparison;
        # save its operands and stop, rather than allowing collection.
        src=sources['verify_bootstrap']
        old='    require(len(cells)==1 and "".join(cells[0])==expected and package==sealed["package_sha256"],\n            "Notebook bootstrap changed outside the approved complete overlay")'
        assert src.count(old)==1
        replacement='    return package,expected,cells\n'
        scope=dict(ns);exec(compile(src.replace(old,replacement),__file__+':capture_operands','exec'),scope)
        package,expected,cells=scope['verify_bootstrap'](deploy,sealed,uploaded,inputs)
        actual=''.join(cells[0]);assert len(cells)==1
        (P/'bootstrap_expected_01.txt').write_text(expected,encoding='utf8',newline='\n')
        (P/'bootstrap_actual_01.txt').write_text(actual,encoding='utf8',newline='\n')
        diff=''.join(difflib.unified_diff(expected.splitlines(True),actual.splitlines(True),fromfile='expected',tofile='submitted'))
        (P/'bootstrap_diff_01.txt').write_text(diff,encoding='utf8',newline='\n')
        summary=dict(schema='K3_gain24_bootstrap_operands_diagnostic_v1',actual_bytes=len(actual.encode()),expected_bytes=len(expected.encode()),
                     package_matches=package==sealed['package_sha256'],expected_package=package,submitted_package=sealed['package_sha256'],
                     expected_sha256=hashlib.sha256(expected.encode()).hexdigest(),actual_sha256=hashlib.sha256(actual.encode()).hexdigest(),
                     diff_lines=len(diff.splitlines()),gate_not_passed=True,no_native_or_fit_retry=True)
        with (P/'bootstrap_failure_diagnosis_01.json').open('x',encoding='utf8') as f:json.dump(summary,f,indent=2);f.write('\n')
        print(json.dumps(summary));print(diff[:8000]);raise Captured()
    ns['verify_bootstrap']=capture
    try:ns['intake'](A,D)
    except Captured:pass
