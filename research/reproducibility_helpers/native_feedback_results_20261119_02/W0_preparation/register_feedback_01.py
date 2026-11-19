"""Register exactly one native-response LP proposal; no grid or submission."""
from datetime import datetime,timezone
import hashlib,json,subprocess
from pathlib import Path

B=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
O=B/'output/filtered_wang_fit_20261118_01'
I=B/'output/filtered_wang_fit_20261118_01_independent'
P=Path(__file__).resolve().parent

def pin(p):
    p=Path(p).resolve();raw=p.read_bytes()
    return dict(path=str(p),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))

def main():
    history=O/'W0_next_controller_02/4class/policy_01/history.json'
    history_review=I/'actual_W0_second_round_review.json'
    nominal=O/'archived_intrinsic_controls_02/4class_747cff8feb8d.json'
    existing=subprocess.run(['rg','--files',str(O),'-g','*verified_bank.json'],capture_output=True,text=True,check=True).stdout.splitlines()
    existing=[pin(x) for x in existing if any(r.get('task')=='4class' for r in json.loads(Path(x).read_bytes()).get('records',[]))]
    pins=[pin(history),pin(history_review),pin(nominal)]
    source=P/'propose_native_feedback_01.py'
    launcher=I/'run_registered_readonly_diagnostic_01.py'
    life=I/'cpu_terminal_stage_lifecycle_02.py'
    record=dict(schema='one_W0_native_feedback_parameter_proposal_registration_v1',
        registered_at=datetime.now(timezone.utc).isoformat(),source=pin(source),launcher=pin(launcher),lifecycle=pin(life),
        pins=pins+existing,history=pin(history),history_review=pin(history_review),nominal_archive=pin(nominal),existing_banks=existing,
        output=str(O/'W0_native_feedback_proposal_01'),
        coordination_root=r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/work/native_intrinsic_observer_coordination',
        numerical_python=r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/work/vision_runtime/Scripts/python.exe',
        local_readonly_diagnostic_only=True,worker_acquires_numerical_slot=True,
        maximum_global_single_thread_workers=2,threads_per_worker=1,worker_watchdog_seconds=120,
        human_human_margins=[.06138055280236431,.10453799040460847],
        log_gain_radius=.02,minimum_predicted_relative_J_gain=.05,
        tests_passed=4,test_source=pin(P/'test_feedback_01.py'),
        method=dict(joint_parameterization=['nmda_conductance_scale','tau_nmda_ms','class_log_gain_v1','class_log_gain_v2','class_log_gain_v3'],
            fixed_nominal_NMDA_from_actual_archived_control=[1.,100.],
            derivatives='Finite differences of full720 native R1 class/noise accuracy, fixed-clock DT, response bias and guard scalars; central Cow from +-0.05, other two axes one-sided +0.05.',
            approximation='Transport those measured derivatives to the actual archived nominal NMDA point; interactions are unknown and must be measured.',
            optimizer='Two lexicographic single-thread HiGHS LP solves: minimize the unchanged max normalized accuracy/DT MAE, then minimum L1 coordinate step. No head/observer regression or GP fit.',
            hard_proposal_constraints='Absolute log gain <=.02 including dependent last; affine JSD, max marginal bias, ties and timeouts no worse than working reference. Physical accuracy/time ranges.',
            selection='One nonduplicate prospective point only if solver succeeds and predicts >=5% J reduction. No loosening if infeasible. No predicted score enters actual native history.',
            scope='Same-cohort adaptive descriptive proposal. All20 class/noise cells/all720images; frozen sensory evidence and behavioral masks/clock. Native full-circuit R1 and independent guards still required.'),
        accepted=False,remote_submissions=0)
    path=P/'registration_01.json'
    with path.open('x',encoding='utf8',newline='\n') as f:json.dump(record,f,indent=2);f.write('\n')
    print(json.dumps(pin(path)))

if __name__=='__main__':main()
