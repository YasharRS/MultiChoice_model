"""Register matched reporting before seeing the new native choice outcomes."""
from datetime import datetime,timezone
from pathlib import Path
import json
import shutil
import time
from xml.etree import ElementTree
from tools.class_mix_step_observer_source import driver,reviewer
from tools.seal_nmda_charge_image_review import read,meta,write_new,update_json_preserving_unchanged_line_bytes

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT.parent/'work/pooled_human_fit_20261103_v29'


def main():
    cpu,tick=time.process_time(),time.monotonic();now=datetime.now(timezone.utc).isoformat()
    for fn,name in ((driver,'tools/fit_class_mix_step_observers.py'),(reviewer,'tools/review_class_mix_step_observers.py')):
        if (ROOT/name).read_bytes()!=fn(ROOT):raise ValueError('Qualified reporter math/review derivation changed')
    tests=BASE/'native_mix_observer_tests_02.xml'
    suites=list(ElementTree.parse(tests).getroot().iter('testsuite'))
    if sum(int(s.get('tests',0)) for s in suites)!=3 or any(int(s.get('failures',0)) or int(s.get('errors',0)) for s in suites):
        raise ValueError('All three qualification/support guards must pass')
    forecast=50*1024**2+512*1024**2
    if shutil.disk_usage(ROOT).free<forecast:raise OSError('Insufficient local reporting/save reserve')
    policy_path=ROOT/'research/CLASS_MIX_NATIVE_STEP_OBSERVER_POLICY_20261103_v29.json'
    names=['tools/fit_class_mix_step_observers.py','tools/review_class_mix_step_observers.py',
        'tools/class_mix_step_observer_source.py','tools/screen_class_mix_step_native.py',
        'tools/review_class_mix_step_native.py','behavioral/research/nmda_charge_reporting.py',
        'behavioral/research/pooled_observation.py','behavioral/research/mean_confidence_transfer.py',
        'behavioral/research/wang_bo_observation.py','tools/review_wang_bo_observers.py',
        'tools/review_mean_confidence_transfer.py']
    policy=dict(schema='prospective_native_mix_step_matched_M1_observer_policy_v29',registered_at=now,
        status='registered_before_real_calibration_and_native_choice_scores',
        choice_policy=meta(ROOT/'research/CLASS_MIX_NATIVE_STEP_CHOICE_POLICY_20261103_v29.json'),
        native_design=meta(ROOT/'research/CLASS_MIX_NATIVE_STEP_SEARCH_20261103_v29.json'),
        primary_confidence='M1',max_fit_processes=2,threads_per_process=1,
        worker_watchdog_seconds=1200,attempt_watchdogs_seconds=dict(histogram=10,confidence=120),
        maximum_evaluations_per_attempt=2000,maximum_new_reporter_cells=4,
        candidate_cells=['K4_STEP0','K4_STEP1','K4_STEP2'],matched_reference_cell='K4_W100',
        same_raw_native_R3_and_4000human_rows=True,
        prior_local_costs=meta(BASE/'class_mix_step_preparation_costs_01.json'),
        fit_authorization='Only after independent1800-path native review and all five original nonworse choice/control guards for each admitted candidate. Zero qualified candidates stops before target reconstruction or fitting.',
        confidence_histogram_and_M0_secondary_only=True,matched_free_time_coefficients=2,
        TRAIN_moment_time_dispersion_coefficients=2,matched_free_M1_coefficients=4,
        observation_noise_not_neural_repetitions=True,
        reference_not_reused_from_different_R10_or_image_support=True,
        numerical_math_startguards_watchdogs_and_independent_mean_verification_unchanged=True,
        original_protocol_folds_and_200TRAIN_margins_unchanged=True,
        source_sha256={n:meta(ROOT/n)['sha256'] for n in names},
        held_outcomes_used=False,human_fit_accepted=False,best_replaced=False,goal_complete=False)
    write_new(policy_path,policy)
    preparation=BASE/'class_mix_step_observer_preparation_01.json'
    result=dict(schema='prepared_native_mix_step_matched_reporters_v29',status='code_and_guards_ready_not_run_on_real_data',
        policy=meta(policy_path),guard_tests=meta(tests),tests_passed=3,
        code_derivation_reversible_for_all_other_fitter_functions=True,
        output_forecast_bytes=50*1024**2,save_reserve_bytes=512*1024**2,
        new_real_observer_fits=0,new_held_scores=0,new_native_paths=0,best_replaced=False,
        human_fit_accepted=False,goal_complete=False,actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_new(preparation,result)
    costs_path=BASE/'class_mix_step_observer_preparation_costs_01.json'
    write_new(costs_path,dict(schema='chained_native_mix_step_observer_preparation_costs_v29',recorded_at=now,
        previous=policy['prior_local_costs'],preparation=meta(preparation),
        additional_actual_process_seconds_lower_bound=result['actual_process_seconds'],
        tests_and_code_authoring_CPU='Unmeasured, not zero',all_prior_costs_retained=True,new_real_observer_fits=0))
    method_path=ROOT/'research/CURRENT_OPTIMIZATION_METHODS_20261103_v29_r53.json'
    method=read(ROOT/'research/CURRENT_OPTIMIZATION_METHODS_20261103_v29_r52.json')
    method.update(method_revision=53,recorded_at=now,
        prior_method_declaration=meta(ROOT/'research/CURRENT_OPTIMIZATION_METHODS_20261103_v29_r52.json'),
        current_local_costs=meta(costs_path),matched_reporters_preparation=meta(preparation),
        matched_observer_policy=meta(policy_path),new_real_observer_fits=0,
        observer_guard_tests=meta(tests),observer_guard_tests_passed=3)
    write_new(method_path,method)
    runtime_path=ROOT/'research/GOAL_EXECUTION_20261103_v29.json';runtime=read(runtime_path)
    runtime.update(updated_at=now,current_optimization_methods=meta(method_path),current_local_costs=meta(costs_path),
        latest_local_cost_closure=meta(costs_path),current_class_mix_step_observer_policy=meta(policy_path),
        current_class_mix_step_observer_preparation=meta(preparation),new_real_human_observer_fits=0,
        last_goal_turn_classification='progress')
    update_json_preserving_unchanged_line_bytes(runtime_path,runtime)
    with (ROOT/'research/CODE_CHANGELOG.txt').open('a',encoding='utf-8') as stream:
        stream.write('\n'+now+' | Native mix-step reporters prepared before choice outcomes: at most3choice-qualified candidates plus same-support reference; exact existing M1/time math, original mean-endpoint scales and independent scalar review retained. Three guards passed, including no target parsing/fitting for failed choices. No real calibration/held scoring/native-path addition. Existing native controller and all bound sources remain unchanged.\n')
    print(json.dumps(dict(status=result['status'],new_real_observer_fits=0)))


if __name__=='__main__':main()
