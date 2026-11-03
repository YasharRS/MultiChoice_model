"""Close stale live-status pointers after the independently verified native result."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from xml.etree import ElementTree

from tools.class_mix_native_dashboard_status import verified_review
from tools.seal_nmda_charge_image_review import update_json_preserving_unchanged_line_bytes


def main():
    root = Path(__file__).resolve().parents[1]
    run_id = '20261031t201300z-class-mix-20261103t193209z'
    work = root.parent / 'work'
    run = work / 'kaggle_parallel_vision' / run_id
    pooled = work / 'pooled_human_fit_20261103_v29'
    proof = verified_review(root, run_id)
    if proof is None:
        raise ValueError('Exact terminal native/choice/preservation proof is required')
    tests = pooled / 'class_mix_terminal_guard_tests_01.xml'
    tree = ElementTree.parse(tests)
    suites = list(tree.getroot().iter('testsuite'))
    if (sum(int(s.get('tests', 0)) for s in suites) != 5
            or any(int(s.get('failures', 0)) or int(s.get('errors', 0)) for s in suites)):
        raise ValueError('The five terminal/UI/observer guard tests must pass')
    now = datetime.now(timezone.utc).isoformat()

    def spec(path):
        path = Path(path)
        return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    method_path = root / 'research/CURRENT_OPTIMIZATION_METHODS_20261103_v29_r50.json'
    if method_path.exists():
        raise FileExistsError(method_path)
    prior = root / 'research/CURRENT_OPTIMIZATION_METHODS_20261103_v29_r49.json'
    result = root / 'research/POST_RELU_CLASS_MIX_NATIVE_RESULT_20261103_v29.json'
    method = dict(schema='current_optimization_methods_v29', method_revision=50,
        goal_revision=29, recorded_at=now, prior_method_declaration=spec(prior),
        status='class_mix_native_negative_independently_verified_stage3_active',
        physical_method='Fixed full Wang and SNN; human-TRAIN12parameter post-ReLU class mix was tested through600 actual pairedR3 paths. No active native attempt or fitter remains.',
        current_native_result=spec(result), current_local_costs=proof['local_costs'],
        latest_completed_GPU_costs=proof['GPU_costs'],
        protected_incumbents=proof['protected_incumbents'], best_replaced=False,
        active_jobs=[], active_fitting_processes=[],
        new_observer_fits=0, current_class_mix_observer_stage='not_run_native_choice_failure',
        human_fit_accepted=False, Wang_added_value_established=False, goal_complete=False,
        recurring_scheduler='PAUSED', tests=spec(tests), tests_passed=5,
        terminal_dashboard_snapshot=spec(run / 'dashboard_snapshot_02.txt'),
        dashboard_viewer=spec(run / 'dashboard_viewer_refresh_01.json'),
        next_action=proof['next_action'])
    method_path.write_text(json.dumps(method, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    runtime_path = root / 'research/GOAL_EXECUTION_20261103_v29.json'
    runtime = json.loads(runtime_path.read_text(encoding='utf-8'))
    runtime.update(updated_at=now, current_optimization_methods=spec(method_path),
        finite_controller_terminal=True, all_current_native_jobs_terminal=True,
        native_controller_status='terminal_class_mix_bank_verified',
        native_GPU_stage='All current native jobs are terminal, preserved and reviewed. Class-mix candidate failed original choice guards; no new time/confidence calibration or best promotion.',
        next_local_stage=dict(status='native_objective_link_diagnosis_no_active_fitter', action=proof['next_action']),
        latest_local_cost_closure=proof['local_costs'],
        latest_dashboard_snapshot=spec(run / 'dashboard_snapshot_02.txt'),
        readonly_dashboard_process=json.loads((run/'dashboard_viewer_refresh_01.json').read_text(encoding='utf-8-sig')),
        input_preflight=spec(run / 'independent_input_preflight_01.json'),
        server_submission_validation=spec(run / 'server_submission_validation_01.json'),
        behavioral_choice_code_prepared_not_run=False,
        behavioral_choice_comparison_completed=True)
    update_json_preserving_unchanged_line_bytes(runtime_path, runtime)
    with (root/'research/CODE_CHANGELOG.txt').open('a', encoding='utf-8') as stream:
        stream.write('\n'+now+' | Class-mix delivery: five terminal/UI/observer guards pass; readonly viewer refreshed; stale live controller/job pointers closed. r50 carries independently verified negative native result and all costs. No new fit, held scoring, model promotion or Goal completion.\n')
    print(json.dumps(dict(status='delivery_metadata_closed', method=str(method_path), tests_passed=5)))


if __name__ == '__main__':
    main()
