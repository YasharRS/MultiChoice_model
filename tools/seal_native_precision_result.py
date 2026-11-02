"""Seal the independent fixed-R3 audit, preservation and once-only costs."""
from pathlib import Path
from datetime import datetime, timezone
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from behavioral.pilot.common import read, sha
from tools.kaggle_parallel_vision import write_json


def binding(path):
    return dict(path=str(Path(path).resolve()), sha256=sha(path))


def seal():
    local = ROOT.parent / 'work/pooled_human_fit_20261101'
    pointer = read(local / 'native_precision_build_pointer_01.json')
    run = Path(pointer['state']).parent
    target = ROOT / 'research/NATIVE_PRECISION_R3_REVIEW_20261103.json'
    if target.exists():
        raise FileExistsError('Do not replace the sealed result or charge again')
    paths = dict(
        published_artifacts=run / 'published_artifact_audit_01/audit.json',
        native_bank=run / 'verified_01/comparison.json',
        TRAIN_review=local / 'native_precision_R3_TRAIN_review_01.json',
        independent_metrics=local / 'native_precision_R3_TRAIN_independent_check_01.json',
        account_costs=local / 'account_costs_after_native_precision_01.json',
    )
    records = {k: read(p) for k, p in paths.items()}
    for k in ('published_artifacts', 'native_bank', 'TRAIN_review', 'independent_metrics'):
        if records[k]['status'] != 'verified':
            raise ValueError('Independent verification missing: ' + k)
    artifacts, bank, review, audit = [records[k] for k in (
        'published_artifacts', 'native_bank', 'TRAIN_review', 'independent_metrics')]
    assert artifacts['published_payload_files'] == 1262
    assert artifacts['all_available_published_files_rehashed']
    assert bank['native_data_paths'] == 1500
    assert review['combined_actual_model_paths'] == audit['actual_model_paths_checked'] == 2250
    assert audit['score_views'] == 45 and audit['original_source_block_checks'] == 75
    assert audit['max_absolute_metric_error'] < 1e-12
    assert audit['TRAIN_partitions_and_targets_verified']
    assert not review['held_human_outcomes_read'] and not audit['held_human_outcomes_read']
    assert not review['observer_fitting_performed'] and review['new_fits'] == 0
    assert review['summary']['3class']['next_larger_TRAIN_rule'] == 'mean_matched'
    assert review['summary']['4class']['next_larger_TRAIN_rule'] is None
    costs = records['account_costs']['additional_deduplicated_terminal_attempts']
    assert len(costs) == len({(r['ref'], r['version']) for r in costs}) == 6
    assert all(r['status'] == 'COMPLETE' and r['version'] == 1 for r in costs)
    result = dict(
        schema='independently_sealed_fixed_parameter_R3_TRAIN_precision_v1',
        status='verified_K3_larger_TRAIN_supported_K4_negative_preserved',
        created_at=datetime.now(timezone.utc).isoformat(),
        source=binding(__file__), run_id=bank['run_id'],
        **{k: binding(p) for k, p in paths.items()},
        local_path_repair=binding(run / 'local_download_path_repair_01/repair.json'),
        published_payload_files=artifacts['published_payload_files'],
        published_payload_bytes=artifacts['published_payload_bytes'],
        all_captured_logs_retained=True, all_prior_costs_retained=True,
        new_actual_native_paths=1500, cached_R1_paths_reused=750,
        total_actual_R3_model_paths=2250, summary=review['summary'],
        decision='Advance only K3 mean-matched frozen drive-time family to original full ownTRAIN gates. K4 failed 3/5 promotion; no unchanged retry or expanded parameter grid.',
        limitations=[
            'R3 pilot is not full original source-block coverage or final R10.',
            'Fold-specific heads are not one final identity.',
            'About40percent K3 relative JSD reduction is not percent human fit; accuracy error and class bias remain.',
            'No new DT, RT or confidence result, observer fitting or held human scoring.',
            'Same-cohort adaptive internal validation; original margins and endpoints unchanged.',
        ],
        next_parallel_actions=[
            'K3 frozen mean-matched full native coverage and original ownTRAIN source/subject gates, then matched observers only if qualified.',
            'K4 TRAIN-only evidence-to-native fidelity diagnosis before any new model proposal.',
        ],
        original_observations=25200, original_source_and_subject_protocol_unchanged=True,
        new_parameter_points=0, new_fits=0, held_human_outcomes_read=False,
        human_fit_accepted=False, final_identity_selected=False, final_R10_confirmation=False,
        goal_complete=False,
    )
    write_json(target, result)
    repair = ROOT / 'research/ARTIFACT_LONG_PATH_REPAIR_20261103.json'
    assert not repair.exists()
    write_json(repair, dict(
        schema='verified_host_download_path_repair_v1',
        status='verified', demonstrated_cause='Canonical path255 chars; temporary .part suffix crosses Windows MAX_PATH.',
        before_source=binding(local / 'artifact_long_path_fix_01/vision_artifacts.py'),
        exact_terminal_file_recovery=result['local_path_repair'],
        repaired_source=binding(ROOT / 'tools/vision_artifacts.py'),
        initial_failures=[binding(local / ('artifact_long_path_tests_'+n+'.xml')) for n in ('01', '02')],
        passing_tests=binding(local / 'artifact_long_path_tests_03.xml'), passing_test_count=32,
        scope='Extended-length paths only for local file IO; canonical ref/version/path metadata, hashes and resume binding unchanged. Frozen input copy/lock paths covered too.',
        remote_model_or_source_changed=False, new_remote_retry=False,
    ))
    return result


if __name__ == '__main__':
    r = seal()
    print(dict(status=r['status'], files=r['published_payload_files'], new_fits=0, goal_complete=False))
