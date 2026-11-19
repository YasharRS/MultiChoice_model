"""Preserve the measured negative result without changing any submitted model."""
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

B = Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
O = B / 'output/filtered_wang_fit_20261118_01'
I = B / 'output/filtered_wang_fit_20261118_01_independent'
P = B / 'work/K3_global_gain_01'
R = Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
ARCHIVE = R / 'research/reviews/global_gain_result_20261119_01'
HELPERS = R / 'research/reproducibility_helpers/global_gain_result_20261119_01'


def pin(path):
    path = Path(path).resolve()
    data = path.read_bytes()
    return dict(path=str(path), sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))


def read(path):
    return json.loads(Path(path).read_bytes())


def save(path, value, exclusive=True):
    with Path(path).open('x' if exclusive else 'w', encoding='utf8', newline='\n') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


def main():
    assert not ARCHIVE.exists() and not HELPERS.exists(), 'Preserve prior archive attempts'
    now = datetime.now(timezone.utc).isoformat()
    report_path = O / 'K3_global_gain_independent_review_01/report.json'
    report = read(report_path)
    localization_path = O / 'K3_global_gain_change_localization_01/report.json'
    localization = read(localization_path)
    route_path = B / 'work/current_R1_routing_01/K3_route_01.json'
    route = read(route_path)
    assert report['status'] == 'passed' and not report['accepted']
    assert report['images_per_arm'] == 540 and report['DATA_paths'] == 1080
    assert report['repeats'] == [0] and report['files_rehashed'] == 370
    assert route['action'] == 'review_bottleneck_no_unchanged_R3'
    assert localization['changed_outcomes'] == 174
    bank_path = Path(report['verified_bank']['path'])
    bank = read(bank_path)
    inventory = read(bank['inventory']['path'])
    assert inventory['backup_complete'] and inventory['session_status'] == 'COMPLETE'
    assert len(inventory.get('errors', [])) == 0
    plan = read(O / 'K3_global_gain_finalization_plan_01.json')
    ancestry_path = O / 'K3_global_gain_result_cost_ancestry_01.json'
    save(ancestry_path, dict(
        schema='K3_global_gain_result_cost_ancestry_v1', current_native_ledger=report['cost_ledger'],
        additional_prior_scientific_ledger=plan['additional_prior_cost_ledger'],
        all_original_ancestry_links_retained=True, overlapping_ancestry_not_summed_twice=True,
        native_device_seconds_this_job=report['native_device_seconds'],
        device_seconds_exclude_compile_fixtures_and_billed_wall=True,
        authoritative_billed_wall_seconds=None,
        collector_CPU_seconds=bank['collector_cost']['CPU_seconds'],
        independent_review_CPU_seconds=report['process_CPU_seconds'],
        localization_CPU_seconds=localization['process_CPU_seconds'],
        plot_CPU_seconds=read(O / 'K3_global_gain_figures_01/report.json')['process_CPU_seconds'],
        no_budget_reset=True, accepted=False))

    ARCHIVE.mkdir(parents=True)
    HELPERS.mkdir(parents=True)
    copies = []

    def preserve(path, helper=False):
        path = Path(path).resolve()
        data = path.read_bytes()
        assert not re.search(rb'KGAT_[A-Za-z0-9]{16,}', data), 'Credential-shaped payload; archive stopped'
        receipt = pin(path)
        name = f'{len(copies):03}_{receipt["sha256"][:8]}_{path.stem[:40]}{path.suffix}'
        dest = (HELPERS if helper else ARCHIVE) / name
        assert len(str(dest)) < 245, 'Archive member must fit Windows paths'
        dest.write_bytes(data)
        assert dest.read_bytes() == data and pin(dest)['sha256'] == receipt['sha256']
        copies.append(dict(original=receipt, preserved=pin(dest)))
        return pin(dest)

    authority_names = ['FILTERED_NATIVE_CONTINUATION_20261118.json',
                       'FILTERED_NATIVE_WANG_EXECUTION_20261118.json',
                       'K3_GLOBAL_SENSORY_GAIN_EXECUTION_20261119.json',
                       'FILTERED_NATIVE_PORTAL_FEEDBACK_20261119.json']
    for name in authority_names:
        preserve(R / 'research' / name)

    result = dict(
        schema='K3_global_sensory_gain_native_result_v1', recorded_at=now,
        ref='yasharkhiabanian/t11-globalgain-0ae1e35a2d17', version=1,
        status='COMPLETE_independently_reviewed_negative', independent_review=pin(report_path),
        localization=pin(localization_path), confirmation_route=pin(route_path),
        figures=pin(O / 'K3_global_gain_figures_01/report.json'),
        reference=report['reference'], candidate=report['candidate'],
        reduction_J_percent=report['reduction_J_percent'], cost_ancestry=pin(ancestry_path),
        cost_ledger=report['cost_ledger'], native_device_seconds=report['native_device_seconds'],
        billed_wall_seconds=None, images_per_arm=540, DATA_paths=1080, actual_repeats=[0],
        all_files_preserved=370, inventory_bytes=report['inventory_bytes'],
        reference_array_comparisons=351, changed_outcomes=localization['changed_outcomes'],
        image_human_agreement_changes=localization['human_image_agreement'],
        within_image_unique_response_latency_shift=localization['unique_in_both_latency_shift'],
        signed_class_response_bias=localization['signed_class_response_bias'],
        failed_point_guards=route['unresolved_point_guards'], R3_promotion=False,
        interpretation='Global DATA gain0.5 delays all522 common unique decisions but worsens cellwise accuracy/JSD/bias/timeouts. This is a lower-dose intervention, not mean-preserving variance. Do not infer all temporal/connection models fail or repeat unchanged gain0.5.',
        next_scope='Select one limited shared connection-direction/causal-timing hypothesis only after exact archived-scope and bottleneck review; no blind scalar grid.',
        archive=str(ARCHIVE), human_image_witnesses_remain_local=True,
        accepted=False, final_identity_locked=False, goal_achieved=False)
    public_path = R / 'research/K3_GLOBAL_GAIN_NATIVE_RESULT_20261119.json'
    save(public_path, result)

    execution_path = R / 'research/K3_GLOBAL_SENSORY_GAIN_EXECUTION_20261119.json'
    execution = read(execution_path)
    execution.update(status='COMPLETE_independently_reviewed_negative', finished_review_at=now,
                     actual_candidate_behavioral_cost_available=True, result=pin(public_path),
                     all_controllers_terminal=True, all_files_preserved=370,
                     accepted=False, final_identity_locked=False)
    save(execution_path, execution, False)

    stage = ('K3 global DATA gain0.5 completed54/54,370files preserved/full raw independent review: '
             'J1.2056937777->1.7266212000 (+43.2056%), accuracyMAE9.8189->14.0613pp. '
             'All522 common unique decisions delayed mean37.672ms but Dog over-response/Horse under-response worsened; '
             'no unchangedR3. Corrected W0 remains in actual candidate native measurement under its three existing controllers. '
             'No task accepted; all original R3/R10/zeroDATA/C1 requirements retained.')
    for name in authority_names[:2]:
        path = R / 'research' / name
        doc = read(path)
        doc['previous_stage_before_global_gain_result'] = doc.get('current_stage', doc.get('stage'))
        doc.update(updated_at=now, current_stage=stage, stage=stage,
                   current_K3_global_gain_result=pin(public_path),
                   current_K3_global_gain_execution=pin(execution_path), accepted=False, project_active=True)
        if 'active_controllers' in doc:
            closed = [entry for entry in doc['active_controllers'] if entry.get('task') == '3class']
            for entry in closed:
                entry.update(terminal=True, state_receipt=pin(entry['state']), process_missing_verified=True)
            doc.setdefault('terminal_controllers', []).extend(closed)
            doc['active_controllers'] = [entry for entry in doc['active_controllers'] if entry.get('task') != '3class']
        for key in ('remote_running_jobs', 'current_remote_jobs'):
            if key in doc:
                doc['previous_' + key + '_before_global_gain_result'] = doc[key]
                doc[key] = [entry for entry in doc[key] if entry.get('ref') != result['ref']]
        if 'next_actions' in doc:
            doc['previous_next_actions_before_global_gain_result'] = doc['next_actions']
            doc['next_actions'] = [
                'Follow only the existing W0 fixed-variance watcher19224/session76080, collector24476/session32113 and independent reviewer23436/session73518. No duplicate API/download/GPU submission.',
                'After full W0 terminal backup and independent raw review, run the prospectively registered current-R1 router. Genuine J improvement may require real pairedR3 uncertainty review; R1 does not establish acceptance.',
                'K3 globalgain0.5 is now independently negative. Preserve its score/guards/costs and per-cell localization; do not repeat it or the two rejected static class-strength directions unchanged.',
                'The next K3 study must address the measured remaining shared-evidence/timing defect with one exact-scope audited hypothesis. Slower decisions alone did not improve all-class choices; do not reinterpret the diagnostic as an optimized weight or native gradient.',
                'Retain all separate HH limits/five native guards and matched controls, actual pairedR3, one locked identity/task, all-imageR10, zeroDATA and post-lockC1 confidence. Goal remains active/unachieved.']
        save(path, doc, False)

    portal_path = R / 'research/FILTERED_NATIVE_PORTAL_FEEDBACK_20261119.json'
    portal = read(portal_path)
    portal.update(recorded_at=now, pid=13784, session=33911,
                  source=pin(I / 'serve_reviewed_native_portal_08.py'),
                  configuration=pin(O / 'local_observer_portal_configuration_10.json'),
                  K3_global_gain_reviewed_result=pin(public_path),
                  HTTP_verification=pin(P / 'portal_08_HTTP_verification_02.json'),
                  previous_portal_pid=16420, previous_portal_confirmed_stopped=True,
                  extra_remote_polls=0)
    save(portal_path, portal, False)

    files = [report_path, bank_path, Path(bank['inventory']['path']),
             Path(report['cost_ledger']['path']), ancestry_path, localization_path, route_path,
             O / 'K3_global_gain_finalizer_01/completion_record.json',
             O / 'K3_global_gain_finalizer_01/native_review_01/globalgain_collector_scope.json',
             O / 'K3_global_gain_observer_01/controller.json',
             O / 'K3_global_gain_finalizer_01/runtime.json',
             O / 'K3_global_gain_independent_controller_01/runtime.json',
             O / 'K3_global_gain_figures_01/report.json',
             O / 'K3_global_gain_figures_01/numeric.json']
    files += list((O / 'K3_global_gain_figures_01').glob('*.png'))
    for directory in ['K3_global_gain_change_localization_01_operational_01',
                      'K3_global_gain_figures_01_operational_01']:
        files += [p for p in (O / directory).rglob('*') if p.is_file() and p.suffix in ('.json', '.log', '.py')]
    files += [P / name for name in ['change_localization_registration_01.json',
                                    'figures_registration_01.json',
                                    'terminal_independent_review_registration_02.json',
                                    'portal_08_preparation_01.json', 'portal_08_verification_01_failure.json',
                                    'portal_08_verification_02.json', 'portal_08_HTTP_verification_02.json']]
    files += [O / 'local_observer_portal_configuration_10.json']
    for file in files:
        preserve(file)
    for name in ['localize_actual_K3_global_gain_R1_01.py', 'plot_reviewed_K3_global_gain_R1_01.py',
                 'serve_reviewed_native_portal_08.py', 'review_actual_K3_global_gain_R1_02.py',
                 'run_registered_readonly_diagnostic_01.py', 'cpu_terminal_stage_lifecycle_02.py']:
        preserve(I / name, True)
    preserve(__file__, True)
    for name in authority_names:
        preserve(R / 'research' / name)
    preserve(public_path)

    save(ARCHIVE / 'preservation_manifest.json', dict(
        schema='independent_negative_global_gain_result_preservation_v1', recorded_at=now,
        copies=copies, all_copied_streams_byte_verified=True,
        every_published_payload_already_preserved_by_original_observer=True,
        raw_human_rows_credentials_private_image_witnesses_archived=False,
        submitted_sources_inputs_results_unchanged=True, accepted=False))
    changelog = R / 'research/FILTERED_NATIVE_WANG_CHANGELOG_20261118.txt'
    with changelog.open('a', encoding='utf8', newline='\n') as stream:
        stream.write('\n' + now + ' | K3 global DATA gain0.5 COMPLETE,370files/29,027,941B preserved;1080paths and351reference arrays independently replayed. J1.2056937777->1.7266212000(+43.2056%), accuracyMAE9.8189->14.0613pp; JSD/bias/timeouts worsen while ties decrease.174changed outcomes; all522 common unique decisions slower(mean37.672ms), Dog over-response and Horse under-response remain. No unchanged R3/new optimum/acceptance. Native2524.409318930001device-s and all prior ledgers retained; billed wall unknown. Source-pinned read-only localization and pooled/by-class figures completed with humanSEM only, no new fit/simulation.\n')
        stream.write(now + ' | Local portal08 shows independently verified54/54 and negative scientific result; existing W0 native candidate measurement continues. Portal import-path/stdout test-harness failures preserved/repaired without model changes or Kaggle retries. Zero extra API polling. Original three K3 controllers terminal; existing three W0 controllers retained. Goal active/unachieved.\n')
    attrs = R / '.gitattributes'
    text = attrs.read_text(encoding='utf8')
    with attrs.open('a', encoding='utf8', newline='\n') as stream:
        for directory in [ARCHIVE, HELPERS]:
            line = directory.relative_to(R).as_posix() + '/** -text -whitespace'
            if line not in text:
                stream.write('\n' + line + '\n')
    print(json.dumps(dict(public_result=pin(public_path), archive_copies=len(copies),
                          archive=pin(ARCHIVE / 'preservation_manifest.json'), accepted=False)))


if __name__ == '__main__':
    main()
