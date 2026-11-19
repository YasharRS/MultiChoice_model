"""Preserve compact reviewed results and a read-only live retest; no model/API work."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil

B = Path(r'C:\Users\YRS\Documents\ChatGPT\Multi alternative decision making project')
R = Path(r'C:\Users\YRS\Documents\ChatGPT\Multi Alternative Decision-Making\Multichoice_goal38_restart')
O = B / 'output/filtered_wang_fit_20261118_01'
I = B / 'output/filtered_wang_fit_20261118_01_independent'
P = B / 'work/W0_sensory_variance_01'
Q = B / 'work/K3_CowDog24_probe_preparation_01'
D = B / 'work/W0_sensory_variance_R1_02/yasharkhiabanian/w0-sensory-var-c9696d31eb2b'
V = R / 'research/reviews/cowdog_variance_20261119_01'
H = R / 'research/reproducibility_helpers/cowdog_variance_20261119_01'
NOW = datetime.now(timezone.utc).isoformat()
copied = []


def read(path):
    return json.loads(Path(path).read_bytes())


def pin(path):
    path = Path(path).resolve()
    raw = path.read_bytes()
    return dict(path=str(path), sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw))


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='\n') as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


def copy(source, target):
    source = Path(source).resolve()
    target = Path(target).resolve()
    if not target.is_relative_to(R / 'research'):
        raise ValueError('Archive escaped repository research tree')
    raw = source.read_bytes()
    if re.search(rb'KGAT_[A-Za-z0-9]{16,}', raw):
        raise ValueError('Credential pattern in proposed archive')
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(raw)
    if pin(source)['sha256'] != pin(target)['sha256']:
        raise ValueError('Copy changed bytes')
    copied.append(dict(source=pin(source), archive=pin(target)))


if V.exists() or H.exists():
    raise FileExistsError('Never overwrite an earlier preservation attempt')

# Original local artifacts remain; private image-human witnesses and binary arrays stay local.
for source in sorted(P.iterdir()):
    if source.is_file() and source.suffix in ('.py', '.json', '.log'):
        copy(source, H / 'W0_preparation' / source.name)
copy(P / 'CPU_fixture_source_01/sized_kinetic_validation.py',
     H / 'W0_preparation/CPU_fixture_source_01/sized_kinetic_validation.py')
for name in (
    'prepare_independent_cowdog24p_review_01.py', 'prospective_independent_review_plan_01.json',
    'prospective_independent_review_plan_02.json', 'freeze_terminal_cowdog24p_review_01.py',
    'finish_independent_actual_cowdog24p_review_01.py', 'independent_review_controller_registration_01.json',
    'terminal_independent_review_registration_01.json', 'independent_reviewer_tests_02.log',
    'change_localization_registration_01.json',
):
    copy(Q / name, H / 'K3_preparation' / name)
for name in (
    'audit_W0_sensory_variance_scope_01.py', 'review_W0_variance_proposal_and_CPU_01.py',
    'review_W0_variance_proposal_and_CPU_02.py', 'review_W0_variance_proposal_and_CPU_03.py',
    'test_W0_variance_fixture_config_02.py', 'test_W0_variance_fixture_config_03.py',
    'review_W0_sensory_variance_packet_01.py', 'review_actual_W0_sensory_variance_R1_01.py',
    'review_actual_K3_cowdog24p_R1_01.py', 'review_actual_K3_cowdog24p_R1_02.py',
    'test_review_actual_K3_cowdog24p_R1_01.py', 'test_review_actual_K3_cowdog24p_R1_02.py',
    'localize_actual_K3_cowdog24p_R1_01.py', 'plot_reviewed_K3_cowdog24p_R1_01.py',
    'serve_reviewed_native_portal_07.py',
):
    copy(I / name, H / 'independent' / name)
copy(Path(__file__), H / Path(__file__).name)

for folder in sorted(O.iterdir()):
    if not folder.is_dir() or not folder.name.startswith(('K3_cowdog24p_', 'W0_sensory_variance_')):
        continue
    for source in sorted(folder.rglob('*')):
        if (not source.is_file() or source.suffix not in ('.json', '.log', '.txt', '.png', '.svg')
                or source.name == 'private_changed_images.json'):
            continue
        if source.stat().st_size > 2_000_000:
            raise ValueError('Review large metadata before archiving: ' + str(source))
        copy(source, V / 'outputs' / source.relative_to(O))
for name in ('W0_sensory_variance_finalization_plan_01.json', 'local_observer_portal_configuration_09.json'):
    copy(O / name, V / name)
for name in ('deployment.json', 'official_start_attestation.json', 'fresh_feedback_admission_01.json',
             'local_preparation.json', 'kernel-metadata.json', 'remote_preflight.json'):
    copy(D / name, V / 'W0_submitted' / name)

log_path = D / 'artifact_backups/w0-sensory-var-c9696d31eb2b/86f69f2fcc68/v1/live-log.json'
log = read(log_path)
def last_event(prefix):
    events = [x for x in log['events'] if x['data'].startswith(prefix)]
    return json.loads(events[-1]['data'][len(prefix):]) if events else None

snapshot = dict(schema='one_exact_private_v1_Kaggle_retest_v1', checked_at=NOW,
    ref='yasharkhiabanian/w0-sensory-var-c9696d31eb2b', version=1,
    remote_status=read(D / 'watch.json')['status'], deployment=pin(D / 'deployment.json'),
    exact_private_source_and_GPU_attestation=pin(D / 'official_start_attestation.json'),
    worker_log=pin(log_path), worker_log_captured_at=log['captured_at'],
    progress=last_event('WANG_PROGRESS '), actual_GPU_sample=last_event('VISION_GPU '),
    CUDA_probe=next(x['data'] for x in log['events'] if x['data'].startswith('CUDA_TOOLCHAIN_PROBE_OK ')),
    observer=read(O / 'W0_sensory_variance_observer_01/controller.json'),
    local_commands_independently_revalidated=True,
    extra_API_polls=0, new_GPU_submissions=0, native_final_cost_available=False,
    running_is_not_accepted_fit=True, accepted=False)
write(V / 'exact_v1_runtime_retest.json', snapshot)

k3 = read(O / 'K3_cowdog24p_independent_review_01/report.json')
result = dict(schema='K3_CowDog_shared_strength_native_result_v1', recorded_at=NOW,
    ref='yasharkhiabanian/t11-cowdog24p-7186ccf48ed9', version=1, status='COMPLETE_independently_reviewed_negative',
    independent_review=pin(O / 'K3_cowdog24p_independent_review_01/report.json'),
    localization=pin(O / 'K3_cowdog24p_change_localization_01/report.json'),
    figures=pin(O / 'K3_cowdog24p_figures_01/manifest.json'),
    archive=str(V), reference=k3['reference'], candidate=k3['candidate'],
    reduction_J_percent=k3['reduction_J_percent'], cost_ledger=k3['cost_ledger'],
    native_device_seconds=k3['native_device_seconds'], billed_wall_seconds=None,
    images_per_arm=540, DATA_paths=1080, repeats=1, all_files_preserved=370,
    reference_array_comparisons=351, changed_outcomes=34,
    image_human_agreement_changes=dict(better=13, worse=17, same=4),
    failed_point_guards=['accuracy_MAE', 'choice_JSD', 'maximum_response_bias', 'tie_fraction'],
    R3_promotion=False, final_identity_locked=False, accepted=False,
    caution='One R1 direction is negative; no neural SEM or general optimizer convergence inferred.')
write(R / 'research/K3_COW_DOG_NATIVE_RESULT_20261119.json', result)

controllers = [
    dict(pid=15476, session=84754, role='unique_exact_v1_backup_observer',
         state=str(O / 'W0_sensory_variance_observer_01/controller.json')),
    dict(pid=5436, launcher_pid=7948, session=81933, role='unique_terminal_CPU_collector',
         state=str(O / 'W0_sensory_variance_finalizer_01/runtime.json'),
         registration=pin(O / 'W0_sensory_variance_finalization_plan_01.json')),
    dict(pid=5212, launcher_pid=11932, session=3149, role='unique_terminal_independent_reviewer',
         state=str(O / 'W0_sensory_variance_independent_controller_01/runtime.json'),
         registration=pin(P / 'independent_review_controller_registration_01.json')),
]
w0 = dict(schema='W0_native_sensory_variance_execution_v1', recorded_at=NOW,
    ref=snapshot['ref'], version=1, status=snapshot['remote_status'], deployment=pin(D / 'deployment.json'),
    plan=pin(P / 'scientific_probe_plan_01.json'),
    CPU_fixture=pin(O / 'W0_sensory_variance_CPU_fixture_01/technical_receipt.json'),
    independent_proposal_review=pin(O / 'W0_sensory_variance_proposal_review_03/report.json'),
    independent_complete_packet_review=pin(O / 'W0_sensory_variance_packet_review_01/report.json'),
    runtime_evidence=pin(V / 'exact_v1_runtime_retest.json'),
    independent_terminal_review_plan=pin(P / 'actual_result_review_plan_01.json'),
    only_scientific_change='sensory_event_scale=1.5: event jump x1.5, rate /1.5, same expected sensory input; finite-step variance changes.',
    parameters_shared_across_all_images=True, input_head_and_class_gains_unchanged=True,
    DATA_paths=1440, images_per_arm=720, DATA_batches=72, actual_repeats_per_arm=1,
    CPU_case_count=6, saved_isolation_witnesses=8, CPU_fixture_process_seconds=16.125,
    all_prior_costs_retained=True, new_source_dataset_uploaded=False, new_raw_human_or_target_upload=False,
    legacy_private_aggregates_are_skipped=True,
    controllers=controllers, archive=str(V), source_archive=str(H),
    technical_CPU_pass_does_not_prove_behavioral_gain=True, accepted=False)
write(R / 'research/W0_SENSORY_VARIANCE_NATIVE_EXECUTION_20261119.json', w0)

portal_path = R / 'research/FILTERED_NATIVE_PORTAL_FEEDBACK_20261119.json'
copy(portal_path, V / 'previous_portal_06.json')
portal = dict(schema='filtered_native_portal_feedback_v3', recorded_at=NOW,
    url='http://127.0.0.1:8766/?view=live', pid=16420, session=61607,
    source=pin(I / 'serve_reviewed_native_portal_07.py'),
    configuration=pin(O / 'local_observer_portal_configuration_09.json'),
    baseline=pin(O / 'portal_baseline_variance_08.json'),
    K3_reviewed_result=pin(R / 'research/K3_COW_DOG_NATIVE_RESULT_20261119.json'),
    current_W0_native_execution=pin(R / 'research/W0_SENSORY_VARIANCE_NATIVE_EXECUTION_20261119.json'),
    page_and_SVG_HTTP_200_verified=True, extra_remote_polls=0, source_only_local_UI_change=True, accepted=False)
write(portal_path, portal)

stage = ('K3 Cow/Dog shared-strength R1 is fully preserved and independently negative: '
    'J 1.2056937777 to 1.3038276257, four point guards fail, no R3. '
    'W0 sensory_event_scale1.5 exact-private-v1 is running actual dual-T4 native DATA; '
    'unique backup, terminal collector and independent reviewer are live. Neither task accepted.')
priorities = [
    'Preserve and independently review only the existing W0 variance exact-v1; no duplicate submissions or controllers.',
    'Reuse completed K3 timing/localization evidence. Before any new run, check scope and register one global input-gain control on fixed half-head/tauE24; do not launch another marginal class-strength grid.',
    'Candidate K3 g=.5 would undo the present 500ms dose-preserving rate doubling; this is a new lower-dose model hypothesis, not an unchanged mean or a measured improvement. Not yet implemented, registered or submitted.',
    'Promote only measured beneficial native changes with all unchanged five guards. Preserve true paired R3 uncertainty, one final identity/task, all-image actual R10, zero-DATA controls and post-lock C1 confidence.',
]
jobs = [dict(ref=snapshot['ref'], version=1, status=snapshot['remote_status'], deployment=pin(D / 'deployment.json'))]
for name in ('FILTERED_NATIVE_CONTINUATION_20261118.json', 'FILTERED_NATIVE_WANG_EXECUTION_20261118.json'):
    path = R / 'research' / name
    copy(path, V / ('previous_' + name))
    doc = read(path)
    doc['previous_stage_before_variance_native_retest'] = doc.get('current_stage')
    doc['updated_at'] = NOW
    doc['stage'] = doc['current_stage'] = stage
    doc['project_active'] = True
    doc['accepted'] = False
    doc['next_actions'] = doc['next_priorities'] = priorities
    for controller in doc.get('active_controllers', []):
        controller = dict(controller, terminal=True,
            outcome='K3 full native R1 backup/collector/independent review complete; scientific point rejected.')
        doc.setdefault('terminal_controllers', []).append(controller)
    doc['active_controllers'] = controllers
    doc['remote_running_jobs'] = jobs
    doc['current_remote_jobs'] = jobs + [dict(ref=result['ref'], version=1, status='COMPLETE',
        review=pin(R / 'research/K3_COW_DOG_NATIVE_RESULT_20261119.json'))]
    doc['current_K3_CowDog_result'] = pin(R / 'research/K3_COW_DOG_NATIVE_RESULT_20261119.json')
    doc['current_W0_sensory_variance_execution'] = pin(R / 'research/W0_SENSORY_VARIANCE_NATIVE_EXECUTION_20261119.json')
    doc['local_portal'] = pin(portal_path)
    write(path, doc)

changelog = R / 'research/FILTERED_NATIVE_WANG_CHANGELOG_20261118.txt'
copy(changelog, V / 'previous_changelog.txt')
entry = (f'\n{NOW} | K3 Cow/Dog R1 COMPLETE, all370 files preserved/rehashed; full1080 paths independently replayed, '
    '351 reference arrays exact. J1.2056937777->1.3038276257 (+8.1392%), accuracyMAE9.8189->10.6181pp; '
    'accuracy/JSD/bias/tie guards fail. 34 changed outcomes:13 better/17 worse/4 equal image-human agreement; '
    'net4 extra ties. No R3/accepted best. Native2550.879827221 device-s, billed wall unknown; all prior costs retained. '
    'Reviewed pooled/per-class figures show humanSEM only; no invented R1 neuralSEM. Private image-human witnesses stay local.\n'
    f'{NOW} | New W0 sensory variance1.5 scientific control prepared and submitted once as '
    'yasharkhiabanian/w0-sensory-var-c9696d31eb2b private exact-v1: jumpx1.5/rate divided1.5, expected sensory mean retained. '
    'Full720/arm, two4000-neuron T4 devices,72 DATA batches; same head/clock/readout/offset/other physiological parameters. '
    'Six CPU fixture cases/eight isolation witnesses and independent source/whole-notebook packet replay passed; '
    'CPU16.125s retained. Metadata intake failures/config test failures preserved; no discarded failed scientific result. '
    '7 contract+4 repaired-config+12 actual-review tests passed; earlier empty direct pytest-file log is not a test result. '
    'Live watcher15476/session84754, collector5436/session81933, independent reviewer5212/session3149; bound sources unchanged.\n'
    f'{NOW} | User-requested retest revalidated actual live controller commands, exact private-v1 worker DATA and timestamped '
    'dual-T4 samples from the existing watcher; no duplicate API monitor or GPU submission. Portal07 PID16420/session61607 '
    'serves reviewed K3 negative result plus actual W0 progress, page/SVG HTTP200. Goal active/unachieved. '
    'Next K3 priority is one preregistered global input-strength/temporal-evidence control after exact scope check, '
    'not an automatic extra class-gain grid; no such new K3 run exists yet.\n')
with changelog.open('a', encoding='utf-8', newline='\n') as stream:
    stream.write(entry)

attributes = R / '.gitattributes'
with attributes.open('a', encoding='utf-8', newline='\n') as stream:
    stream.write('\n# Preserve bound variance sources and reviewed native artifacts byte-exact.\n'
        'tools/*w0_sensory_variance*.py -text whitespace=blank-at-eol,blank-at-eof,space-before-tab,cr-at-eol\n'
        'research/K3_COW_DOG_NATIVE_RESULT_20261119.json -text\n'
        'research/W0_SENSORY_VARIANCE_NATIVE_EXECUTION_20261119.json -text\n'
        'research/reviews/cowdog_variance_20261119_01/** -text whitespace=blank-at-eol,blank-at-eof,space-before-tab,cr-at-eol\n'
        'research/reviews/cowdog_variance_20261119_01/**/*.svg -text -whitespace\n'
        'research/reproducibility_helpers/cowdog_variance_20261119_01/** -text whitespace=blank-at-eol,blank-at-eof,space-before-tab,cr-at-eol\n'
        'tools/research_portal_assets/k3_cowdog24p*.svg -text -whitespace\n'
        'tools/research_portal_assets/k3_cowdog24p_review.html -text\n')

write(V / 'preservation_manifest.json', dict(schema='compact_native_result_and_source_preservation_v1',
    created_at=NOW, copied_files=copied,
    previous_preservation=pin(R / 'research/reviews/native_feedback_results_20261119_02/preservation_manifest.json'),
    bound_production_sources=[pin(x) for x in sorted((R / 'tools').glob('*w0_sensory_variance*.py'))],
    no_API=True, no_new_fits=True, no_new_native_run=True,
    no_raw_human_or_private_changed_image_witness_archived=True,
    all_unique_payloads_remain_local=True, accepted=False))
print(json.dumps(dict(copied_files=len(copied), copied_bytes=sum(x['archive']['bytes'] for x in copied),
    snapshot=pin(V / 'exact_v1_runtime_retest.json'), last_progress=snapshot['progress'],
    preservation_manifest=pin(V / 'preservation_manifest.json')), ensure_ascii=False))
