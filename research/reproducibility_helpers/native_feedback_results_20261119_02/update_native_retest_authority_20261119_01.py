"""Record the current exact GPU run and preserve negative findings without refits."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import re

B = Path(r'C:\Users\YRS\Documents\ChatGPT\Multi alternative decision making project')
R = Path(r'C:\Users\YRS\Documents\ChatGPT\Multi Alternative Decision-Making\Multichoice_goal38_restart')
O = B/'output/filtered_wang_fit_20261118_01'
I = B/'output/filtered_wang_fit_20261118_01_independent'
REV = R/'research/reviews/native_feedback_results_20261119_02'
HELP = R/'research/reproducibility_helpers/native_feedback_results_20261119_02'


def pin(p):
    p = Path(p).resolve(); data = p.read_bytes()
    return dict(path=str(p), sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))


def read(p):
    return json.loads(Path(p).read_bytes())


def save(p, value, exclusive=True):
    with Path(p).open('x' if exclusive else 'w', encoding='utf8', newline='\n') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False); stream.write('\n')


def main():
    now = datetime.now(timezone.utc).isoformat()
    extra = []
    def copy(p, subdir):
        p = Path(p); target = (HELP if p.suffix=='.py' else REV)/subdir/p.name
        target.parent.mkdir(parents=True, exist_ok=True)
        raw = p.read_bytes(); assert not re.search(rb'KGAT_[A-Za-z0-9]{16,}',raw)
        with target.open('xb') as stream:stream.write(raw)
        assert pin(target)['sha256']==pin(p)['sha256']
        extra.append(dict(source=pin(p), repository_path=target.relative_to(R).as_posix(), sha256=pin(target)['sha256']))
    for p in [I/'serve_reviewed_native_portal_05.py',I/'compare_W0_feedback_to_nominal_archive_01.py',
              I/'compare_W0_feedback_to_nominal_archive_02.py',Path(__file__)]:
        copy(p, Path('.'))
    W = B/'work/W0_trust_feedback_01'
    for p in [W/'feedback_vs_nominal_registration_01.json',W/'feedback_vs_nominal_registration_02.json',
              O/'W0_feedback_vs_nominal_actual_02/report.json',
              O/'W0_feedback_vs_nominal_actual_01_operational_01/runtime.json',
              O/'W0_feedback_vs_nominal_actual_01_operational_01/readonly_diagnostic.log',
              O/'W0_feedback_vs_nominal_actual_02_operational_01/runtime.json']:
        copy(p, Path('additional_W0_diagnostic')/p.parent.name)
    for p in [O/'portal_baseline_cowdog24p_07.json',O/'local_observer_portal_configuration_08.json']:
        copy(p, Path('portal'))
    save(REV/'additional_preservation_manifest.json',dict(schema='additional_compact_preservation_v1',
        generated_at=now, files=extra, prior_manifest=pin(REV/'preservation_manifest.json'),
        credentials_included=False,raw_human_rows_included=False,accepted=False))

    report_path = O/'W0_native_feedback_independent_native_review_01/report.json'
    report = read(report_path)
    novelty_path = O/'W0_feedback_vs_nominal_actual_02/report.json'; novelty = read(novelty_path)
    assert novelty['comparisons']['archived_nominal']['changed_unique_choice']==0
    assert novelty['scores']['candidate']['J']==novelty['scores']['archived_nominal']['J']
    assert not report['actual_R1_screen_qualified_for_paired_confirmation']
    w0 = dict(schema='W0_native_feedback_independent_result_registration_v1',recorded_at=now,
        ref='yasharkhiabanian/w0-feedback-49a5b95f7961',version=1,status='COMPLETE',
        independent_review=pin(report_path),nominal_archive_comparison=pin(novelty_path),
        human_rows=14324,images_per_arm=720,actual_repeats=[0],preserved_files=402,
        scores=report['independent_scores'],J_reduction_from_retained_reference_percent=report['J_reduction_percent'],
        five_guards=report['five_guards'],qualified_for_R3=False,
        new_class_strength_point_added_zero_raw_choice_changes_vs_archived_nominal=True,
        interpretation='The retained-reference improvement is reproduced by the archived nominal NMDA setting. The small Cow/Pear rescaling adds no new raw choices at paired R0; it changes 599 latencies and 606 gaps. This is not a new best fit or an isolated learned-weight gain.',
        primary_failure='max_response_bias',HH_accuracy_passed=False,
        native_device_seconds=report['native_device_seconds'],cost_ledger=report['cost_ledger'],
        numerical_review_CPU_seconds=report['process_CPU_seconds'],
        additional_diagnostic_CPU_seconds=novelty['process_CPU_seconds'],
        cost_ancestry_not_summed_again=True,billed_wall_seconds_unknown=True,
        confidence_not_fitted=True,accepted=False,final_identity_locked=False)
    w0path=R/'research/W0_NATIVE_FEEDBACK_RESULT_20261119.json';save(w0path,w0)
    dpath=B/'work/K3_cowdog24p_R1_01/yasharkhiabanian/t11-cowdog24p-7186ccf48ed9/deployment.json'
    d=read(dpath);observer=O/'K3_cowdog24p_observer_01/controller.json';watch=read(observer)
    finalizer=O/'K3_cowdog24p_finalizer_01/runtime.json';f=read(finalizer)
    assert watch['pid']==24528 and f['pid']==15864
    Q=B/'work/K3_CowDog24_probe_preparation_01'
    k3=dict(schema='K3_CowDog_identification_native_execution_v1',recorded_at=now,
        proposal=pin(R/'research/K3_COW_DOG_IDENTIFICATION_PROPOSAL_20261119.json'),
        original_failure=pin(Q/'native_failure_preservation_01.json'),
        exact_demonstrated_cause=pin(Q/'portable_gain_cause_review_01.json'),
        registered_gain_registry=pin(Q/'registered_cowdog24_gains.json'),
        portable_source_review=pin(I/'K3_cowdog24p_packet_review_02.json'),
        runtime_retest=pin(REV/'K3_runtime_retest.json'),deployment=pin(dpath),
        ref=d['job']['kernel_slug'],version=1,status_at_observation=watch['task_status'],
        actual_user_accounts_changed=False,CUDA_two_distinct_T4_passed=True,
        registered_physical_gain_bits_unchanged=True,source_serialization_fix_only=True,
        initial_failed_native_DATA_paths=0,initial_failed_neural_seconds=0,
        initial_setup_GPU_billing_unknown=True,
        registered_repair_verified_on_actual_Kaggle_Numpy_2_1_3=True,
        new_submission_after_readonly_connection_reset_only=True,
        complete_coverage_required=dict(images_per_arm=540,DATA_paths=1080,batches=54,repeats=[0]),
        observer=dict(pid=24528,state=str(observer),role='unique_exact_v1_backup_observer'),
        finalizer=dict(pid=15864,launcher_pid=15196,session=6708,state=str(finalizer),
            registration=pin(O/'K3_cowdog24p_finalization_plan_01.json'),role='unique_terminal_CPU_collector'),
        accepted=False,final_identity_locked=False,automatic_additional_GPU_submission=False)
    k3path=R/'research/K3_COW_DOG_NATIVE_EXECUTION_20261119.json';save(k3path,k3)
    portal=dict(schema='filtered_native_portal_feedback_v2',recorded_at=now,
        url='http://127.0.0.1:8766/?view=live',source=pin(I/'serve_reviewed_native_portal_06.py'),
        pid=21680,session=57906,configuration=pin(O/'local_observer_portal_configuration_08.json'),
        baseline=pin(O/'portal_baseline_cowdog24p_07.json'),
        preflight=pin(REV/'portal_preflight.json'),extra_remote_polls=0,
        source_only_local_UI_change=True,accepted=False)
    portalpath=R/'research/FILTERED_NATIVE_PORTAL_FEEDBACK_20261119.json';save(portalpath,portal,False)
    stage='K3 independent Cow/Dog input-direction experiment: cause-verified portable-float repair passed actual remote strict validation; corrected private exact-v1 is RUNNING on yasharkhiabanian with real two-T4 CUDA probe and technical fixture activity. Primary DATA not yet verified. W0 feedback complete: all402files and1440paths independently reviewed, J4.775% below retained reference but bias worsened. The gain point adds zero raw choices versus archived nominal; no R3 promotion. Both tasks remain unaccepted.'
    actions=[
        'Monitor only K3 t11-cowdog24p-7186ccf48ed9 exact-v1 through PID24528. No duplicate submission or watcher; preserve all published files and fresh telemetry.',
        'Existing finalizer PID15864/session6708 collects once after COMPLETE and full backup. Independently audit all540paths/arm, original frozen reference streams, raw choices and five guards before any promotion.',
        'Retain the first K3 technical failure and both metadata diagnostics. The correction carries registered float coefficients verbatim; it changes no model value or acceptance guard.',
        'W0 feedback is scientifically unqualified. Its small Cow/Pear gain adds no raw choices over archived nominal NMDA. Do not retry it unchanged or call the4.775% retained-reference reduction a novel weight improvement.',
        'Use measured conditional input/native sensitivities to preregister one genuinely new W0 repair only after checking exact frozen-head/4000-neuron/500ms cached scope. No broad or unchanged grid.',
        'Keep original HH limits, all540/720stimuli, allfilteredrows, true pairedR3, final singleidentity/R10, zeroDATA controls and postlockC1 requirements. Project active and not achieved.'
    ]
    for name in ['FILTERED_NATIVE_CONTINUATION_20261118.json','FILTERED_NATIVE_WANG_EXECUTION_20261118.json']:
        path=R/'research'/name;state=read(path)
        state['previous_stage_before_portable_CowDog']=dict(stage=state.get('current_stage'),
            active_controllers=state.get('active_controllers'),remote_running_jobs=state.get('remote_running_jobs'))
        state.update(updated_at=now,stage=stage,current_stage=stage,next_actions=actions,
            project_active=True,accepted=False,current_K3_CowDog_execution=pin(k3path),
            current_W0_feedback_result=pin(w0path),local_portal=pin(portalpath),
            remote_running_jobs=[dict(ref=k3['ref'],version=1,status=watch['task_status'],deployment=k3['deployment'])],
            current_remote_jobs=[dict(ref=k3['ref'],version=1,status=watch['task_status']),
                dict(ref=w0['ref'],version=1,status='COMPLETE',review=pin(w0path))],
            active_controllers=[k3['observer'],k3['finalizer']])
        state.setdefault('terminal_controllers',[]).extend([
            dict(pid=26152,session=50685,role='W0_unique_backup',terminal=True),
            dict(pid=25224,session=57846,role='W0_collector',terminal=True),
            dict(pid=13592,session=58932,role='W0_independent_review',terminal=True),
            dict(pid=2056,session=30850,role='K3_first_failed_run_backup',terminal=True),
            dict(pid=23596,role='K3_first_failed_run_finalizer',terminal=True)])
        save(path,state,False)
    log=R/'research/FILTERED_NATIVE_WANG_CHANGELOG_20261118.txt'
    with log.open('a',encoding='utf8',newline='\n') as stream:
        stream.write('\n2026-11-19: W0 NMDA/shared-strength actual R1 independently replayed:402files,1440DATApaths,4190.287608941002 native device-seconds. J1.5014816763370222->1.4297848041214276; accuracyMAE9.2161775->8.7760982pp; maxbias6.1395223->6.55618899pp. Biasguard fails; noR3. Compared all720actualR0paths to cached nominal:zero winner/tie/timeout changes,599latencies and606gaps differ. The retained-reference cost reduction is not a novel class-strength benefit.\n')
        stream.write('K3 Cow/Dog independent shared-gain direction registered with same frozen halfhead/tauE24. First native attempt stopped beforeDATA:Linux NumPy exp differed by1ULP. All5files preserved. Exact remote diagnostic established cause; new namespace carries original registered bits verbatim and retains strict checks.23contracttests and full local source review pass; actual Kaggle strict-validator metadata diagnostic passes. Corrective exact-v1 t11-cowdog24p-7186ccf48ed9 isRUNNING with real dualT4probe and fixture activity; primaryDATApending. One watcher and one postprocessor only.\n')
        stream.write('User-requested retest confirmed actualGPUaccess, not merely assignedhardware. Portal06 now includes correctedK3 and independently reviewedW0; no extraAPIpolls. Reports/code/negative attempts/cost ancestry preserved in native_feedback_results_20261119_02. No objective, target, SNN, physical coefficients or acceptance relaxation. Goalactive/unachieved.\n')
    attrs=R/'.gitattributes'
    with attrs.open('ab') as stream:
        stream.write(b'\n# Preserve source and registered float-contract bytes of the corrective native run.\n')
        for pattern in ['tools/*shared_half_cowdog24*.py','tools/registered_cowdog24_gain_contract.py',
                        'research/K3_COW_DOG*.json','research/W0_NATIVE_FEEDBACK_RESULT_20261119.json',
                        'research/reviews/native_feedback_results_20261119_02/**',
                        'research/reproducibility_helpers/native_feedback_results_20261119_02/**']:
            stream.write((pattern+' -text whitespace=blank-at-eol,blank-at-eof,space-before-tab,cr-at-eol\n').encode())
    print(json.dumps(dict(status='authority_updated_goal_active',W0_unique_choices_added=0,
        current_K3_ref=k3['ref'],archive=str(REV))))


if __name__=='__main__':
    main()
