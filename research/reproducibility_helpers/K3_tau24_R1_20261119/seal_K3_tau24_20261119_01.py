"""Seal actual native results, repairs, costs and the single next hypothesis."""
import hashlib,json,math,re
from pathlib import Path
from datetime import datetime,timezone
B=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
O=B/'output/filtered_wang_fit_20261118_01';I=B/'output/filtered_wang_fit_20261118_01_independent'
P=Path(__file__).resolve().parent
R=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
D=B/'work/K3_half_tau24_R1_01/arminarabi/t11-half-time-3506f7696cec/deployment.json'

def pin(p):
    p=Path(p).resolve();d=p.read_bytes();return dict(path=str(p),sha256=hashlib.sha256(d).hexdigest(),bytes=len(d))
def read(p):return json.loads(Path(p).read_bytes())
def put(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf8',newline='\n') as f:json.dump(v,f,indent=2,ensure_ascii=False);f.write('\n')
    return pin(p)
def main():
    now=datetime.now(timezone.utc).isoformat();reviewpath=O/'K3_half_tau24_independent_review_02/report.json';review=read(reviewpath)
    assert review['status']=='passed' and review['files_rehashed']==358 and not review['both_dual_reference_R1_point_screens_passed']
    localpath=O/'K3_half_tau24_change_localization_01/report.json';local=read(localpath)
    figures=O/'K3_half_tau24_figures_01/manifest.json';fig=read(figures)
    helpers=R/'research/reproducibility_helpers/K3_tau24_R1_20261119';reports=R/'research/reviews/K3_tau24_R1_20261119'
    assert not helpers.exists() and not reports.exists();helpers.mkdir(parents=True);reports.mkdir(parents=True)
    manifest=[]
    def copy(source,destination):
        source=Path(source);data=source.read_bytes();assert len(data)<1_000_000 and re.search(rb'\x4bGAT_[0-9a-fA-F]{24,}',data) is None
        destination.parent.mkdir(parents=True,exist_ok=True)
        with destination.open('xb') as f:f.write(data)
        assert source.read_bytes()==destination.read_bytes()
        manifest.append(dict(original=pin(source),git_path=destination.relative_to(R).as_posix()))
    for source in sorted(P.iterdir()):
        if source.is_file() and source.suffix in ('.py','.json','.log'):copy(source,helpers/source.name)
    for name in ('review_K3_half_timing_YPK_packet_01.py','K3_half_timing_YPK_packet_review_01.json',
        'collect_timing_attestation_recovery_02.py','run_timing_attestation_recovery_worker_02.py','K3_timing_attestation_recovery_registration_02.json',
        'review_actual_K3_half_tau24_R1_01.py','review_actual_K3_half_tau24_R1_02.py','test_review_actual_K3_half_tau24_R1_01.py','test_review_actual_K3_half_tau24_R1_02.py',
        'K3_half_tau24_independent_review_registration_01.json','K3_half_tau24_independent_review_registration_02.json',
        'localize_actual_K3_tau24_R1_01.py','K3_half_tau24_change_localization_registration_01.json','plot_reviewed_K3_tau24_R1_01.py','serve_reviewed_native_portal_03.py'):
        copy(I/name,helpers/name)
    items=[reviewpath,localpath,figures,O/'YPK_after_pause_readiness_01.json',O/'K3_timing_prior_exact_status_at_resume_01.json',
        D.with_name('official_runtime_attestation_02.json'),O/'K3_half_tau24_observer_01/controller.json',O/'K3_half_tau24_observer_01/controller_before_queue_aware_recovery_03.json',
        O/'K3_half_tau24_finalizer_01/runtime.json',O/'K3_half_tau24_finalizer_01/collect.log',
        O/'K3_half_tau24_collector_recovery_02/report.json',O/'K3_half_tau24_collector_recovery_02/native_review_01/verified_bank.json',
        O/'K3_half_tau24_collector_recovery_02/native_review_01/timing_collector_scope.json',O/'K3_half_tau24_collector_recovery_02/native_review_01/cost_ledger.json',
        O/'K3_half_tau24_collector_recovery_02_operational_01/runtime.json',
        O/'K3_half_tau24_independent_review_01_operational_01/runtime.json',O/'K3_half_tau24_independent_review_01_operational_01/readonly_diagnostic.log',
        O/'K3_half_tau24_independent_review_02_operational_01/runtime.json',O/'K3_half_tau24_change_localization_01_operational_01/runtime.json',
        O/'K3_half_tau24_YPK_dispatch_01/runtime.json',O/'K3_half_tau24_YPK_dispatch_01/runtime_before_user_pause_01.json',
        O/'local_observer_portal_configuration_07.json',O/'portal_baseline_timing_migration_06.json']
    for n,source in enumerate(items,1):copy(source,reports/(f'{n:02d}_'+source.parent.name+'_'+source.name))
    cost=dict(schema='actual_tau24_stage_cost_index_v1',recorded_at=now,native_device_seconds=review['native_device_seconds'],native_cost=review['cost_ledger'],
        authoritative_billed_wall_seconds=None,
        measured_CPU_intervals=[dict(scope='collector recovery with full raw gates',seconds=read(O/'K3_half_tau24_collector_recovery_02/report.json')['process_CPU_seconds'],source=pin(O/'K3_half_tau24_collector_recovery_02/report.json')),
            dict(scope='independent raw/scalar/human/physical replay',seconds=review['process_CPU_seconds'],source=pin(reviewpath)),
            dict(scope='new actual changed-response localization',seconds=local['process_CPU_seconds'],source=pin(localpath)),
            dict(scope='diagnostic figure rendering',seconds=fig['process_CPU_seconds'],source=pin(figures)),
            dict(scope='unsubmitted YPK packet preparation',seconds=read(P/'YPK_hedge_preparation_receipt_01.json')['process_CPU_seconds'],source=pin(P/'YPK_hedge_preparation_receipt_01.json')),
            dict(scope='unsubmitted YPK independent packet review',seconds=read(I/'K3_half_timing_YPK_packet_review_01.json')['process_CPU_seconds'],source=pin(I/'K3_half_timing_YPK_packet_review_01.json'))],
        failed_intake_process_CPU_seconds=None,failed_intake_policy='Preserved full runtime/log records; unmeasured CPU never assigned zero',
        prior_costs_retained=True,prior_K3_half_R3_cost_ledger=read(O/'K3_half_tau24_collector_recovery_02/native_review_01/timing_collector_scope.json')['parent_R3_costs_retained'],
        previous_W0_cost_index=read(R/'research/W0_POST_BOTTLENECK_GP_RESULT_20261118.json')['charged_costs'],new_GPU_submissions_in_this_resumption=0)
    costpin=put(reports/'measured_cost_index.json',cost)
    manifestpin=put(reports/'preservation_manifest.json',dict(schema='exact_byte_tau24_stage_preservation_v1',created_at=now,files=manifest,
        unique_large_payloads='All358 native files, tensors, checkpoints and exact inventory remain preserved locally; no raw human rows or notebook data copied to Git',costs=costpin))
    result=dict(schema='K3_tau24_actual_native_result_seal_v1',recorded_at=now,independent_review=pin(reviewpath),native_bank=review['verified_bank'],
        ref='arminarabi/t11-half-time-3506f7696cec',version=1,status='COMPLETE_preserved_independently_reviewed',files=358,bytes=review['inventory_bytes'],
        DATA_paths=1080,DATA_batches=54,nominal_controls=4,actual_repeats=[0],
        reference=review['reference'],candidate=review['candidate'],J_reduction_percent=review['reduction_J_percent'],comparisons=review['comparisons'],
        failed_working_reference_guards=['choice_jsd','max_response_bias','tie_fraction','timeout_fraction'],HH_pass=False,
        exact_archived_reference_raw_array_replay=review['independent_reference_array_comparison'],
        all_target_CPU_CUDA_and_saved_isolation_cases_replayed=True,localization=pin(localpath),figures=pin(figures),
        repairs='Old attestation lacked enable_tpu; fresh exact official sidecar supplied false with unchanged strict gate. Separate reviewer slot-API intake failed before data replay and was fixed in immutable02; all failures/logs/sources retained.',
        qualitative_finding='Dog underselection improves, but Horse underselection worsens and Cow remains overselected. Uniform tau slowing is insufficient. No qualified promotion or blind R3.',
        YPK_previous_hedge_not_submitted=True,YPK_reason='Prior exact run found COMPLETE at resumption, making the same-seed extra run unnecessary; prepared packet and pause history preserved.',
        native_cost=costpin,preservation=manifestpin,accepted=False,final_identity_locked=False,Goal_achieved=False)
    resultpin=put(R/'research/K3_TAU24_R1_REVIEW_20261119.json',result)
    b=local['signed_class_response_bias']['candidate'];center=sum(b)/3;direction=[center-x for x in b];scale=.02/max(map(abs,direction))
    delta=[x*scale for x in direction];old=[0.,.05,-.05];new=[a+d for a,d in zip(old,delta)]
    assert abs(sum(new))<1e-12 and max(map(abs,delta))<=.020000000000001
    proposed=dict(schema='prospective_single_K3_shared_class_gain_correction_after_tau24_v1',recorded_at=now,
        status='registered_hypothesis_requires_truthful_adapter_and_native_preflight_NOT_SUBMITTED',authority=str(R/'research/FILTERED_NATIVE_MODEL_SCOPE_AUTHORIZATION_20261118.json'),
        trigger=resultpin,localization=pin(localpath),classes=['cow','dog','horse'],reference_log_gains=old,candidate_log_gains=new,delta_log_gains=delta,
        method='One fixed infinity-norm trust radius0.02; delta_u=0.02*(-signed_native_minus_human_bias+mean_bias)/max_abs(centered_bias). Sum delta_u=0. No amplitude grid.',
        method_is_cost_informed_feedback_not_native_Jacobian_or_Bayesian_optimum=True,
        expected_direction='Reduce Cow drive, restore some Horse drive, largely preserve Dog. Entire class vector shared across all540images/noises/bins.',
        physiological_parameters_both_roles=review['physical_parameters_by_role']['candidate'],
        frozen_half_head_and_RFF=True,static_clean_TRAIN_q95_unchanged=True,confidence_outside_cost=True,
        physical_interface='Apply declared per-role shared class multipliers exp(u) exactly once after frozen nonnegative half-head evidence/contrast. No per-image or noise normalization, class probabilities or added zero-input spikes.',
        input_scope='This changes effective shared class strengths. Do not call candidate input weights or mapping unchanged; preserve base head plus exact intervention separately.',
        preferred_owner='yasharkhiabanian',new_unique_ref_required=True,old_same_tau24_test_packet_retired_unsubmitted=True,
        preflight_requirements=['New immutable role-specific class-gain contract and identities. Do not trick the old tau20/24-only validator or forge a qualified head lock.',
            'Exact replay of existing tau24/old-u reference all13population/input/readout arrays; old technical anchors untouched.',
            'Full3000neurons,20independentcircuits/device,twoT4,dt.1msEulerfloat64,validatedNMDA/delay/refractory; actual target CPU/CUDA/cross-device/nominal controls.',
            'Fresh own-account private input readback/quota/new-ref absence, all-active-output storage forecast and complete backups before admission. No raw humans/newtargets/credentials uploaded.'],
        measurement=dict(images=540,actual_repeats=[0],masterseed=2026110201,roles=['tau24_original_strength','tau24_corrected_strength']),
        objective='Unchanged max(accuracy_MAE/.08143798657944765,meanDT_MAE_s/.156621185006139), equal15conditions, DT=L+.59814051609296.',
        required_comparisons=['Matched tau24 old strengths','Frozen same-half-head tau20 old strengths','Original neutral reference repeat0'],
        promotion='All original five guards and cost comparison remain. R3 mandatory for a qualified/ambiguous promising point; no finality from R1 and no repeating an unchanged negative.',
        parent_head_unqualified_status_retained=True,predicted_native_improvement=None,accepted=False,remote_submissions=0)
    proposalpin=put(R/'research/K3_TAU24_SHARED_GAIN_PROPOSAL_20261119.json',proposed)
    for name in ('FILTERED_NATIVE_CONTINUATION_20261118.json','FILTERED_NATIVE_WANG_EXECUTION_20261118.json'):
        p=R/'research'/name;record=read(p)
        with (reports/(name+'.before_tau24_seal.json')).open('xb') as f:f.write(p.read_bytes())
        record['current_stage_before_tau24_result']=record.get('current_stage')
        record.update(updated_at=now,project_active=True,accepted=False,
            current_stage='K3 tau20/24 full540pairedR1 independently reviewed: J-7.93%, accuracyMAE10.6647->9.8189pp but JSD/bias/ties/timeouts worse; not promoted. Existing queued run completed, YPK hedge not sent. Both tasks still unaccepted.',
            current_K3_tau24_result=resultpin,K3_next_shared_strength_hypothesis=proposalpin,
            current_remote_jobs=[dict(ref=result['ref'],version=1,status='COMPLETE',review=resultpin)],remote_running_jobs=[],active_controllers=[],
            local_portal=dict(url='http://127.0.0.1:8766/?view=live',pid=15184,session=96031,source=pin(I/'serve_reviewed_native_portal_03.py'),additional_API_polls=0),
            next_actions=['Implement and independently validate one truthful K3 tau24 shared-class-strength correction adapter from the new registered feedback proposal. Actual native full-image costs/guards select it, not the proposed sign.',
                'W0 GP plateau3 and latest0gain/bias failure remain closed; prepare one distinct conserved Cup/Pear evidence-transfer diagnostic using already frozen direction, exact total/pair mass and zero/causal controls before considering a native point. No new feature/ridge/amplitude grid.',
                'Use new exact owner requests only after quota/source/storage checks. No retry of unmodified tau24 or same-seed YPK duplicate of the already completed test.',
                'Lock no final identity until original separate accuracy/DT HH and five choice guards, paired R3, full actualR10/zero-DATA and postlock C1 are met. All past charges/negative outputs retained.'])
        record.setdefault('terminal_controllers',[]).extend([dict(pid=22896,session=7334,exit_code=0,scope='Full358-file exact backup complete'),dict(pid=22164,session=95777,exit_code=1,scope='Preserved receipt-field collector intake failure; recovery02 completed without GPU rerun'),dict(session=67533,exit_code=0,scope='Read-only collector recovery02 complete'),dict(session=44120,exit_code=0,scope='Independent full raw/scalar review02 complete')])
        tmp=p.with_name(p.name+'.tau24.pending');put(tmp,record);tmp.replace(p)
    log=R/'research/FILTERED_NATIVE_WANG_CHANGELOG_20261118.txt'
    with log.open('a',encoding='utf8',newline='\n') as f:
        f.write(f'\n{now} | Resumed by user. Fresh YPK read-only probe passed,105518.934sGPU remaining/0reserved. Outgoing hedge had been stopped before submission during userpause. Exact old armin timing run nowCOMPLETE: no redundant YPK GPU submission. All358files31,883,185B preserved/rehashed,1080DATApaths54DATA+4controls.\n')
        f.write(f'{now} | Originalcollector failed on absent enable_tpu field in saved attestation (localmetadata alreadyfalse). Fresh exact official source/T4/GPUtrue/TPUfalse sidecar added; oldreceipt/deployment/worker unchanged. Immutable collector recovery changed only attestation filename(ASTchecked), full nativegates pass. Independentreview01 failed on wrong sharedslot API before data replay; immutable02 plus9tests passed full raw/human/scalar review and351array comparisons49,462,569elements. No GPU/model refit/retry.\n')
        f.write(f'{now} | ActualtauE20->24 R1: J1.309544963->1.205693778(-7.930326%),accuracyMAE10.66467->9.81893pp,DT43.0649->42.8726ms. JSD.0316351->.0335839,bias3.3916->5.0517pp,ties7->8/540,timeouts1->4/540. Four guards/HHaccuracyfail; notpromoted or finalR10. Actual2570.55913142device-s excludescompile/replay; billedwallunknown; allpriorcosts retained.\n')
        f.write(f'{now} | Changed71outcomes: image-humanagreement31better/36worse/4same. Dog underselection -3.3916->-.4286pp; Horse -.9776->-5.0517pp; Cowover2.8877->3.2581pp. Pairedtauintervention establishes this effect, not sole latency mediation. One bounded shared-log-gain correction(radius.02,zero-sum)registered prospective, NOTsubmitted; no claim nativegradient/BOoptimum. Pooled/perclass rawaccuracy+DTfigures human20personSEM only; noR1neuralSEM, visualQApassed. Portal03 PID15184/session96031 actual54/54review and failedguards verified overHTTP, zeroAPI polling; firstlaunch lacked PYTHONPATH, corrected before serving/no sciencechange. Goalactive/unachieved.\n')
    attrs=R/'.gitattributes'
    lines=[f'research/{name} -text whitespace=blank-at-eol,blank-at-eof,space-before-tab,cr-at-eol' for name in ('K3_TAU24_R1_REVIEW_20261119.json','K3_TAU24_SHARED_GAIN_PROPOSAL_20261119.json','reviews/K3_tau24_R1_20261119/**','reproducibility_helpers/K3_tau24_R1_20261119/**')]
    text=attrs.read_text(encoding='utf8')
    with attrs.open('a',encoding='utf8',newline='\n') as f:
        f.write('\n# Reviewed native tau24 result and its immutable continuation.\n')
        for line in lines:
            if line not in text:f.write(line+'\n')
    print(json.dumps(dict(sealed=resultpin,next_proposal=proposalpin,exact_files=len(manifest),new_GPU_submissions=0,Goal_active=True)))
if __name__=='__main__':main()
