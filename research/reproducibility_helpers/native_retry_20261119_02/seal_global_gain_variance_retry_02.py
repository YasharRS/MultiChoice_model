"""Preserve new native preparations, the demonstrated failure, and live bindings."""
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import re

B=Path(r'C:\Users\YRS\Documents\ChatGPT\Multi alternative decision making project')
R=Path(r'C:\Users\YRS\Documents\ChatGPT\Multi Alternative Decision-Making\Multichoice_goal38_restart')
O=B/'output/filtered_wang_fit_20261118_01'
I=B/'output/filtered_wang_fit_20261118_01_independent'
P=B/'work/K3_global_gain_01'
W=B/'work/W0_sensory_variance_fix_01'
V=R/'research/reviews/native_retry_20261119_02'
H=R/'research/reproducibility_helpers/native_retry_20261119_02'
NOW=datetime.now(timezone.utc).isoformat()
copies=[]


def read(p):return json.loads(Path(p).read_bytes())


def pin(p):
    p=Path(p).resolve();raw=p.read_bytes()
    return dict(path=str(p),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))


def write(p,data):
    p.parent.mkdir(parents=True,exist_ok=True)
    temporary=p.with_name(p.name+'.seal-pending')
    with temporary.open('w',encoding='utf8',newline='\n') as stream:
        json.dump(data,stream,indent=2,allow_nan=False,ensure_ascii=False);stream.write('\n')
    os.replace(temporary,p)


def copy(source,target):
    source=Path(source).resolve();target=Path(target).resolve()
    assert target.is_relative_to(R/'research') and not target.exists()
    raw=source.read_bytes();assert not re.search(rb'KGAT_[A-Za-z0-9]{16,}',raw)
    target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(raw)
    assert pin(source)['sha256']==pin(target)['sha256']
    copies.append(dict(source=pin(source),archive=pin(target)))


def runtime_snapshot(d):
    logs=list(d.parent.rglob('live-log.json'));assert len(logs)==1
    value=read(logs[0]);events=value['events']
    def last(prefix):
        found=[x['data'][len(prefix):] for x in events if x['data'].startswith(prefix)]
        return json.loads(found[-1]) if found else None
    return dict(deployment=pin(d),official_attestation=pin(d.with_name('official_start_attestation.json')),
        watch=read(d.with_name('watch.json')),log=pin(logs[0]),log_captured_at=value['captured_at'],
        CUDA_probe=next((x['data'] for x in events if x['data'].startswith('CUDA_TOOLCHAIN_PROBE_OK ')),None),
        progress=last('WANG_PROGRESS '),GPU=last('VISION_GPU '),accepted=False)


def main():
    assert not V.exists() and not H.exists()
    for folder,label in ((P,'K3_preparation'),(W,'W0_corrective_preparation')):
        for source in sorted(folder.iterdir()):
            if source.is_file() and source.suffix in ('.py','.json','.log'):
                copy(source,H/label/source.name)
    names=('audit_K3_global_gain_scope_01.py','review_K3_global_gain_packet_01.py',
        'review_native_parameter_gates_01.py','review_native_parameter_gates_02.py','review_native_parameter_gates_03.py',
        'review_actual_K3_global_gain_R1_01.py','review_actual_K3_global_gain_R1_02.py',
        'review_W0_sensory_variance_fixed_packet_01.py','review_actual_W0_sensory_variance_fixed_R1_01.py')
    for name in names:copy(I/name,H/'independent'/name)
    copy(__file__,H/Path(__file__).name)
    copy(I/'seal_global_gain_variance_retry_01.py',H/'failed_seal_source_01.py')
    prefixes=('K3_global_gain_','native_parameter_gate_review_','W0_sensory_variance_fix_',
        'W0_sensory_variance_fixed_','W0_sensory_variance_failure_')
    old_terminal=('W0_sensory_variance_observer_01','W0_sensory_variance_finalizer_01',
        'W0_sensory_variance_independent_controller_01')
    for folder in sorted(O.iterdir()):
        if not folder.is_dir() or not(folder.name.startswith(prefixes) or folder.name in old_terminal):continue
        for source in sorted(folder.rglob('*')):
            if source.is_file() and source.suffix in ('.json','.log','.txt'):
                assert source.stat().st_size<4*2**20
                copy(source,V/'outputs'/(hashlib.sha256(source.relative_to(O).as_posix().encode()).hexdigest()[:12]+'_'+source.name))
    for name in ('K3_global_gain_expected_request_01.json','K3_global_gain_finalization_plan_01.json',
        'W0_sensory_variance_fixed_finalization_plan_01.json'):
        copy(O/name,V/name)
    kd=Path(read(P/'preparation_receipt_01.json')['result']['deployment']['path'])
    wd=Path(read(W/'preparation_receipt_01.json')['result']['deployment']['path'])
    for d,label in ((kd,'K3_submitted'),(wd,'W0_corrective_submitted')):
        for name in ('deployment.json','official_start_attestation.json','fresh_feedback_admission_01.json',
                     'local_preparation.json','kernel-metadata.json','remote_preflight.json'):
            copy(d.with_name(name),V/label/name)
    failure=read(O/'W0_sensory_variance_observer_01/terminal_inventory.json')
    copy(failure['log_backup']['local_path'],V/'W0_failed_published_kernel.log')
    snapshots={'3class':runtime_snapshot(kd),'4class':runtime_snapshot(wd)}
    write(V/'runtime_evidence_01.json',dict(recorded_at=NOW,jobs=snapshots,
        actual_local_controller_commands_revalidated=True,new_remote_observation_calls=0,accepted=False))
    controllers=[]
    for prefix,sessions in [('K3_global_gain',(83642,76294,47646)),
                            ('W0_sensory_variance_fixed',(76080,32113,73518))]:
        for suffix,session,role in zip(('observer_01/controller.json','finalizer_01/runtime.json','independent_controller_01/runtime.json'),
                sessions,('exact_v1_backup','terminal_raw_collector','independent_full_review')):
            statepath=O/(prefix+'_'+suffix);state=read(statepath)
            controllers.append(dict(pid=state['pid'],session=session,role=role,state=str(statepath),task='3class' if prefix.startswith('K3') else '4class'))
    failure_record=dict(schema='independent_W0_sensory_variance_technical_failure_v1',recorded_at=NOW,
        ref=failure['ref'],version=1,status='ERROR',all_published_files_preserved=282,
        preserved_bytes=failure['available_bytes'],inventory=pin(O/'W0_sensory_variance_observer_01/terminal_inventory.json'),
        independent_failure_review=pin(O/'native_parameter_gate_review_03/report.json'),
        cost_ledger=pin(O/'W0_sensory_variance_failure_01/cost_ledger.json'),
        cause='The staged executor and lower worker kept sensory_event_scale fixed at1; the registered1.5 scientific candidate was rejected before any candidate DATA.',
        reference_DATA_batches=36,candidate_DATA_batches=0,full_pair_cost_available=False,
        scientific_negative_or_positive_result_assigned=False,accepted=False)
    write(R/'research/W0_SENSORY_VARIANCE_FAILURE_20261119.json',failure_record)
    for task,name,d,study,review,stage in [
        ('3class','K3_GLOBAL_SENSORY_GAIN_EXECUTION_20261119.json',kd,P/'study_registration_01.json',
            O/'K3_global_gain_packet_review_01/report.json','One new half-dose global DATA-gain control, same frozen half-head/class ratios/tauE24.'),
        ('4class','W0_SENSORY_VARIANCE_RETRY_EXECUTION_20261119.json',wd,W/'study_registration_01.json',
            O/'W0_sensory_variance_fixed_packet_review_01/report.json','Identical registered beta1.5 scientific point; both parameter-admission layers repaired in a fresh immutable executor.')]:
        write(R/'research'/name,dict(schema='one_exact_native_model_execution_v1',recorded_at=NOW,task=task,
            ref=read(d)['job']['kernel_slug'],version=1,status=snapshots[task]['watch']['status'],
            study=pin(study),deployment=pin(d),independent_complete_packet_review=pin(review),
            official_attestation=pin(d.with_name('official_start_attestation.json')),
            runtime_evidence=pin(V/'runtime_evidence_01.json'),scope=stage,
            actual_candidate_behavioral_cost_available=False,controllers=[x for x in controllers if x['task']==task],
            all_prior_costs_retained=True,max_single_thread_numerical_workers=2,
            accepted=False,final_identity_locked=False,source_files_immutable_while_live=True))
    oldpath=R/'research/W0_SENSORY_VARIANCE_NATIVE_EXECUTION_20261119.json'
    copy(oldpath,V/'previous_W0_sensory_variance_execution.json')
    old=read(oldpath);old.update(status='ERROR_all_published_outputs_preserved',
        terminal_failure_review=pin(R/'research/W0_SENSORY_VARIANCE_FAILURE_20261119.json'),
        corrected_execution=pin(R/'research/W0_SENSORY_VARIANCE_RETRY_EXECUTION_20261119.json'),
        controllers_terminal=True,accepted=False)
    write(oldpath,old)

    # The existing local UI intentionally hot-reloads configuration, with zero API polling.
    config=O/'local_observer_portal_configuration_09.json';copy(config,V/'previous_portal_configuration_09.json')
    cfg=read(config)
    for d in (kd,wd):
        ref=read(d)['job']['kernel_slug'];assert not any(x['ref']==ref for x in cfg['jobs'])
        cfg['jobs'].append(dict(ref=ref,version=1,deployment=pin(d)))
    write(config,cfg)
    portal=R/'research/FILTERED_NATIVE_PORTAL_FEEDBACK_20261119.json';copy(portal,V/'previous_portal_registry.json')
    pd=read(portal);pd.update(recorded_at=NOW,configuration=pin(config),
        new_jobs_hot_reload=True,extra_remote_polls=0,live_executions=[
            pin(R/'research/K3_GLOBAL_SENSORY_GAIN_EXECUTION_20261119.json'),
            pin(R/'research/W0_SENSORY_VARIANCE_RETRY_EXECUTION_20261119.json')],
        current_W0_failure=pin(R/'research/W0_SENSORY_VARIANCE_FAILURE_20261119.json'))
    write(portal,pd)
    jobs=[dict(ref=read(d)['job']['kernel_slug'],version=1,status=snapshots[t]['watch']['status'],deployment=pin(d))
        for t,d in (('3class',kd),('4class',wd))]
    stage=('K3 global DATA gain.5 versus1 and the technically corrected identical W0 sensory variance1.5 point are exact private-v1 RUNNING. '
        'Actual CUDA12.8.93 two-T4 probes captured; fresh technical gates/main DATA status must be read from timestamped logs. '
        'Old W0 variance failed at the parameter-admission gate before candidate DATA; all282 files independently rehashed,2096.005115399 device-s retained. Neither task accepted.')
    actions=[
        'Follow only the six existing unique backup/collector/reviewer controllers for these two exact jobs; never duplicate submissions or edit bound sources.',
        'On terminal state preserve every file. On COMPLETE run the already registered original raw collection and independent full reference/human/scalar review once. Candidate control ineligibility is a scientific/model eligibility failure, not automatically another technical retry.',
        'Feed measured raw-circuit costs/guards into the compatible task/model history. A global-dose intervention or variance point is not an accepted optimum or a new qualified head merely because it ran.',
        'Promote useful candidates only with unchanged separate HH accuracy/DT limits and all five guards, then real matched R3, one locked identity/task, actual all-image R10, zero-DATA controls and post-lock C1 confidence.',
        'Use actual responses of these two targeted tests to choose the next single failure-directed shared-input/timing/intrinsic change; do not repeat the two rejected static class-strength directions or launch broad unchanged grids.'
    ]
    for filename in ('FILTERED_NATIVE_CONTINUATION_20261118.json','FILTERED_NATIVE_WANG_EXECUTION_20261118.json'):
        path=R/'research'/filename;copy(path,V/('previous_'+filename));doc=read(path)
        doc['previous_stage_before_global_gain_and_variance_retry']=doc.get('current_stage')
        for previous in doc.get('active_controllers',[]):
            doc.setdefault('terminal_controllers',[]).append(dict(previous,terminal=True,
                outcome='W0 original variance ERROR before candidate; full282-file terminal backup. Collector/reviewer stopped without a false full-bank score.'))
        doc.update(updated_at=NOW,stage=stage,current_stage=stage,accepted=False,project_active=True,
            active_controllers=controllers,remote_running_jobs=jobs,current_remote_jobs=jobs,
            next_actions=actions,next_priorities=actions,local_portal=pin(portal),
            current_K3_global_gain_execution=pin(R/'research/K3_GLOBAL_SENSORY_GAIN_EXECUTION_20261119.json'),
            current_W0_variance_failure=pin(R/'research/W0_SENSORY_VARIANCE_FAILURE_20261119.json'),
            current_W0_variance_retry=pin(R/'research/W0_SENSORY_VARIANCE_RETRY_EXECUTION_20261119.json'))
        write(path,doc)
    changelog=R/'research/FILTERED_NATIVE_WANG_CHANGELOG_20261118.txt';copy(changelog,V/'previous_changelog.txt')
    entry=(f'\n{NOW} | Bounded K3 exact-head/3000/500ms cached metadata audit found13contexts, only baseline globalgain16; '
        'this is not an exhaustive no-prior-gain claim. New registered global DATA multiplier.5 on current half-head/tauE24, '
        'all class ratios/intrinsics/clock/DT offset unchanged; expected sensory dose and natural variance both halve. '
        'Integer-bin preserve-dose ratios mean this is not exact binwise original Hz. Full540/arm R1, no probabilities/observer fit. '
        '10contracttests, fullnotebook/source/rate review and actual uploaded-stage checker pass. Local test path/schema/receipt intake failures retained, no extra GPU attempts. '
        'Private exact-v1 t11-globalgain-0ae1e35a2d17 submitted once on YPK; unique backup/collector/independent reviewer live;9 reviewer tests passed.\n'
        f'{NOW} | Old W0 variance reference finished36batches but registered beta1.5 failed old fixed-parameter guard before candidate DATA. '
        'All282files/26,482,662B independently rehashed; actual2096.005115399 DATA+control device-s retained, compile/fixtures/billedwall separate. '
        'Exact uploaded guard AST locally reproduces failure; no scientific candidate score assigned. New immutable corrective executor admits '
        'only original pair at both staged and worker checks, retaining every other bound/derived value and the original simulated physical dictionary. '
        '5stage+4worker tests pass; complete independent notebook/rate/guard/source review passes. '
        'Fresh private-v1 w0-sensory-varfix-fe47294e7cb8 submitted once, same scientific request, fresh72batches/no cross-source cache; '
        '12independent-review regression tests pass. Original failure and allcost ancestry kept; no guarantee of improvement or finalfit.\n'
        f'{NOW} | Both live jobs retain actual distinct-T4 CUDA probes, unique backup/terminal-collection/full-independent-review paths, '
        'max2singlethread numerical slots, raw humans local. Portal configuration hot-reloaded with both exact jobs and terminal old error; zero extra API polls. '
        'Goal active/unachieved, all original R3/R10/zeroDATA/C1 requirements remain.\n')
    with changelog.open('a',encoding='utf8',newline='\n') as stream:stream.write(entry)
    with (R/'.gitattributes').open('a',encoding='utf8',newline='\n') as stream:
        stream.write('\n# Preserve new global-gain and corrective runtime scientific bindings exactly.\n'
            'tools/*shared_half_globalgain*.py -text whitespace=blank-at-eol,blank-at-eof,space-before-tab,cr-at-eol\n'
            'research/K3_GLOBAL_SENSORY_GAIN*.json -text\n'
            'research/W0_SENSORY_VARIANCE*.json -text\n'
            'research/reviews/native_retry_20261119_02/** -text whitespace=blank-at-eol,blank-at-eof,space-before-tab,cr-at-eol\n'
            'research/reproducibility_helpers/native_retry_20261119_02/** -text whitespace=blank-at-eol,blank-at-eof,space-before-tab,cr-at-eol\n')
    production=sorted((R/'tools').glob('*shared_half_globalgain*.py'))
    production += [R/'tools'/n for n in ('w0_sensory_variance_admission.py','w0_sensory_variance_runtime_fix.py',
        'w0_sensory_variance_fixed_hosted_entry.py','w0_sensory_variance_fixed_gpu.py',
        'watch_w0_sensory_variance_fixed.py','collect_w0_sensory_variance_fixed.py','finalize_w0_sensory_variance_fixed.py')]
    write(V/'preservation_manifest.json',dict(schema='new_native_stage_source_result_preservation_v1',created_at=NOW,
        copied_files=copies,bound_production_sources=[pin(x) for x in production],
        previous_preservation=pin(R/'research/reviews/cowdog_variance_20261119_01/preservation_manifest.json'),
        no_raw_human_or_neural_payload_uploaded_by_this_seal=True,all_unique_payloads_retained_locally=True,
        no_API=True,no_new_fits=True,no_new_native_run=True,accepted=False))
    print(json.dumps(dict(files_copied=len(copies),bytes_copied=sum(x['archive']['bytes'] for x in copies),
        manifest=pin(V/'preservation_manifest.json'),live_controllers=controllers)))


if __name__=='__main__':main()
