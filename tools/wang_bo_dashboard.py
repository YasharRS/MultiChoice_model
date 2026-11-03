"""Small current-stage indexes; avoid parsing the88MB historical continuation."""
from pathlib import Path
import hashlib,json,time

def read_small(path):
    try:
        p=Path(path)
        if p.stat().st_size>2*1024**2:return {}
        return json.loads(p.read_text(encoding='utf-8-sig'))
    except (OSError,ValueError,TypeError):return {}

def current(root):
    return read_small(Path(root)/'research/GOAL_EXECUTION_20261103_v29.json')


def _bound_small(spec):
    value=read_small(spec.get('path',''))
    if not value:return {}
    try:
        with Path(spec['path']).open('rb') as stream:
            return value if hashlib.file_digest(stream,'sha256').hexdigest()==spec.get('sha256') else {}
    except OSError:return {}


def observer_progress(root):
    """Read saved behavioral fitting state, never infer live processes."""
    state=current(root);config=state.get('ownTRAIN_observer_stage',{})
    rows=_observer_stage_progress(config)
    extra=state.get('simpler_temporal_observer_stage')
    if extra:rows.extend(_observer_stage_progress(extra))
    residual=state.get('native_residual_rank1_stage')
    if residual:rows.extend(_residual_stage_progress(residual))
    variance=state.get('background_variance_observer_stage')
    if variance:rows.extend(_observer_stage_progress(variance))
    pilot=state.get('single_native_pilot_observer_stage',{})
    result=_bound_small(pilot.get('result',{}));review=_bound_small(pilot.get('TRAIN_review',{}))
    if (result.get('status')=='TRAIN_calibration_locked' and review.get('status')=='verified'
            and review.get('producer_result')==pilot.get('result')):
        delta=review['candidate_minus_reference']
        rows.append(dict(task='4class',stage='Actual Wang GP / one source_0 TRAIN pilot',
            status='TRAIN_verified_not_held_evaluated',
            phase=f"Paired R3: choices unchanged; J delta {delta['total']:+.4f}; no full-model acceptance",
            outer_folds_total=1,outer_folds_complete=1,calibrations_total=2,calibrations_complete=2,
            reused_reference_maps=1,fit_complete=True,independent_review_verified=True,
            full_human_fit_acceptance_met=False,process_liveness_verified=False))
    physical=state.get('physical_native_critic_stage',{})
    if physical:rows.extend(_physical_critic_progress(physical))
    coupling=state.get('native_aware_coupling_stage',{})
    if coupling:rows.extend(_coupling_stage_progress(coupling))
    counter=state.get('bounded_coupling_counter_control',{})
    if counter:rows.extend(_bounded_counter_progress(counter))
    rows.extend(_bounded_native_observer_progress(state.get('current_bounded_native_review',{})))
    rows.extend(_time_scale_preparation_progress(state.get('bounded_time_scale_preparation',{})))
    rows.extend(_positive_counter_progress(state.get('qualified_positive_counter_review',{})))
    from tools.nmda_image_dashboard_status import verified_review,progress_rows
    proof=verified_review(root,state.get('run_id',''))
    if not proof:
        prior=_bound_small(state.get('current_NMDA_image_result',{}))
        if prior:proof=verified_review(root,prior.get('run_id',''))
    if proof:rows.extend(progress_rows(proof))
    from tools.nmda_full_TRAIN_dashboard_status import verified_review,progress_rows
    proof=verified_review(root,state.get('run_id',''))
    if proof:rows.extend(progress_rows(proof))
    anchor=_bound_small(state.get('current_full_TRAIN_reference_anchor',{}))
    if anchor.get('status')=='verified_reference_objective':
        raw=anchor['reference']['families']['M1']['raw']
        rows.append(dict(task='3class',stage='Full source0 TRAIN reference objective / not a new candidate',
            status='TRAIN_reference_calibration_verified',
            phase=f"420 images/R3: meanDT error {1000*raw['DT_mean_mae_s']:.1f}ms, meanRT {1000*raw['RT_mean_mae_s']:.1f}ms, C {raw['C_mean_mae']:.2f}/100; choices remain unaccepted",
            independent_review_verified=True,process_liveness_verified=False,fit_complete=True,
            full_context_coverage=False,full_human_fit_acceptance_met=False))
    mixed=_bound_small(state.get('current_class_mix_CPU_result',{}))
    verified=_bound_small(mixed.get('independent_TRAIN_review',{}))
    if verified.get('status')=='verified_CPU_proposal_only':
        native_mix=_bound_small(state.get('current_class_mix_native_result',{}))
        closed=native_mix.get('status')=='scientific_negative_independently_verified'
        phase=('CPU proxy gain did not transfer: actual native3choice guards failed; no new observers' if closed else 'CPU distribution closer but accuracy-pattern error worse; no native/time/confidence improvement established')
        rows.append(dict(task='4class',stage='Human-TRAIN12parameter class-mix CPU proposal',status='native_transfer_reviewed_negative' if closed else 'CPU_verified_mixed_diagnostics_native_pending',phase=phase,fit_complete=True,independent_review_verified=True,process_liveness_verified=False,full_context_coverage=False,full_human_fit_acceptance_met=False))
    return rows


def _positive_counter_progress(spec):
    proof=_bound_small(spec)
    report=_bound_small(proof.get('report',{}))
    if (proof.get('status')!='all12raw_controls_fail_at_least_one_original_guard'
            or report.get('status')!='independent_scalar_and_vector_replayed'
            or len(report.get('cases',[]))!=12 or report.get('raw_counter_models_passing_guards')!=0):return []
    return [dict(task='3class',stage='Qualified positive head / independent counter choice control',
        status='raw_choice_controls_reviewed_no_reporter_fit',
        phase='12 existing controls / 4860 reused counter paths: 0 pass all5 guards; bound128 improves JSD/accuracy but worsens bias/timeouts; no Wang-necessity claim',
        calibrations_total=0,calibrations_complete=0,fit_complete=False,
        independent_review_verified=True,full_human_fit_acceptance_met=False,
        process_liveness_verified=False,new_native_paths=0,new_counter_simulations=0)]


def _time_scale_preparation_progress(config):
    if config.get('status') not in (None,'CPU_preparation_verified_CUDA_pending'):return []
    proof=_bound_small(config.get('CPU_review',{}))
    if (proof.get('status')!='verified_saved_CPU_arrays_CUDA_pending'
            or len(proof.get('checked',[]))!=8
            or proof.get('CUDA_parity_verified') is not False):return []
    return [dict(task='3class',stage='Protected-fit refinement / Wang intrinsic time scales',
        status='CPU_preparation_verified_CUDA_pending',
        phase='8 saved full-neuron CPU cases reviewed; CUDA/native runs not submitted; preserved best unchanged',
        outer_folds_total=0,outer_folds_complete=0,calibrations_total=0,calibrations_complete=0,
        fit_complete=False,independent_review_verified=True,full_context_coverage=False,
        full_human_fit_acceptance_met=False,process_liveness_verified=False,new_native_paths=0)]


def _bounded_native_observer_progress(spec):
    seal=_bound_small(spec)
    proof=_bound_small(seal.get('observer_TRAIN_review',{}))
    if (proof.get('status')!='verified' or proof.get('ledger')!=seal.get('observer_ledger')
            or not proof.get('candidate_minus_reference')):return []
    delta=proof['candidate_minus_reference'];reference=next((v for v in proof.get('checked',[]) if v.get('arm')=='reference'),{})
    base=reference.get('families',{}).get('M1',{}).get('components',{}).get('total')
    if not base or base<=0:return []
    phase=(f"source_0 TRAIN pilot / J {100*delta['components']['total']/base:+.2f}%; "
        f"DT {1000*delta['raw']['DT_mean_mae_s']:+.2f}ms; RT {1000*delta['raw']['RT_mean_mae_s']:+.2f}ms; "
        f"C {delta['raw']['C_mean_mae']:+.2f}points; no best-model promotion")
    return [dict(task='3class',stage='Qualified bounded input link / matched actual-R3 M1 observers',
        status='TRAIN_verified_not_held_evaluated',phase=phase,outer_folds_total=1,outer_folds_complete=1,
        calibrations_total=2,calibrations_complete=2,fit_complete=True,independent_review_verified=True,
        full_context_coverage=False,full_human_fit_acceptance_met=False,process_liveness_verified=False)]


def _bounded_counter_progress(config):
    seal=_bound_small(config.get('review',{}))
    replay=_bound_small(seal.get('independent_scalar_replay',{}))
    if (seal.get('actual_counter_paths_replayed')!=14580 or replay.get('status')!='verified'
            or replay.get('actual_counter_paths_replayed')!=14580
            or replay.get('bank')!=seal.get('raw_counter_bank')):
        return []
    return [dict(task='3class',stage='Same-input independent counters / protected H and two couplings',
        status='raw_counter_verified_no_human_fits',
        phase='36 counter models / 14580 scalar-replayed paths; 0/12 H settings pass all choice guards; not Wang or a human fit',
        outer_folds_total=1,outer_folds_complete=0,calibrations_total=0,calibrations_complete=0,
        fit_complete=False,independent_review_verified=True,full_human_fit_acceptance_met=False,
        process_liveness_verified=False,new_native_paths=0,actual_counter_paths=14580)]


def _coupling_stage_progress(config):
    proof=_bound_small(config.get('K4_TRAIN_review',{}))
    ready=_bound_small(config.get('K3_input_preflight',{}))
    rows=[]
    if proof.get('status') in ('verified_negative_proposal_preserved','verified_proposal_ready_for_actual_Wang'):
        selected=proof.get('selected') or {}
        base=selected.get('baseline_mean_NLL');score=selected.get('mean_NLL')
        gain=100*(base-score)/base if base and score is not None else None
        phase=(f"{proof['fits_replayed']} human-TRAIN connector fits replayed; proxy NLL gain {gain:.2f}%; "
               'not actual Wang/human endpoints') if gain is not None else 'No eligible limited connector'
        rows.append(dict(task='4class',stage='Limited native-aware head proposal / source_0',
            status=proof['status'],phase=phase,outer_folds_total=1,outer_folds_complete=1,
            calibrations_total=0,calibrations_complete=0,fit_complete=True,independent_review_verified=True,
            full_human_fit_acceptance_met=False,process_liveness_verified=False,new_native_paths=0))
    if ready.get('status')=='capsule_and_all_input_programs_verified_not_native_submitted' and not config.get('native_jobs_submitted'):
        rows.append(dict(task='3class',stage='Protected best / two bounded head directions',
            status='inputs_verified_native_not_submitted',
            phase='810 planned paired-R3 input programs checked; actual native paths 0; source/collector packaging pending',
            outer_folds_total=1,outer_folds_complete=0,calibrations_total=0,calibrations_complete=0,
            fit_complete=False,independent_review_verified=False,full_human_fit_acceptance_met=False,
            process_liveness_verified=False,new_native_paths=0))
    return rows


def _physical_critic_progress(config):
    """Keep simulator validation and failed head transfer out of human scores."""
    review=_bound_small(config.get('TRAIN_review',{}))
    rows=[]
    for task in ('3class','4class'):
        item=review.get('tasks',{}).get(task,{})
        sealed=review.get('status')=='verified' and bool(item)
        transfer=item.get('held_head_transfer',[])
        failed=bool(transfer) and not all(t['passed'] for t in transfer)
        if sealed:
            count=item['unique_fits_replayed']
            phase=f'{count} native-only fits independently replayed; '
            phase+=('protected K3 head transfer failed; do not use for its connector proposals'
                    if failed else 'reference-input validation passed; changed-head validity unestablished')
            status='native_emulator_verified_head_transfer_failed' if failed else 'native_emulator_verified_reference_only'
        else:
            phase='Saved technical-helper progress; no live process or human-fit claim'
            status=config.get('status','recorded_progress')
        rows.append(dict(task=task,stage='Rate-invariant native-response helper / source_0 (not human fit)',
            status=status,phase=phase,outer_folds_total=1,outer_folds_complete=int(sealed),
            calibrations_total=0,calibrations_complete=0,fit_complete=sealed,
            independent_review_verified=sealed,full_human_fit_acceptance_met=False,
            process_liveness_verified=False,new_native_paths=0))
    return rows


def _residual_stage_progress(config):
    """A CPU proxy qualification must never look like an accepted Wang fit."""
    folder=config.get('folder');review=read_small(config.get('TRAIN_review',{}).get('path',''))
    if not folder:return []
    matches=review.get('ledger',{}).get('path')==str((Path(folder)/'outer_ledger.json').resolve())
    native_review=read_small(config.get('native_review',{}).get('path',''))
    native_rejected=native_review.get('status')=='scientific_negative_independently_verified'
    rows=[]
    for task in ('3class','4class'):
        terminal=read_small(Path(folder)/task/'TRAIN_task.json');contexts=terminal.get('contexts',[])
        sealed=matches and review.get('status')=='verified' and task in review.get('tasks',{})
        done=terminal.get('status')=='TRAIN_attempts_terminal'
        qualified=review.get('tasks',{}).get(task,{}).get('qualified_source_contexts',0) if sealed else None
        rows.append(dict(task=task,stage='Rank1 residual CPU proxy (not native Wang)',
            status='CPU_proxy_verified_native_transfer_rejected' if done and sealed and native_rejected else 'CPU_proxy_TRAIN_verified_native_pending' if done and sealed else 'CPU_proxy_review_pending',
            phase=(f'{qualified}/5 CPU proxy gates; native choice test failed; no new DT/RT/confidence fit' if native_rejected else f'{qualified}/5 source-head proxy gates; no new DT/RT/confidence result; native transfer pending') if sealed else 'Saved CPU progress only',
            outer_folds_total=5,outer_folds_complete=len(contexts),calibrations_total=0,calibrations_complete=0,
            proxy_heads_qualified=qualified,fit_complete=done,independent_review_verified=sealed,
            full_human_fit_acceptance_met=False,process_liveness_verified=False,new_native_paths=0))
    return rows


def _observer_stage_progress(config):
    folder=config.get('folder')
    review=read_small(config.get('TRAIN_review',{}).get('path',''))
    native_binding=config.get('terminal_no_fit_review',{})
    native_review=read_small(native_binding.get('path',''))
    try:
        with Path(native_binding.get('path','')).open('rb') as stream:
            native_bound=hashlib.file_digest(stream,'sha256').hexdigest()==native_binding.get('sha256')
    except OSError:native_bound=False
    if not folder:return [dict(task=t,status='awaiting_verified_native_bank',stage='Goal29 ownTRAIN reporting / BO update pending',process_liveness_verified=False) for t in ('3class','4class')]
    rows=[]
    for task in ('3class','4class'):
        base=Path(folder)/task;p=read_small(base/'progress.json');terminal=read_small(base/'TRAIN_task.json')
        contexts=terminal.get('contexts',[])
        excluded=set(config.get('exclude_model_ids',[]))
        models=[m for c in contexts for name,m in c.get('models',{}).items() if name not in excluded]
        fitted=[m for m in models if m.get('status')=='TRAIN_calibration_locked']
        finished=terminal.get('status')=='TRAIN_attempts_terminal'
        seal_matches=review.get('observer_ledger',{}).get('path')==str((Path(folder)/'outer_ledger.json').resolve())
        if seal_matches and config.get('strict_ledger_binding'):
            try:
                with (Path(folder)/'outer_ledger.json').open('rb') as stream:
                    seal_matches=hashlib.file_digest(stream,'sha256').hexdigest()==review['observer_ledger'].get('sha256')
            except OSError:seal_matches=False
        reviewed=review.get('checked',[])+review.get('invalid',[])+review.get('choice_recounts',[])
        sealed=seal_matches and review.get('status') in ('verified','verified_available_invalid_preserved') and any(c.get('task')==task for c in reviewed)
        invalid=sum(c.get('task')==task for c in review.get('invalid',[]))
        record=dict(p,task=task,stage=config.get('label','Goal29 ownTRAIN reporting calibration'),
            status='TRAIN_verified_available_invalid_preserved' if finished and sealed and invalid else 'TRAIN_verified_not_held_evaluated' if finished and sealed else 'TRAIN_review_pending' if finished else terminal.get('status','recorded_progress'),
            phase=config.get('phase','reporting only; native choices unchanged')+(f'; {invalid} ineligible/invalid models preserved' if invalid else ''),outer_folds_total=config.get('outer_folds_total',10),outer_folds_complete=len(contexts),
            calibrations_total=2*config.get('arms_per_context',1)*config.get('outer_folds_total',10),calibrations_complete=2*len(fitted),
            reused_reference_maps=sum(bool(c.get('reference_reused_exactly')) for c in contexts),
            choice_guard_failed=sum(m.get('status')=='choice_guard_failed' for m in models),
            native_controls_ineligible=sum(m.get('status')=='ineligible_native_controls' for m in models),
            fit_complete=finished,independent_review_verified=sealed,full_human_fit_acceptance_met=False,process_liveness_verified=False)
        if not terminal and not p:
            record['status']='awaiting_verified_native_bank'
        native_rejected=(native_bound and native_review.get('status')=='scientific_controls_ineligible_preserved'
            and native_review.get('actual_CUDA_CPU_anchor_concurrency_verified')
            and any(e.get('task')==task and e.get('status')=='verified' for e in native_review.get('entries',[]))
            and task in native_review.get('native_control_eligible',{})
            and not any(native_review['native_control_eligible'][task].values()))
        if native_rejected:
            record.update(status='native_controls_rejected_no_new_fit',
                phase='Registered nominal-input controls failed; no new DT/RT/confidence calibration',
                native_review_verified=True,fit_complete=False,independent_review_verified=False,
                calibrations_complete=0)
        path=base/('TRAIN_task.json' if finished else 'progress.json')
        if path.exists():record['progress_age_seconds']=max(0.,time.time()-path.stat().st_mtime)
        rows.append(record)
    return rows

def attach(value,root,categories):
    value=dict(value);state=current(root);rows=value['rows']
    best=read_small(Path(root)/'research/CURRENT_BEST_FIT_DISPLAY_20261103.json')
    result=best.get('manifest',{}).get('path')
    rank1=any((r.get('job_spec',{}).get('current_rank1_native_residual_v29') or r.get('job_spec',{}).get('current_rank1_native_step_v29')) for r in rows)
    background_review=_bound_small(state.get('current_background_variance_review',{}))
    closed_background_refs=set()
    if (background_review.get('status')=='scientific_negative_independently_verified'
            and background_review.get('actual_CPU_CUDA_old_anchor_concurrent_native_checks_passed_both_tasks')):
        closed_background_refs={r['ref'] for r in background_review.get('all_published_payloads_rehashed',{}).get('inventories',[])}
    def background_closed(row):
        job=row.get('job_spec',{})
        return (row.get('status')=='COMPLETE' and job.get('current_background_variance_v29')
            and (job.get('kernel_slug') in closed_background_refs
                 or (state.get('status')=='background_variance_scientific_negative_preserved_stage3_active'
                     and job.get('run_id')==state.get('run_id'))))
    stage=('Goal29: paired native rank1 connector transfer; human endpoint validation pending' if rank1 else
        'Goal29: ownTRAIN Bayesian native Wang fitting; human choice/DT/RT/confidence acceptance pending')
    if any(r.get('job_spec',{}).get('current_incumbent_Wang_transfer_v29') for r in rows):
        stage='Goal29: reference-connector Wang GP pilots plus protected K3 incumbent paired Wang control; actual human-fit improvement pending'
    elif any(r.get('job_spec',{}).get('current_native_critic_Wang_GP_v29') for r in rows):
        stage='Goal29: two owned source_0 Wang GP proposals in native validation; no new accepted human fit'
    elif any(r.get('job_spec',{}).get('current_background_variance_v29') for r in rows):
        stage=('Goal29: background variance block rejected; incumbent retained; human-fit goal unmet'
            if any(background_closed(r) for r in rows) else
            'Goal29: mean-preserving native Wang background variance; actual human endpoint fit pending')
    elif any(r.get('job_spec',{}).get('current_rank1_native_step_v29') for r in rows):
        stage='Goal29: actual native connector-step control; human choice/DT/RT/confidence acceptance pending'
    elif rank1 and state.get('status')=='rank1_native_scientific_negative_preserved_stage3_active':
        stage='Goal29: native rank1 block reviewed; no head promoted; behavioral fit goal remains unmet'
    diagnostic=_bound_small(state.get('current_evidence_deficit_review',{}))
    has_pending_native=any(r.get('status') in ('RUNNING','QUEUED') for r in rows)
    if diagnostic.get('status')=='independently_verified_diagnostic_not_fit' and not has_pending_native:
        stage='Goal29: input/native choice deficits independently localized on TRAIN; no new human fit'
    native_critic=_bound_small(state.get('current_native_critic_review',{}))
    measured_native=_bound_small(state.get('current_native_critic_native_review',{}))
    measured_bank=_bound_small(measured_native.get('native_bank',{}))
    measured_refs={r.get('ref') for r in measured_bank.get('jobs',[])}
    measured_rows=any(r.get('job_spec',{}).get('kernel_slug') in measured_refs for r in rows)
    if (measured_native.get('status')=='verified_limited_TRAIN_time_gain_choices_not_accepted'
            and measured_rows and not has_pending_native):
        stage='Goal29: native GP pilot reviewed; K3 choice guards failed, K4 small TRAIN time gain; incumbent bank review still separate'
    incumbent_native=_bound_small(state.get('current_incumbent_native_review',{}))
    incumbent_bank=_bound_small(incumbent_native.get('native_bank',{}))
    incumbent_refs={r.get('ref') for r in incumbent_bank.get('jobs',[])}
    if (incumbent_native.get('status')=='scientific_negative_independently_verified'
            and any(r.get('job_spec',{}).get('kernel_slug') in incumbent_refs for r in rows)
            and not has_pending_native):
        stage='Goal29: native blocks preserved/reviewed; K3 perturbations rejected, K4 tiny TRAIN time gain; best models retained, Goal not achieved'
    if (native_critic.get('status')=='verified_native_emulator_not_human_fit'
            and not measured_native and not has_pending_native and not state.get('active_jobs') and not state.get('active_fitting_processes')):
        stage='Goal29: native-response emulator verified; new Wang proposals await native preflight; no new human fit'
    if any(r.get('job_spec',{}).get('current_native_aware_coupling_v29') for r in rows):
        stage='Goal29: two bounded K3 input-link controls on frozen full Wang; actual native/human endpoint validation pending'
        bounded=_bound_small(state.get('current_bounded_native_review',{}))
        verified=_bound_small(bounded.get('observer_TRAIN_review',{}))
        if verified.get('status')=='verified' and not has_pending_native:
            stage='Goal29: K3 source_0 TRAIN pilot reviewed; choice/time slightly better, confidence slightly worse; best fits retained, Goal unmet'
    if any(r.get('job_spec',{}).get('current_Wang_time_scale_v29') for r in rows):
        stage='Goal29: fixed qualified K3 link; four full-Wang membrane/NMDA sensitivity points on three accounts; native and human-fit review pending'
    if any(r.get('job_spec',{}).get('current_NMDA_area_image_v29') and r.get('job_spec',{}).get('run_id')==state.get('run_id') for r in rows):
        stage='Goal29: fixed-input NMDA image tests / pairedR3; best-fit refinement and matched visual/human-head controls; human fit unverified'
        from tools.nmda_image_dashboard_status import verified_review,stage_label
        proof=verified_review(root,state.get('run_id',''))
        if proof and not has_pending_native:stage=stage_label(proof)
    elif any(r.get('job_spec',{}).get('current_NMDA_charge_v29') and r.get('job_spec',{}).get('run_id')==state.get('run_id') for r in rows):
        stage='Goal29: full2000-neuron NMDA decay/amplitude nominal controls; no images or new human-fit score'
    if any(r.get('job_spec',{}).get('current_NMDA_train_confirmation_v29') and r.get('job_spec',{}).get('run_id')==state.get('run_id') for r in rows):
        stage='Goal29: fixed K3 head / full ownTRAIN paired NMDA100/75 confirmation; 1710 new +810 cached R3 paths; human-fit review pending'
        from tools.nmda_full_TRAIN_dashboard_status import verified_review,stage_label
        proof=verified_review(root,state.get('run_id',''))
        if proof and not has_pending_native:stage=stage_label(proof)
    if any(r.get('job_spec',{}).get('current_recurrence_ablation_v29') and r.get('job_spec',{}).get('run_id')==state.get('run_id') for r in rows):
        stage='Goal29: true recurrence ON/OFF CUDA/nominal controls; full2000neurons, two accounts; no new image/human fit or recurrent-necessity claim'
    if any(r.get('job_spec',{}).get('current_class_mix_image_v29') and r.get('job_spec',{}).get('run_id')==state.get('run_id') for r in rows):
        stage='Goal29: K4 human-TRAIN12parameter class mix through frozen full Wang;600pairedR3 paths; SNN unchanged; human choice/time/confidence acceptance pending'
        from tools.class_mix_native_dashboard_status import verified_review as class_mix_review,stage_label as class_mix_label
        if class_mix_review(root,state.get('run_id','')) and not has_pending_native:stage=class_mix_label()
    if any(r.get('job_spec',{}).get('current_class_mix_step_v29') and r.get('job_spec',{}).get('run_id')==state.get('run_id') for r in rows):
        stage='Goal29: actual-native mixing-strength/contrast optimization;3Sobol initial points/3accounts; full2000neurons; original human endpoints/guards unchanged'
    value['context']=dict(focus_run_id=state.get('run_id'),
        history=[dict(account=r['account'],ref=r.get('job_spec',{}).get('kernel_slug'),version=r.get('version'),status=r.get('status')) for r in rows],
        fit_report={},fit_report_kind='previous_reviewed_incumbents',
        incumbent_review=best,result_directory=str(Path(result).parent) if result else None,
        backup_directory=str(Path(state['state_path']).parent) if state.get('state_path') else None,
        report_is_previous_stage=True,
        research_stage=dict(name=stage,human_goal_complete=False),
        Wang_added_value_established=False,current_objective='Human choices, DT, RT and confidence; no new accepted fit')
    controller=value.get('controller')
    if controller and controller.get('status')=='needs_review':
        # Original immutable controller records keep their local import error.
        # A separately bound successful native review can resolve that display
        # without rewriting history or suggesting a new live process.
        name=Path(controller.get('jobs_manifest','')).parent.name
        branch=next((b for b in state.get('native_branches',[]) if b.get('run_id')==name and b.get('controller_terminal')),None)
        completed=_bound_small(branch.get('verified_bank',{})) if branch else {}
        if completed.get('status')=='verified':
            value['controller']=dict(controller,original_controller_status=controller['status'],
                status='native_bank_verified',phase='reviewed_native_pilot_block_complete',
                display_override_only=True,corrective_native_review=branch['verified_bank'],
                human_fit_accepted=False,goal_complete=False)
    for row in rows:
        folder=row.get('state_directory');job=row.get('job_spec',{})
        if background_closed(row):
            row['stage_line']='Registered control rejected; all published files preserved; no new human fit'
        if not folder:continue
        inv=read_small(Path(folder)/'artifact_inventory'/(row.get('job','')+'.json'))
        if inv.get('ref')!=job.get('kernel_slug') or inv.get('version_number')!=row.get('version'):continue
        files=inv.get('files',[])
        row['artifact_details']=dict(bytes=inv.get('downloaded_bytes',sum(f.get('downloaded_bytes',0) for f in files)),
            verified_files=sum(f.get('backup_status') in ('downloaded','verified') for f in files),
            log_retained=bool(inv.get('live_log_backup',{}).get('manifest_path')),errors=inv.get('errors',[])[:2],categories=categories(files))
    return value

def incumbent_panel(value):
    from rich.panel import Panel
    from rich.table import Table
    best=value.get('context',{}).get('incumbent_review',{})
    table=Table(expand=True)
    for name in ('Task','Choice JSD','DT MAE ms','RT MAE ms','Confidence MAE'):
        table.add_column(name)
    for task,record in best.get('selected',{}).items():
        m=record['metrics'];table.add_row(task,f"{m['choice_jsd']:.3f}",f"{1000*m['DT_mean_mae_s']:.1f}",f"{1000*m['RT_mean_mae_s']:.1f}",f"{m['C_mean_mae']:.2f}/100")
    return Panel(table,title='Preserved reviewed fits — previous stage, neither fully accepted',subtitle='Current experiments still require human-endpoint validation')
