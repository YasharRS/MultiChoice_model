"""Publish compact research provenance/results; no credentials or human rows.

This register is a snapshot of this phase, not a live process monitor. It keeps
failed methods, conditional evidence checks and actual human validation distinct.
Large models/caches stay in the hash-indexed work archive, outside Git.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import subprocess
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
WORKSPACE=ROOT.parent
PHASE='20261031t201300z'


def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def evidence(path):
    path=Path(path).resolve()
    return dict(workspace_path=path.relative_to(WORKSPACE).as_posix(),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def captured_worker_signals(job,state_path,saved):
    """Exact-version retained observations only; never poll a remote worker."""
    result=dict(progress=None,gpu=None,gpu_is_fresh=False,process_liveness_verified=False);files=[]
    try:
        directory=Path(state_path).parent
        if (type(saved.get('version_number')) is not int or saved['version_number']!=1
                or saved.get('ref')!=job['kernel_slug']):return result,files
        inv=read(directory/'artifact_inventory'/(job['job']+'.json'))
        if inv.get('ref')!=job['kernel_slug'] or type(inv.get('version_number')) is not int or inv['version_number']!=1:return result,files
        path=Path(inv['live_log_backup']['manifest_path']).resolve()
        if not path.is_relative_to(directory.resolve()):return result,files
        log=read(path)
        if (log.get('schema')!='vision_live_log_backup_v1' or log.get('source')!='kaggle_exact_version_log_stream'
                or log.get('ref')!=job['kernel_slug'] or type(log.get('version_number')) is not int or log['version_number']!=1):return result,files
        for event in log.get('events',[]):
            for line in event.get('data','').splitlines():
                if line.startswith(('WANG_PROGRESS ','WANG_STAGE ','VISION_TRAIN ','VISION_CACHE ')):
                    try:
                        p=json.loads(line.split(' ',1)[1]);result['progress']={k:p[k] for k in ('schema','task','family','phase','measured_at',
                            'condition','pooling','gain_multiplier','batches_done','batches_total','remaining_work_seconds',
                            'elapsed_seconds','remaining_seconds','epoch','done','total','matched_completed_pairs','arms','metrics') if k in p}
                    except (ValueError,TypeError):continue
                elif line.startswith(('WANG_GPU ','VISION_GPU ')):
                    try:
                        p=json.loads(line.split(' ',1)[1])
                        gpus=p.get('gpus')
                        valid_gpu=(isinstance(gpus,list) and bool(gpus) and all(isinstance(g,dict) and type(g.get('index')) is int
                            and g['index']>=0 and type(g.get('utilization_percent')) in (int,float)
                            and math.isfinite(g['utilization_percent']) and 0<=g['utilization_percent']<=100 for g in gpus))
                        if (p.get('ref')==job['kernel_slug'] and type(p.get('version_number')) is int and p['version_number']==1
                                and p.get('source')=='notebook_nvidia_smi' and valid_gpu and
                                (not result['gpu'] or p.get('measured_at','')>=result['gpu'].get('measured_at',''))):result['gpu']=p
                    except (ValueError,TypeError):continue
        if result['gpu']:
            measured=datetime.fromisoformat(result['gpu']['measured_at'].replace('Z','+00:00'))
            age=(datetime.now(timezone.utc)-measured).total_seconds();result['gpu_age_seconds']=age
            result['gpu_is_fresh']=saved.get('status')=='RUNNING' and 0<=age<=90
        result['captured_at']=log.get('captured_at');files.append(evidence(path))
    except (OSError,ValueError,KeyError,TypeError):pass
    return result,files


def matched_human_entries(root):
    """Only independently reviewed results, bound to their completed fit/bank."""
    entries=[]
    families=(('matched_case_human','verified_nested_matched_frozen_SNN_Wang_human_review_v1','matched-case-human-CV/',496),
              ('gap_integral_readout','verified_nested_gap_integral_matched_human_review_v1','gap-integral-human-CV-verified/',880),
              ('control_image_human_comparison','verified_nested_control_qualified_intrinsic_human_review_v1','control-intrinsic-human-CV-verified/',1336),
              ('paired_learning_human_comparison','verified_nested_paired_learning_human_review_v1','paired-learning-human-CV-verified/',1678))
    for family,schema,prefix,view_count in families:
      base=root/family
      for task in ('3class','4class'):
        paths=sorted(base.glob('review_'+task+'*/comparison.json'),key=lambda p:p.stat().st_mtime,reverse=True)
        for path in paths:
            value=read(path)
            if (value.get('schema')!=schema
                    or value.get('status')!='verified' or value.get('task')!=task):continue
            fit_paths=[p for p in base.glob('fit_'+task+'*/result.json')
                       if evidence(p)['sha256']==value['proof']['fit_result_sha256']]
            if not fit_paths:raise ValueError('Reviewed matched human fit is missing or changed')
            fit_path=fit_paths[0];fit=read(fit_path);bank=Path(fit['binding']['bank'])
            if (fit.get('status')!='complete' or fit.get('task')!=task or
                    evidence(bank)['sha256']!=value['proof']['bank_sha256'] or
                    value['native_repeats_per_image']!=1 or value['full_human_fit_acceptance_met'] is not False):
                raise ValueError('Reviewed human screen binding or R1 acceptance scope changed')
            results={key:value[key] for key in ('aggregate','noise_only_null','within_human_bounds',
                'registered_human_bounds','selected_minus_reference','coverage','heldout_patterns',
                'confusion_counts','curves','native_repeats_per_image','full_human_fit_acceptance_met','interpretation')}
            metrics=('total','choice_jsd','time_quantile','confidence_quantile')
            results['selected_minus_null']={key:value['aggregate']['selected'][key]-value['noise_only_null'][key] for key in metrics}
            results['selected_case_outer_fold_counts']=dict(Counter(s['snn_case'] for s in value['selections']))
            results['task']=task;results['figures']=value.get('figures',{})
            entries.append(dict(id=prefix+task,stage='Full Wang / human comparison',
                method=(f'Historical1336-policy parent plus SG/class-modulated-STDP x3actual full-Wang settings;{view_count}policies;5source+5subject outer folds,3inner folds' if view_count==1678 else
                        f'Historical880-policy parent plus8actual control-qualified intrinsic/gain cases;{view_count}policies;5source+5subject outer folds,3inner folds' if view_count==1336 else
                        f'Historical linear reference versus3frozen SNN cases x5physical Wang settings;{view_count}registered policies;5source+5subject outer folds,3inner folds'),
                status='independently_verified_internal_R1',results=results,
                evidence=[evidence(path),evidence(fit_path),evidence(bank)],
                limitations=['R1 and150/200noisy images are screening coverage, not full-stimulus or new-population acceptance.',
                    'Lower choice loss alone is insufficient; time, confidence, reference and no-image null comparisons remain separate.',
                    'Selected settings may vary by outer fold. Full human-fit acceptance remains false.']))
            break
    return entries


def timing_and_floor_entries(root):
    """Publish aggregate timing evidence without individual capture identities."""
    entries=[];path=root/'experimental_timing_audit_20261101.json'
    if path.exists():
        value=read(path);selected=value['actual_four_class_selected_cohort'];three=value['actual_three_class_selected_cohort']
        if (value.get('schema')!='experimental_display_and_modeled_embedding_timing_audit_v1'
                or value.get('status')!='verified_read_only_no_fit_changes' or selected['subjects']!=20
                or selected['timed_subjects']!=18 or selected['recorded']['trials']!=12960
                or selected['trials_without_display_timestamps']!=1440 or three['timed_block_files']!=0):
            raise ValueError('Selected-cohort timing coverage changed; inspect before publication')
        code=value['pinned_code']
        results=dict(source_commit=value['source_commit'],cohort_sha256=value['cohort']['sha256'],
            trials_sha256=value['cohort']['trials_sha256'],historical_acquisition_commit_known=False,
            experiment_code_sha256=code['canonical_sha256'],target_refresh_hz=code['target_refresh_hz'],
            configured_frames_at75hz=code['configured_frames_at75hz'],nominal_sequence_ms=code['nominal_total_sequence_ms'],
            preimage_fixation_dwell_seconds=code['fixation_dwell_seconds'],
            selected_four_class={key:selected[key] for key in ('subjects','block_files','trials','frame_and_refresh_records',
                'frame_configs','refresh_hz_min_median_max','timed_subjects','timed_block_files','recorded','trials_without_display_timestamps')},
            selected_four_class_configured_only_subjects=selected['subjects']-selected['timed_subjects'],
            selected_three_class={key:three[key] for key in ('subjects','block_files','trials','timed_block_files','frame_and_refresh_records')},
            modeled_window_ms=500.,modeled_window_is_assumption=True,
            independent_additive_nondecision_t0_present=False,
            reaction_minus_decision_is_physiological_nondecision_time=False)
        files=[evidence(path)];semantics=root/'temporal_semantics_audit_20261101.json'
        if semantics.exists():
            temporal=read(semantics)
            if temporal['observation_model']['independent_additive_nondecision_t0_present'] is not False:
                raise ValueError('Published observer time semantics changed')
            results['selected_evidence_windows_ms']=temporal['selected_evidence_windows_ms']
            results['evidence_windows_are_not_added_to_neural_latency']=temporal['full_window_is_not_added_to_neural_latency'] is True
            files.append(evidence(semantics))
        entries.append(dict(id='experimental-and-modeled-timing',stage='Experimental timing / model semantics',
            method='Source-bound frame/refresh and actual pertrial onset audit; selected cohort coverage checked separately from all available subjects',
            status='aggregate_timing_verified',results=results,evidence=files,
            limitations=['Only18of20selected fourclass subjects have actual display timestamps;2subjects/1440trials have configured frames/refresh only.',
                'Threeclass result files have no recorded display timing. Historical acquisition commits remain unknown.',
                '500/1000ms model evidence windows are assumed neural embeddings, not the image+ISI+mask duration.',
                'The current seven-parameter observer has no independent additive nondecision t0; RT minus DT is not identified as physiological nondecision time.']))
    path=root/'matched_case_human/diagnosis_3class_01/summary.json'
    if path.exists():
        value=read(path);selected=value['source_heldout_predictions']['selected'];grouped=value['grouped_losses']
        if (value.get('schema')!='read_only_K3_neural_observation_diagnosis_v1'
                or value.get('verified_review') is not True or value.get('no_fitting') is not True
                or value.get('no_model_selection') is not True or value.get('new_neural_trials')!=0):
            raise ValueError('Read-only timing-floor diagnosis scope changed')
        results=dict(task='3class',coverage=value['scope'],new_neural_trials=0,
            selected_unique_paths=selected['valid'],selected_paths_at_gate_plus_dwell={key:selected['exactly_at_gate_plus_dwell'][key] for key in ('count','fraction')},
            grouped_losses=grouped,
            source_selected_minus_reference={key:grouped['source']['selected'][key]-grouped['source']['reference'][key] for key in grouped['source']['selected']},
            ungated_same_path=dict(valid=selected['ungated_same_physical_path_diagnostic']['valid'],
                neural_latency_unique=selected['ungated_same_physical_path_diagnostic']['latency_s']['unique'],
                neural_L_vs_human_DT=selected['ungated_same_physical_path_diagnostic']['L_vs_human_DT']),
            full_human_fit_acceptance_met=False)
        entries.append(dict(id='matched-K3-timing-floor-diagnosis',stage='Readout / human timing diagnostic',
            method='Read-only replay of independently reviewed source-heldout predictions; compare neural floor and ungated versions of the same actual paths',
            status='diagnostic_complete_no_policy_selection',results=results,evidence=[evidence(path)],
            limitations=['93.9percent at a gate+dwell floor describes selected unique R1 paths, not a percentage human fit.',
                'Selected source-heldout total, DT, RT and confidence losses are worse than reference despite improved choice loss.',
                'Ungated latency diversity alone does not recover human timing; the counterfactual is descriptive, not a validated alternative.']))
    return entries


def gap_integral_entries(root):
    """Registered adaptive readout extension; fit progress is never a fit result."""
    entries=[];base=root/'gap_integral_readout';path=base/'protocol_01.json'
    if not path.exists():return entries
    protocol=read(path)
    if (protocol.get('schema')!='registered_gap_integral_readout_hypothesis_v1'
            or len(protocol['configs'])!=24 or protocol['human_outcomes_used_for_config_values'] is not False
            or protocol['independent_final_test'] is not False or protocol['scope']['new_neural_trials']!=0
            or protocol['scope']['total_views']!=880 or protocol['fixed']['independent_nondecision_t0'] is not False
            or evidence(ROOT/'behavioral/research/gap_integral_readout.py')['sha256']!=protocol['code_sha256']):
        raise ValueError('Registered gap-integral family or immutable numerical rule changed')
    entries.append(dict(id='gap-integral-registered-hypothesis',stage='Causal decision readout hypothesis',
        method='Causal same-winner rate-gap area; h10/20/30/40Hz x area0.5/1/2/4/8/16Hz*s; minimum50ms dwell and no hard availability gate',
        status='registered_adaptive_internal_hypothesis',results={key:protocol[key] for key in ('created_at','configs','code_sha256',
            'human_outcomes_used_for_config_values','independent_final_test','hypothesis_motivated_by_prior_human_results',
            'minimum_dwell_ms','area_units','integration','tie_rule','scope','fixed','budgets','acceptance')},
        evidence=[evidence(path)],limitations=['Motivated by prior human timing diagnostics; reused research data, not independent final validation.',
            'The384new policy views use existing full Wang spike paths; they are not new neural repetitions.',
            'SNN, connector, neuronal dynamics, seven observation parameters and original human acceptance criteria remain unchanged.']))
    for task in ('3class','4class'):
        bank=base/('bank_'+task)/'manifest.json';integration=bank.with_name('integration_validation.json')
        if not bank.exists() or not integration.exists():continue
        m=read(bank);checked=read(integration)
        if (checked.get('status')!='passed' or checked['task']!=task or checked['bank_sha256']!=evidence(bank)['sha256']
                or checked['old_496_exactly_preserved'] is not True or m['hypothesis_sha256']!=evidence(path)['sha256']
                or m['base_view_count']!=496 or m['added_view_count']!=384 or len(m['views'])!=880
                or checked['new_neural_trials']!=0 or checked['native_repeats_per_image']!=1):
            raise ValueError('Actual gap-integral bank integration or source binding changed')
        entries.append(dict(id='gap-integral-bank/'+task,stage='Raw-spike bank extension / integration',
            method='Numerically replay all496old views, preserve their dtype/values, derive384new area policies from the same16physical candidates',
            status='actual_bank_integration_passed',results={key:checked[key] for key in ('task','coverage','eligible_views',
                'eligible_new_area_views','old_496_exactly_preserved','human_trials','physical_models','native_repeats_per_image','new_neural_trials')},
            evidence=[evidence(bank),evidence(integration)],limitations=['Passing technical controls makes a view eligible; it does not establish a behavioral improvement.',
                'R1 and subset image coverage remain screening limitations. No independent human-fit acceptance is inferred.']))
        folder=base/('fit_'+task);fit_protocol=folder/'protocol.json';progress_path=folder/'progress.json';result_path=folder/'result.json'
        if not fit_protocol.exists():continue
        binding=read(fit_protocol)
        if (binding.get('pipeline_tool')!='tools/fit_gap_integral_humans.py' or binding['bank_sha256']!=evidence(bank)['sha256']
                or binding['independent_final_test'] is not False or binding['new_neural_trials']!=0):
            raise ValueError('Current gap-integral fit uses another bank or validation scope')
        files=[evidence(fit_protocol)];progress=read(progress_path) if progress_path.exists() else {}
        # Local progress is an observation, not proof that a process is alive.
        status='progress_'+progress.get('status','not_recorded');fit_complete=False;folds=0
        if result_path.exists():
            final=read(result_path);files.append(evidence(result_path));status='fit_'+final.get('status','unknown')
            fit_complete=final.get('status')=='complete';folds=len(final.get('folds',[]))
        elif progress_path.exists():files.append(evidence(progress_path))
        partial_path=folder/'partial.json'
        if not result_path.exists() and partial_path.exists():
            partial=read(partial_path);folds=sum(f.get('status')=='converged' for f in partial.get('folds',[]))
        safe_progress={key:progress[key] for key in ('status','phase','grouping','fold','candidate','inner_fold','attempt','elapsed_seconds','remaining_seconds') if key in progress}
        allowance=progress['elapsed_seconds']+progress['remaining_seconds'] if all(k in progress for k in ('elapsed_seconds','remaining_seconds')) else None
        prior_path=root/'matched_case_human'/('fit_'+task)/'result.json';prior_seconds=0.
        if prior_path.exists():
            prior=read(prior_path)
            if prior.get('status')!='complete' or prior.get('task')!=task or prior.get('wall_seconds',-1)<0:
                raise ValueError('Retained previous local fitting charge changed')
            prior_seconds=prior['wall_seconds'];files.append(evidence(prior_path))
        current_wall=final.get('wall_seconds') if result_path.exists() else progress.get('elapsed_seconds')
        if result_path.exists():safe_progress=dict(status=final.get('status'),phase='terminal_fit',actual_wall_seconds=current_wall)
        charged=allowance if allowance is not None else current_wall or 0.
        if charged+prior_seconds>protocol['budgets']['local_fit_seconds_per_task']+1e-6:
            raise ValueError('Current plus previous local fitting exceeds retained registered cap')
        reviewed=False
        if result_path.exists():
            reviewed=any(read(p).get('status')=='verified' and read(p).get('proof',{}).get('fit_result_sha256')==evidence(result_path)['sha256']
                for p in base.glob('review_'+task+'*/comparison.json'))
            if reviewed:status='fit_complete_independent_review_verified'
        entries.append(dict(id='gap-integral-human-CV/'+task,stage='Local nested human fit progress',
            method='Same5source+5subject outer folds and3inner folds, training-only7parameter observer calibration; candidate selection over eligible old+area views',
            status=status,results=dict(task=task,coverage=checked['coverage'],eligible_views=len(binding['eligible_views']),
                fit_complete=fit_complete,completed_outer_folds=folds,independent_review_pending=not reviewed,
                process_liveness_verified=False,progress=safe_progress,recorded_attempt_allowance_seconds=allowance,
                actual_current_fit_wall_seconds=current_wall,registered_local_fit_seconds=protocol['budgets']['local_fit_seconds_per_task'],
                retained_previous_fit_wall_seconds=prior_seconds,earlier_attempts_remain_charged=True,
                new_neural_trials=0,full_human_fit_acceptance_met=False),
            evidence=files,limitations=['Partial fit objectives and progress are not independently verified final heldout scores.',
                'A terminal complete fit still needs independent raw-spike and calibration/selection replay before scientific comparison.',
                'Earlier consumed fitting time remains charged; no hidden budget reset by restarting a local process.']))
    return entries


def current_local_fit_entries(root):
    """Expose completed-but-unreviewed fits instead of stale running records."""
    entries=[]
    for family,count,prefix,schema in [
        ('matched_case_human',496,'matched-case-human-CV-pending/','verified_nested_matched_frozen_SNN_Wang_human_review_v1'),
        ('control_image_human_comparison',1336,'control-intrinsic-human-CV-pending/','verified_nested_control_qualified_intrinsic_human_review_v1'),
        ('paired_learning_human_comparison',1678,'paired-learning-human-CV-pending/','verified_nested_paired_learning_human_review_v1')]:
      base=root/family
      for task in ('3class','4class'):
        folders=sorted((p for p in base.glob('fit_'+task+'*') if p.is_dir() and (p/'protocol.json').is_file()),
                       key=lambda p:(p/'protocol.json').stat().st_mtime)
        if not folders:continue
        folder=folders[-1];result=folder/'result.json';progress=folder/'progress.json';protocol=folder/'protocol.json'
        reviewed=result.exists() and any(read(p).get('status')=='verified' and read(p).get('schema')==schema and
            read(p).get('proof',{}).get('fit_result_sha256')==evidence(result)['sha256'] for p in base.glob('review_'+task+'*/comparison.json'))
        if reviewed:continue
        value=read(result) if result.exists() else read(progress) if progress.exists() else {}
        files=[evidence(protocol)]+([evidence(result)] if result.exists() else [evidence(progress)] if progress.exists() else [])
        complete=value.get('status')=='complete';folds=value.get('folds',[])
        entries.append(dict(id=prefix+task,stage='Local nested human fit progress',
            method=f'Actual{count}-view human calibration;5source+5subject outer folds,3innerfolds; review required',
            status='fit_complete_review_pending' if complete else value.get('status','not_recorded'),
            results=dict(task=task,fit_complete=complete,completed_outer_folds=len(folds),actual_current_fit_wall_seconds=value.get('wall_seconds'),
                independent_review_pending=True,process_liveness_verified=False,full_human_fit_acceptance_met=False,
                progress={k:value[k] for k in ('status','phase','grouping','fold','elapsed_seconds','remaining_seconds') if k in value}),
            evidence=files,limitations=['A completed optimizer run is not an independently verified human-fit result.',
                'Terminal result.json takes precedence over stale progress. No accepted full human fit is implied.']))
    return entries


def intrinsic_image_entries(root):
    entries=[];preparation=root/'intrinsic_images_preparation_01.json'
    if not preparation.exists():return entries
    for item in read(preparation)['jobs']:
        path=Path(item['jobs']);manifest=read(path);job=manifest['jobs'][0];plan=job['native_plan'];state_path=Path(item['state'])
        saved=read(state_path)['jobs'].get(job['job'],{}) if state_path.exists() else {}
        if (job.get('case_control_feasible_image_search') is not True or len(plan['candidates'])!=4
                or plan['human_outcomes_included'] is not False or job['snn_training'] is not False
                or job['human_data_uploaded'] is not False or job['full_human_fit_acceptance_met'] is not False):
            raise ValueError('Control-qualified intrinsic image screen changed its scope')
        status=saved.get('status','prepared_not_submitted')
        if status=='COMPLETE':status='complete_pending_independent_native_verification'
        signals,signal_files=captured_worker_signals(job,state_path,saved)
        proof_path=state_path.parent/'verified_01/comparison.json';native_proof=None
        if proof_path.exists():
            native_proof=read(proof_path)
            if (native_proof.get('schema')!='case_control_feasible_images_verified_bank_v1' or native_proof.get('status')!='verified'
                    or native_proof.get('jobs_manifest_sha256')!=evidence(path)['sha256']
                    or native_proof.get('deployment_sha256')!=evidence(state_path)['sha256']
                    or native_proof.get('collector_sha256')!=evidence(ROOT/'tools/collect_case_control_images.py')['sha256']):
                raise ValueError('Intrinsic image native verification binding changed')
            status='native_verified_human_fit_pending'
        entries.append(dict(id=manifest['run_id'],stage='Control-qualified Wang intrinsic image screen',
            method='Two control-qualified wp/inhibition coordinates x gain8/16 on frozen original/trained evidence; full2000-neuron circuits',
            status=status,results=dict(task=item['task'],snn_case=job['snn_case'],account=job['account'],ref=job['kernel_slug'],
                version=saved.get('version_number'),state_checked_at=saved.get('checked_at'),coverage=plan['coverage'],
                candidates=plan['candidates'],coordinate_selection=plan['coordinate_selection'],
                varied_intrinsic_dimensions=job['varied_intrinsic_dimensions'],varied_sensory_dimensions=job['varied_sensory_dimensions'],
                snn_identity=job['snn_case_identity'],source_bundle_sha256=job['bundle_sha256'],native_plan_sha256=plan['plan_sha256'],
                per_notebook_cap_seconds=job['wall_seconds'],phase_cap_seconds=job['round_account_budget_seconds'],
                captured_worker_signals=signals,full_human_fit_acceptance_met=False,scientific_results_pending=True,
                native_results_verified=native_proof is not None),
            evidence=[evidence(path)]+([evidence(state_path)] if state_path.exists() else [])+signal_files+([evidence(proof_path)] if native_proof else []),
            limitations=['RUNNING/COMPLETE denotes execution only; native verification and local human fitting remain separate.',
                'R1 subset screening, no newly trained SNN or R10 confirmation. No human observations are uploaded.']))
    return entries


def paired_sg_entries():
    entries=[]
    for path in sorted((ROOT/'dist/kaggle_parallel_vision').glob(PHASE+'-sg-stdp-*/jobs_manifest.json')):
        manifest=read(path);state_path=WORKSPACE/'work/kaggle_parallel_vision'/manifest['run_id']/'deployment.json'
        state=read(state_path) if state_path.exists() else {'jobs':{}}
        for job in manifest['jobs']:
            saved=state['jobs'].get(job['job'],{})
            if (job.get('family')!='paired_sg_stdp' or job.get('stage')!='research_paired_sg_stdp_pilot'
                    or job['tasks']!=['3class'] or job['max_epochs']!=2 or job['preprocessing']!='gray_background'
                    or job['human_data_uploaded'] is not False or job['test_selection'] is not False
                    or job['wang_simulated'] is not False or job['human_fit_accepted'] is not False):
                raise ValueError('Matched SG/STDP submitted pilot changed scientific scope')
            submitted=(type(saved.get('version_number')) is int and saved['version_number']==1 and saved.get('ref')==job['kernel_slug'])
            if saved.get('version_number') is not None and not submitted:raise ValueError('Paired SG/STDP exact-version identity changed')
            signals,signal_files=captured_worker_signals(job,state_path,saved)
            results=dict(task='3class',account=job['account'],ref=job['kernel_slug'],version=saved.get('version_number'),
                submitted=submitted,state_checked_at=saved.get('checked_at'),source_bundle_sha256=job['bundle_sha256'],
                requested_machine_shape=job['requested_machine_shape'],assigned_machine_shape=saved.get('machine_shape'),
                parent_identity=job['initial_identity'],preprocessing=job['preprocessing'],frozen_layers=job['frozen_layers'],
                fixed_channel_threshold_sha256=job['fixed_channel_thresholds']['sha256'],max_epochs=job['max_epochs'],
                seed=job['seed'],noise_levels=job['noise_levels'],learning_rate=job['learning_rate'],
                SG=job['SG'],STDP=job['STDP'],matched_input_protocol=job['matched_input_protocol'],
                diagnostic_scope=job['diagnostic_scope'],per_notebook_cap_seconds=job['wall_seconds'],
                save_reserve_seconds=job['save_reserve_seconds'],phase_cap_seconds=job['round_account_budget_seconds'],
                captured_worker_signals=signals,human_fit_accepted=False,training_outcomes_verified=False,
                learning_rules_biologically_equivalent=False,wang_simulated=False)
            files=[evidence(path)]+([evidence(state_path)] if state_path.exists() else [])+signal_files
            access=WORKSPACE/'work/kaggle_project_access_20261031/paired_sg_stdp_01/summary_notebooks.json'
            if access.exists():
                allowed=read(access)
                if allowed.get('status')!='verified' or allowed.get('raw_credentials_included') is not False:
                    raise ValueError('Private notebook reader-access verification changed')
                results['private_notebook_access']={key:allowed[key] for key in ('status','accounts','resources','verified','checked_at','raw_credentials_included')}
                files.append(evidence(access))
            status=saved.get('status','prepared_not_submitted')
            if status=='COMPLETE':status='complete_pending_independent_learning_verification'
            review_path=state_path.parent/'learning_review_01/comparison.json'
            if review_path.exists():
                review=read(review_path);inventory=state_path.parent/'artifact_inventory'/(job['job']+'.json')
                if (review.get('schema')!='verified_paired_conv3_training_artifacts_v1'
                        or review.get('status')!='verified_artifacts_and_physical_inference'
                        or review.get('ref')!=job['kernel_slug'] or review.get('version')!=1
                        or review.get('jobs_manifest_sha256')!=evidence(path)['sha256']
                        or review.get('deployment_sha256')!=evidence(state_path)['sha256']
                        or review.get('inventory_sha256')!=evidence(inventory)['sha256']
                        or review.get('code_sha256')!=evidence(ROOT/'tools/review_paired_sg_stdp.py')['sha256']
                        or review.get('completed_pairs')!=1794 or review.get('full_epochs')!=2
                        or review.get('human_fit_accepted') is not False):
                    raise ValueError('Paired Conv3 artifact/physical inference review changed')
                status=review['status'];results.update(training_artifacts_verified=True,
                    training_diagnostic_scores_independently_recomputed=review['training_diagnostic_scores_independently_recomputed'],
                    completed_pairs=review['completed_pairs'],full_epochs=2,weights_were_trained=True,
                    reported_baseline_diagnostic=review['baseline_diagnostic'],
                    nominated_arms={a:{k:v for k,v in arm.items() if k not in ('checkpoint_path','metadata_path')} for a,arm in review['arms'].items()},
                    recorded_Torch_version=review['recorded_Torch_version'],audit_Torch_version=review['audit_Torch_version'],
                    actual_GPU_resume_parity_tested=False)
                files.append(evidence(review_path))
            entries.append(dict(id=manifest['run_id'],stage='Matched Conv3 SG / class-modulated STDP pilot',
                method='Same original physical K3 parent, fixed Conv1/2, thresholds, masks and presentations; global surrogate backprop versus existing class-modulated k8 STDP',
                status=status,results=results,evidence=files,
                limitations=['Submitted/RUNNING is an execution state, not a completed training result or improved human fit.',
                    'Only fresh <=90s exact-version nvidia-smi samples represent measured current GPU utilization; assignment alone does not.',
                    'Diagnostic teacher head is not Wang input. Visual-TRAIN checkpoint nomination still requires downstream neural/human validation.']))
    return entries


def paired_learning_cache_entries():
    """Execution observations remain separate from independently checked features."""
    entries=[]
    for path in sorted((ROOT/'dist/kaggle_parallel_vision').glob(PHASE+'-paired-learning-cache-*/jobs_manifest.json')):
        manifest=read(path)
        state_path=WORKSPACE/'work/kaggle_parallel_vision'/manifest['run_id']/'deployment.json'
        state=read(state_path) if state_path.exists() else {'jobs':{}}
        for job in manifest['jobs']:
            if (job.get('family')!='paired_learning_cache' or job.get('stage')!='research_paired_learning_cache'
                    or job.get('cases')!=['original','physical_initial','sg','class_stdp']
                    or job.get('required_GPU_workers')!=2 or job.get('expected_rows')!=7380
                    or job.get('snn_training') is not False or job.get('human_data_uploaded') is not False
                    or job.get('teacher_head_used_for_inference') is not False):
                raise ValueError('Four-case frozen extraction scientific scope changed')
            saved=state['jobs'].get(job['job'],{})
            exact=(type(saved.get('version_number')) is int and saved['version_number']==1
                and saved.get('ref')==job['kernel_slug'])
            if saved.get('version_number') is not None and not exact:
                raise ValueError('Paired feature exact-version identity changed')
            signals,signal_files=captured_worker_signals(job,state_path,saved)
            result=dict(account=job['account'],ref=job['kernel_slug'],version=saved.get('version_number'),
                submitted=exact,source_bundle_sha256=job['bundle_sha256'],cases=job['cases'],
                expected_image_rows=7380,required_GPU_workers=2,captured_worker_signals=signals,
                trained_parameter_sha256={c:v['parameter_sha256'] for c,v in job['trained_cases'].items()},
                scientific_features_verified=False,snn_training=False,teacher_head_used_for_inference=False,
                wang_simulated=False,human_data_used=False,human_fit_accepted=False)
            files=[evidence(path)]+([evidence(state_path)] if state_path.exists() else [])+signal_files
            status=saved.get('status','prepared_not_submitted')
            if status=='COMPLETE':status='complete_pending_independent_feature_verification'
            proof_path=state_path.parent/'verified_01/comparison.json'
            if proof_path.exists():
                proof=read(proof_path);inventory=state_path.parent/'artifact_inventory'/(job['job']+'.json')
                if (proof.get('schema')!='verified_paired_learning_SNN_cases_v1' or proof.get('status')!='verified'
                        or proof.get('ref')!=job['kernel_slug'] or proof.get('version')!=1
                        or proof.get('jobs_manifest_sha256')!=evidence(path)['sha256']
                        or proof.get('inventory_sha256')!=evidence(inventory)['sha256']
                        or proof.get('verifier_sha256')!=evidence(ROOT/'tools/collect_paired_learning_cache.py')['sha256']
                        or proof.get('extracted_rows')!=7380 or proof.get('case_feature_rows')!=29520
                        or proof.get('both_GPU_activity_measured') is not True
                        or proof.get('human_fit_accepted') is not False):
                    raise ValueError('Paired feature proof scope, source or full coverage changed')
                result.update(scientific_features_verified=True,extracted_rows=proof['extracted_rows'],
                    case_feature_rows=proof['case_feature_rows'],both_GPU_activity_measured=True,
                    original_TEST_pixels_and_features_reproduced=True)
                status='independently_verified_frozen_features';files.append(evidence(proof_path))
            entries.append(dict(id=manifest['run_id'],stage='Paired learning / common frozen features',
                method='Same7380inputs, fixed Conv1/2 and30bins; separately identified original,physical-initial,SG,class-STDP Conv3; two source shards',
                status=status,results=result,evidence=files,
                limitations=['Feature extraction does not retrain SNNs or fit a connector, Wang circuit or human observations.',
                    'RUNNING/COMPLETE alone does not establish coverage or useful class information.',
                    'Only fresh exact-version telemetry is live; original TEST reproduction is a technical control, not model selection.']))
    return entries


def paired_learning_wang_entries(root):
    """Keep new R1 execution, raw-native verification and human fitting distinct."""
    entries=[]
    for path in sorted((ROOT/'dist/kaggle_parallel_vision').glob(PHASE+'-pair-*-r1-v1/jobs_manifest.json')):
        manifest=read(path);directory=WORKSPACE/'work/kaggle_parallel_vision'/manifest['run_id']
        state_path=directory/'deployment.json';state=read(state_path) if state_path.exists() else {'jobs':{}}
        for job in manifest['jobs']:
            if (job.get('stage')!='research_paired_learning_wang' or job.get('snn_case') not in ('sg','class_stdp')
                    or job.get('native_execution')!='two_gpu_paired_learning_R1_v1'
                    or job.get('required_GPU_workers')!=2 or job.get('readout_kind')!='all_registered_thresholds'
                    or job['tasks']!=['3class'] or len(job['native_plan']['candidates'])!=3
                    or len(job['native_plan']['batches'])!=36 or job['native_seed']!=1729):
                raise ValueError('Paired SG/class-STDP full-Wang R1 scope changed')
            saved=state['jobs'].get(job['job'],{})
            exact=(type(saved.get('version_number')) is int and saved['version_number']==1 and saved.get('ref')==job['kernel_slug'])
            if saved.get('version_number') is not None and not exact:
                raise ValueError('Paired Wang exact-version identity changed')
            signals,signal_files=captured_worker_signals(job,state_path,saved)
            files=[evidence(path)]+([evidence(state_path)] if state_path.exists() else [])+signal_files
            result=dict(account=job['account'],ref=job['kernel_slug'],version=saved.get('version_number'),
                submitted=exact,source_bundle_sha256=job['bundle_sha256'],snn_case=job['snn_case'],
                snn_case_identity=job['snn_case_identity'],required_GPU_workers=2,neurons_per_replica=2000,
                replicas_per_batch=20,expected_native_paths=570,expected_canonical_batches=36,
                candidates=job['native_plan']['candidates'],captured_worker_signals=signals,
                scientific_results_pending=True,snn_training=False,human_data_uploaded=False,human_fit_accepted=False)
            status=saved.get('status','prepared_not_submitted')
            if status=='COMPLETE':status='complete_pending_independent_native_verification'
            proof_path=directory/'paired_verified_01/comparison.json'
            if proof_path.exists():
                proof=read(proof_path);inventory=directory/'artifact_inventory'/(job['job']+'.json')
                if (proof.get('schema')!='paired_learning_SNN_wang_verified_bank_v1' or proof.get('status')!='verified'
                        or proof['jobs_manifest_sha256']!=evidence(path)['sha256']
                        or proof['deployment_sha256']!=evidence(state_path)['sha256']
                        or proof['collector_sha256']!=evidence(ROOT/'tools/collect_paired_learning_wang.py')['sha256']
                        or proof['parallel_verifier_sha256']!=evidence(ROOT/'tools/verify_paired_parallel_native.py')['sha256']):
                    raise ValueError('Paired full-Wang independent proof changed')
                item=next(v for v in proof['jobs'] if v['ref']==job['kernel_slug'])
                parallel=item['parallel_native_verification']
                if (item.get('status')!='verified' or item['native_trials']!=570 or item['verified_batches']!=36
                        or item['source_bundle_sha256']!=job['bundle_sha256']
                        or item['inventory_sha256']!=evidence(inventory)['sha256']
                        or item['endpoint_sha256']!=evidence(Path(item['endpoint_path']))['sha256']
                        or parallel.get('status')!='verified' or parallel['coverage']['canonical_trials']!=570
                        or parallel['coverage']['extra_replay_paths_used_as_observations']!=0):
                    raise ValueError('Paired actual native paths/replay/source binding changed')
                result.update(scientific_results_pending=False,verified_native_paths=570,verified_canonical_batches=36,
                    actual_input_serial_concurrent_parity=True,independent_device_CPU_CUDA_parity=True,
                    extra_replays_used_as_observations=0,measured_replay_overlap_seconds=parallel['measured_replay_overlap_seconds'])
                status='independently_verified_full_Wang_R1';files.extend([evidence(proof_path),evidence(inventory)])
            entries.append(dict(id=manifest['run_id'],stage='Paired learning / actual full Wang R1',
                method='Frozen SG or class-modulated-STDP evidence;3 registered gain/intrinsic settings; two physical GPUs;20 complete2000-neuron circuits/batch',
                status=status,results=result,evidence=files,limitations=[
                    'GPU allocation or Running/Complete status alone establishes neither native progress nor parity.',
                    'Serial/concurrent replay paths are fidelity checks, not extra independent observations.',
                    'R1 on150 noisy images is an adaptive development screen; human choice/time/confidence fitting is separate.']))
    adapters=sorted(root.glob('paired_learning_human_adapter_validation_*.json'))
    if adapters:
        adapter=adapters[-1]
        a=read(adapter)
        if (a.get('status') not in ('validated_source_waiting_for_native_banks','validated_source_not_a_human_fit')
                or a.get('prior_views_preserved')!=1336
                or a.get('new_views_planned')!=342 or a.get('human_fit_started') is not False):
            raise ValueError('Paired human adapter preparation scope changed')
        entries.append(dict(id='paired-learning-human-adapter',stage='Paired learning / human comparison preparation',
            method='Separate1678-policy extension; unchanged nested source/subject folds, observer, losses and controls; all earlier local fit costs retained',
            status=a['status'],results={k:a[k] for k in ('prior_views_preserved','new_views_planned','tests_passed','human_fit_started')},
            evidence=[evidence(adapter)],limitations=['This is tested source preparation, not a new fitted/accepted human result.']))
    return entries


def paired_learning_local_entries(root):
    entries=[]
    diagnosis=root/'paired_diagnostic_solver_diagnosis_02.json'
    if diagnosis.exists():
        value=read(diagnosis)
        if (value.get('status')!='diagnostic_complete_not_a_nomination'
                or value.get('checkpoint_nomination_changed') is not False
                or value.get('TEST_or_human_data_used') is not False or value.get('new_Wang_trials')!=0):
            raise ValueError('Reported-score sensitivity audit changed scientific scope')
        cases={c:{k:v for k,v in r.items() if k in ('records','exact_solver_records','source_counts',
            'lsqr_status','normal_equation_residual','all_TRAIN_argmax_disagreements',
            'local_sklearn_max_weight_difference','declared_records','class_correct_count_differences',
            'declared_scores_reproduced')} for c,r in value['cases'].items()}
        entries.append(dict(id='paired-learning-diagnostic-sensitivity',stage='Paired learning / reported-score replay',
            method='Recompute fixed clean-TRAIN150source probe Ridge and225validation sources x6conditions; direct SciPy LSQR versus exact normal equations',
            status='reported_training_scores_not_fully_reproduced',results=dict(cases=cases,
                checkpoint_nomination_changed=False,TEST_or_human_data_used=False,human_fit_accepted=False),
            evidence=[evidence(diagnosis)],limitations=[
                'Physical-initial records reproduce. SG has a one-image class-count swap at0.86; class-STDP one image at0.68.',
                'Local direct LSQR weights equal local sklearn. The cause of differences from the original worker is not proved.',
                'Exact versus approximate Ridge prediction sensitivity is observed; this does not prove a SNN/GPU error.',
                'Frozen weights/features remain independently verified. New kernel comparisons use exact normal-equation residual checks.']))
    folder=root/'paired_learning_analysis_01';protocol=folder/'protocol.json'
    if protocol.exists():
        p=read(protocol);cases={};recorded={}
        if (p.get('schema')!='paired_learning_conditional_TRAIN_comparison_v1'
                or p.get('cases')!=['original','physical_initial','sg','class_stdp']
                or p.get('human_data_used') is not False or p.get('no_TEST_selection') is not True):
            raise ValueError('Four-case TRAIN-only comparison scope changed')
        files=[evidence(protocol)]
        for case in p['cases']:
            marker=folder/(case+'_stage.json')
            if marker.exists():recorded[case]=read(marker)['phase']
            review=folder/(case+'_review/comparison.json');report=folder/case/'comparison.json'
            if not review.exists():continue
            r=read(review)
            if (r.get('schema')!='independently_verified_paired_learning_kernel_TRAIN_v1'
                    or r.get('status')!='verified' or r.get('case')!=case
                    or r.get('comparison_sha256')!=evidence(report)['sha256']
                    or r.get('contexts_replayed')!=41 or r.get('normal_equation_fits_checked')!=369):
                raise ValueError('Paired connector review binding changed')
            cases[case]=dict(metrics=r['nested_metrics'],model_sha256=r['model_sha256'],
                case_identity=r['case_identity'],max_relative_residual=r['max_relative_residual'])
            files.append(evidence(review))
        complete=folder/'comparison.json'
        done=complete.exists() and read(complete).get('status')=='complete' and len(cases)==4
        entries.append(dict(id='paired-learning-four-case-TRAIN',stage='Paired learning / conditional TRAIN connector CV',
            method='Same source/noise folds;5outer x3inner grouped CV per fixed SNN,global/regional cumulative anchored kernel; two single-thread chains',
            status='independently_verified_conditional_TRAIN' if done else 'progress_recorded',
            results=dict(task='3class',cases=cases,recorded_phases=recorded,completed_cases=len(cases),total_cases=4,
                budget_seconds=p['budget_seconds'],process_liveness_verified=False,
                TEST_or_human_data_used=False,wang_simulated=False,human_fit_accepted=False),
            evidence=files+([evidence(complete)] if complete.exists() else []),limitations=[
                'CV is conditional on frozen SNN checkpoints previously nominated with visual TRAIN; SNN learning is not nested again.',
                'No TEST result or human improvement is established by these visual-TRAIN scores.',
                'Recorded progress alone does not establish current process liveness.']))
    return entries


def component_and_variability_entries(root):
    entries=[];path=root/'component_diagnostic_3class_01/comparison.json'
    if path.exists():
        value=read(path)
        if (value.get('status')!='verified_descriptive_no_nomination' or value['new_fits']!=0
                or value['new_neural_trials']!=0 or value['new_selection'] is not False or value['raw_human_rows_in_output'] is not False):
            raise ValueError('Descriptive component audit changed its scope')
        entries.append(dict(id='K3-component-contrasts',stage='Descriptive component contrasts',
            method='Six fixed registered views on the same150noisy native paths plus saved nested source-CV outcome; no new fitting or nomination',
            status=value['status'],results={k:value[k] for k in ('classes','scope','fixed_views','verified_primary_source_CV','component_contrasts',
                'new_fits','new_neural_trials','new_selection','human_fit_accepted')},evidence=[evidence(path)],limitations=value['limitations']))
    path=root/'kernel_class_gain_TRAIN_audit_01/findings.json'
    if path.exists():
        value=read(path)
        if value['new_Ridge_fits']!=0 or value['new_neural_runs']!=0 or value['candidate_nomination'] is not False:
            raise ValueError('Fixed-gain TRAIN audit scope changed')
        entries.append(dict(id='kernel-TRAIN-class-RMS',stage='TRAIN-only fixed class-gain control',
            method='Reuse20converged outerfold models, class/noise-balanced outerTRAIN RMS gains beta0/.5/1; geometricmean1; no new Ridge fit',
            status=value['status'],results={k:value[k] for k in ('completed_cases','incomplete_cases','wall_seconds','completed_outer_folds',
                'archived_baseline_confusion_replayed','archived_baseline_prefix_scores_checked','new_Ridge_fits','new_neural_runs',
                'candidate_nomination','cases','findings')},evidence=[evidence(path)],limitations=value['limitations']))
    path=root/'R10_choice_variability_audit_20261101/summary.json';verification=path.with_name('verification.json')
    if path.exists() and verification.exists():
        value=read(path);checked=read(verification);matched=path.with_name('matched_n10_unanimity.json')
        if (checked['status']!='passed' or checked['summary_sha256']!=evidence(path)['sha256']
                or checked['native_models_share_original_checkpoint'] is not True or value['new_fits']!=0 or value['new_neural_runs']!=0):
            raise ValueError('Historical R10 variability evidence changed')
        results={k:value[k] for k in ('coverage','classes','neural_repeats','humans_per_image','physical_models','models','paper_text_sha256',
            'probability_interval','entropy_interval','sample_size_control','aggregate_interval','literature',
            'new_fits','new_neural_runs','new_model_selection','full_human_fit_acceptance_met')}
        files=[evidence(path),evidence(verification)]
        if matched.exists():
            extra=read(matched);results['exact_human_n10_unanimity']={k:extra[k] for k in ('method','exact_human_n10_unanimous_fraction','by_noise')};files.append(evidence(matched))
        entries.append(dict(id='historical-K4-R10-choice-variability',stage='Native versus pooled-human choice variability',
            method='200fixednoisyimages;10actualWangpaths versus20humans/image; exacthuman10of20 entropy control, marginalWilson and explicitJeffreys intervals',
            status=value['status'],results=results,evidence=files,limitations=value['limitations']))
    return entries


def prospective_entries():
    entries=[]
    sg=[ROOT/name for name in ('vision/surrogate_conv3.py','vision/paired_sg_stdp_training.py','tools/prepare_paired_sg_stdp_pilot.py')]
    if all(p.exists() for p in sg) and not paired_sg_entries():
        entries.append(dict(id='prospective-K3-Conv3-SG-matched-control',stage='Prospective SNN learning control',
            method='Matched original physical K3 parent; Conv3-only global surrogate backprop versus existing k8 class-modulated STDP; diagnostic bias-free teacher',
            status='prospective_code_only_not_run',results=dict(task='3class',preprocessing='gray_background',geometry=[30,400,15,15],
                frozen_layers=[1,2],physical_thresholds_frozen=True,maximum_epochs=2,common_source_groups_and_presentations=True,
                clean_plus_five_noisy_visual_TRAIN_only=True,hard_forward='exact physical latched first-crossing events',
                backward_only_surrogate='arctan first-event hazard/survival',teacher_used_for_Wang=False,
                new_training_jobs=0,human_fit_accepted=False,biological_claim='Global supervised surrogate backprop is not local STDP/RSTDP.'),
            evidence=[evidence(p) for p in sg],limitations=['Prospective code and synthetic acceptance checks are not new SNN training results.',
                'No claim of higher visual accuracy or improved human fitting. Job preparation/submission requires its own explicit recorded transition.']))
    offset=ROOT/'behavioral/research/offset_observation.py'
    if offset.exists():
        entries.append(dict(id='prospective-empirical-response-clock-offset',stage='Prospective observation calibration',
            method='Separate8parameter observer with empirical t0 plus audited cue-delay correction after latency rescaling; preserved legacy7parameter family unchanged',
            status='prospective_code_only_not_fitted',results=dict(t0_bounds_s=[0,2],cue_delay_fitted=False,
                correction='DT=t0+max(exp(old_log_DT)-fixed_cue_delay,0.0001); RT=DT+completion',confidence_unchanged=True,
                physiological_nondecision_time_claim=False,threeclass_delay_inferred_from_fourclass=False,
                currently_adopted_by_fits=False,new_fits=0,human_fit_accepted=False),evidence=[evidence(offset)],
            limitations=['t0, latency scale and assumed evidence window can trade off; synthetic recovery does not establish human parameter identifiability.',
                'No real-data offset fitting has occurred. Existing fit scores still use the original seven-parameter observer.']))
    return entries


def control_search_entries():
    entries=[]
    for path in sorted((ROOT/'dist/kaggle_parallel_vision').glob(PHASE+'-controls-feasible-*-v2/jobs_manifest.json')):
        manifest=read(path);state_path=WORKSPACE/'work/kaggle_parallel_vision'/manifest['run_id']/'deployment.json'
        state=read(state_path) if state_path.exists() else {'jobs':{}}
        for job in manifest['jobs']:
            plan=job['native_plan'];coverage=plan['coverage'];approval=job['phase_budget_authorization']
            authorization=read(approval['path'])
            if (job.get('case_intrinsic_controls') is not True or plan.get('human_fitting_allowed') is not False
                    or coverage['image_trials']!=0 or evidence(approval['path'])['sha256']!=approval['sha256']
                    or authorization.get('user_approved') is not True
                    or job['round_account_budget_seconds']!=authorization['account_cap_seconds']
                    or job['wall_seconds']>authorization['per_notebook_cap_seconds']):
                raise ValueError('Technical controls or authorized budget scope changed')
            saved=state['jobs'].get(job['job'],{});files=[evidence(path),evidence(approval['path'])]
            if state_path.exists():files.append(evidence(state_path))
            status=saved.get('status','prepared_not_submitted')
            if status=='COMPLETE':status='complete_pending_independent_control_verification'
            verified_results=None;proof_path=state_path.parent/'verified_01/comparison.json'
            if proof_path.exists():
                proof=read(proof_path);actual=next((e for e in proof['jobs'] if e['ref']==job['kernel_slug']),None)
                if (proof.get('schema')!='case_intrinsic_controls_verified_bank_v1' or proof.get('status')!='verified'
                        or proof['jobs_manifest_sha256']!=evidence(path)['sha256'] or actual is None
                        or actual['status']!='verified' or actual['version']!=saved.get('version_number')
                        or actual['source_bundle_sha256']!=job['bundle_sha256'] or actual['image_trials']!=0
                        or evidence(actual['endpoint_path'])['sha256']!=actual['endpoint_sha256']):
                    raise ValueError('Independent technical-control verification changed')
                status='independently_verified_controls_only';files.append(evidence(proof_path))
                verified_results={key:actual[key] for key in ('verified_batches','native_trials','background_crossings',
                    'preferred_controls','threshold_eligibility','control_coverage','interpretation')}
            entries.append(dict(id=manifest['run_id'],stage='Wang technical feasibility controls',
                method='16paired w_plus/inhibition settings;20background+20rotating controls each; full2000-neuron circuits; no image/human fitting',
                status=status,results=dict(account=job['account'],task=job['tasks'][0],ref=job['kernel_slug'],
                    version=saved.get('version_number'),state_checked_at=saved.get('checked_at'),
                    source_bundle_sha256=job['bundle_sha256'],native_plan_sha256=plan['plan_sha256'],
                    planned_batches=len(plan['batches']),planned_candidates=len(plan['candidates']),coverage=coverage,
                    parameter_order=plan['parameter_order'],search_bounds=plan['search_bounds'],
                    intrinsic_point_accounting=plan['point_accounting'],
                    per_notebook_cap_seconds=job['wall_seconds'],phase_cap_seconds=job['round_account_budget_seconds'],
                    phase_prior_seconds=job['prior_gpu_wall_seconds'],human_fitting_allowed=False,
                    human_fit_accepted=False,scientific_results_pending=verified_results is None,
                    verified_controls=verified_results),evidence=files,
                limitations=['Prepared/QUEUED/RUNNING/COMPLETE execution status is not a verified physiological result or a human-fit score.',
                    'No human-stimulus images are simulated here. Feasible controls only nominate circuits for later image evaluation.',
                    'Paired streams and fidelity rechecks are not extra independent neural repetitions.']))
    return entries


def collect():
    root=WORKSPACE/'work/iterative_human_fit'/PHASE;entries=[]
    # Later cumulative reviews supersede earlier partial review snapshots.
    seen=set()
    reviews=['learning_review_K8_3class','learning_review_K8_4class','learning_review_02','learning_review_01']
    for folder in reviews:
        path=root/folder/'comparison.json'
        if not path.exists():continue
        for case in read(path)['cases']:
            key=case['ref'],case['version']
            if key in seen:continue
            seen.add(key)
            snapshots=case.get('snapshots',[]);best=next((s for s in snapshots if s.get('worker_selected')),None)
            result=dict(task=case['task'],variant=case['variant'],ref=case['ref'],version=case['version'],
                worker_status=case.get('worker_status'),completed_epochs=case.get('completed_epochs'))
            if best:
                result.update(best_epoch=best.get('epoch'),checkpoint_sha256=best['sha256'],
                    parameter_sha256=best.get('parameter_sha256'),changed_layers=best.get('changed_layers'))
                diagnostic=best.get('diagnostic',{})
                result['visual_TRAIN_diagnostic']=diagnostic
            entries.append(dict(id='learning/'+case['task']+'/'+case['variant'],stage='SNN learning',
                method=case['variant'],status=case['status'],results=result,evidence=[evidence(path)],
                limitations=['Not a human fit. Worker readout/checkpoint scores are conditional visual TRAIN diagnostics.',
                             'Failed publications stay excluded; saved resume payloads alone do not prove successful continuation.']))
    for task in ('3class','4class'):
        path=root/f'frozen_case_analysis_{task}_02/comparison.json'
        if not path.exists():continue
        study=read(path);metrics={}
        for name,case in study['cases'].items():
            review=Path(case['review'])
            if evidence(review)['sha256']!=case['review_sha256']:raise ValueError('Reviewed visual result changed')
            noisy=[v['30'] for n,v in case['metrics']['by_noise'].items() if float(n)>0]
            metrics[name]=dict(mean_noisy_balanced_accuracy=sum(x['balanced_accuracy'] for x in noisy)/len(noisy),
                mean_noisy_recall=[sum(x['recall'][c] for x in noisy)/len(noisy) for c in range(int(task[0]))],
                by_noise_final_bin={n:v['30'] for n,v in case['metrics']['by_noise'].items()},
                identity=case['identity'],mapping_sha256=case['mapping_sha256'])
        entries.append(dict(id='matched-visual/'+task,stage='Visual evidence / conditional nested CV',
            method='Same pixels and first-spike summaries; original vs threshold-only vs trained; source-grouped kernel readouts',
            status=study['status'],results=metrics,evidence=[evidence(path)]+[evidence(Path(c['review'])) for c in study['cases'].values()],
            limitations=['Conditional on frozen SNN checkpoint nomination; not nested validation of the SNN training process.',
                         'Mean class recalls can hide opposing noise-specific biases. Not a Wang or human fit.']))
    for name,relative,scope in [
        ('kernel-R10-frozen','kernel_R10/paired_comparison/comparison.json','Fixed existing pooled observation mapping; native resampling diagnostic, not fresh human predictive validation'),
        ('kernel-R10-gated-human-CV','kernel_R10/gated_human_review/comparison.json','5 source plus5subject outer folds,3inner folds; previously used subset, conditional internal validation')]:
        path=root/relative
        if not path.exists():continue
        value=read(path)
        keys=('aggregate','central','candidate_minus_reference','conditional_difference_intervals',
              'selected_minus_reference','within_human_bounds','full_human_fit_acceptance_met','coverage','interpretation')
        entries.append(dict(id=name,stage='Full Wang / human comparison',method=scope,
            status=value.get('status','reviewed'),results={k:value[k] for k in keys if k in value},
            evidence=[evidence(path)],limitations=[scope,'Different observer/validation protocols have different loss scales; do not directly rank their total scores.']))
    entries.extend(matched_human_entries(root))
    entries.extend(timing_and_floor_entries(root))
    entries.extend(gap_integral_entries(root))
    entries.extend(current_local_fit_entries(root))
    entries.extend(component_and_variability_entries(root))
    entries.extend(intrinsic_image_entries(root))
    entries.extend(prospective_entries())
    entries.extend(paired_sg_entries())
    entries.extend(paired_learning_cache_entries())
    entries.extend(paired_learning_wang_entries(root))
    entries.extend(paired_learning_local_entries(root))
    approval_path=root/'account_budget_approval_v2.json'
    if approval_path.exists():
        approval=read(approval_path)
        if (approval.get('schema')!='research_phase_budget_authorization_v1' or approval.get('phase')!=PHASE
                or approval.get('user_approved') is not True or approval.get('account_cap_seconds')!=18000
                or approval.get('earlier_attempts_remain_charged') is not True):
            raise ValueError('Explicit five-hour retained-phase authorization changed')
        entries.append(dict(id='account-budget-approval-v2',stage='Budget authorization',
            method='Explicit user-authorized extension from4h to5h/account within the same retained research phase',
            status='user_approved',results={key:approval[key] for key in ('user_approved','previous_account_cap_seconds',
                'account_cap_seconds','accounts','per_notebook_cap_seconds','reserved_save_seconds','related_budget_rounds',
                'earlier_attempts_remain_charged','existing_submitted_jobs_unchanged','scope')},
            evidence=[evidence(approval_path)],limitations=['Earlier successes and failures remain charged. No budget reset by a new timestamp.',
                'This authorization does not imply a new simulation or successful human fit.']))
    bias=root/'human_class_bias_audit_20261101/summary.json'
    if bias.exists():
        value=read(bias)
        entries.append(dict(id='human-response-balance',stage='Human descriptive audit',method=value['interpretation'],
            status='descriptive_complete',results={task:dict(classes=v['classes'],subjects=v['subjects'],
                all_noisy=v['all_noisy'],by_noise=v['by_noise']) for task,v in value['tasks'].items()},
            evidence=[evidence(bias)],limitations=['Response frequency imbalance does not identify pure decision criterion separately from unequal image discriminability.']))
    for path in sorted((ROOT/'dist/kaggle_parallel_vision').glob(PHASE+'-cases-*/jobs_manifest.json')):
        manifest=read(path);state_path=WORKSPACE/'work/kaggle_parallel_vision'/manifest['run_id']/'deployment.json'
        state=read(state_path) if state_path.exists() else {'jobs':{}}
        for job in manifest['jobs']:
            saved=state['jobs'].get(job['job'],{});files=[evidence(path)]
            if state_path.exists():files.append(evidence(state_path))
            entries.append(dict(id=manifest['run_id'],stage='Matched SNN / physical Wang controls',
                method='Five paired settings: baseline, gain16,500ms evidence,w_plus1.4,inhibition1.2; full2000-neuron circuits',
                status=saved.get('status','prepared_not_submitted'),
                results=dict(account=job['account'],ref=job['kernel_slug'],version=saved.get('version_number'),
                    task=job['tasks'][0],snn_case=job['snn_case'],snn_identity=job['snn_case_identity'],
                    native_candidates=job['native_plan']['candidates'],planned_batches=len(job['native_plan']['batches']),
                    source_bundle_sha256=job['bundle_sha256'],evidence_manifest_sha256=job['evidence_capsule']['manifest_sha256'],
                    per_notebook_cap_seconds=job['wall_seconds'],phase_prior_seconds=job['prior_gpu_wall_seconds']),
                evidence=files,limitations=['One native path/stimulus/setting; screen only. No human fit claim until independent native verification and held-out calibration.',
                                          'RUNNING/COMPLETE API labels do not prove numerical progress, convergence or human fit.']))
    entries.extend(control_search_entries())
    diagnostic=root/'locked_case_TEST_diagnostic_02/comparison.json'
    verification=diagnostic.parent/'verification.json'
    if diagnostic.exists() and verification.exists():
        value=read(diagnostic)
        if read(verification)['summary_sha256']!=evidence(diagnostic)['sha256']:raise ValueError('Evidence diagnostic verification changed')
        entries.append(dict(id='locked-TEST-evidence',stage='Evidence before Wang',
            method='Mean nonnegative30-bin spike-derived kernel evidence; fixed TRAIN-fitted mappings on all presented noisy TEST images',
            status='diagnostic_verified',results={name:{k:v[k] for k in ('images','noisy_evidence_accuracy','zero_evidence','unique_evidence_trajectories','by_noise','diagnostic_human_relations')} for name,v in value['cases'].items()},
            evidence=[evidence(diagnostic),evidence(verification)],
            limitations=['Previously used TEST stimuli; diagnostic only, no checkpoint/parameter selection.',
                         'Evidence argmax is neither a Wang choice nor a human-fit percentage.']))
    adapter=root/'matched_human_adapter_validation.json'
    if adapter.exists():
        entries.append(dict(id='matched-case-human-adapter',stage='Local nested human fitting preparation',
            method='Historical linear reference plus3SNNcases x5physical Wang settings;496registered readout views; same7parameter observer and losses',
            status='historical_preparation_snapshot',results=read(adapter),evidence=[evidence(adapter)],
            limitations=['This records preparation-stage checks; later real-bank fit and review statuses are separate entries.',
                         'R1 screening cannot establish full human acceptance; full coverage and genuine native repetitions remain required.']))
    sampling=root/'native_sampling_acceptance_audit/summary.json'
    if sampling.exists():
        entries.append(dict(id='native-sampling-acceptance-audit',stage='Monte Carlo / acceptance diagnostic',
            method='Registered normalized JSdivergence, empirical human-probability oracle at matched sample scopes and preserved native-stream bootstrap records',
            status='diagnostic_complete_no_criteria_change',results=read(sampling),evidence=[evidence(sampling)],
            limitations=['Hypothetical oracle draws are not neural simulations or evidence that the model fits.',
                         'Original thresholds stay fixed; source-fold losses and pooled full-cohort losses have different sampling scopes.']))
    log=subprocess.run(['git','log','-15','--format=%h|%cI|%s'],cwd=ROOT,capture_output=True,text=True,check=True)
    code_changes=[dict(zip(('commit','date','description'),line.split('|',2))) for line in log.stdout.splitlines()]
    source_paths=['tools/build_frozen_case_wang.py','tools/collect_frozen_case_wang.py',
                  'bridge/frozen_case_capsule.py','vision/multiwinner_learning.py',
                  'vision/multiwinner_training.py','decision/extended.py','decision/tunable.py',
                  'tools/build_frozen_case_human_bank.py','tools/fit_frozen_case_humans.py','tools/review_frozen_case_humans.py',
                  'tools/frozen_case_human_bank_data.py','tools/prepare_case_intrinsic_controls.py',
                  'behavioral/research/case_intrinsic_control_grid.py','behavioral/research/gap_integral_readout.py',
                  'tools/build_gap_integral_human_bank.py','tools/gap_integral_human_bank_data.py',
                  'tools/fit_gap_integral_humans.py','tools/review_gap_integral_humans.py',
                  'vision/surrogate_conv3.py','vision/paired_sg_stdp_training.py','tools/prepare_paired_sg_stdp_pilot.py',
                  'behavioral/research/offset_observation.py','tools/audit_kernel_class_gains.py']
    code=dict(repository_HEAD_before_snapshot_commit=code_changes[0]['commit'],
              source_files=[evidence(ROOT/p) for p in source_paths if (ROOT/p).exists()],recent_changes=code_changes)
    return dict(schema='research_experiment_register_v1',phase=PHASE,snapshot_at=datetime.now(timezone.utc).isoformat(),
        scope='Current learning/connector/Wang phase and explicitly referenced reviews; not an exhaustive log of every historical project run.',
        goal_complete=False,human_fit_accepted=False,loss_direction='Lower behavioral loss is better; visual classification accuracy is a separate diagnostic.',
        storage='Code and compact non-identifying result/provenance snapshots in Git; large checkpoints, caches, logs and human trial tables in hash-indexed local work archives.',
        code=code,entries=entries)


def publish(directory):
    value=collect();directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    path=directory/'experiment_register.json';path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    lines=['RESEARCH EXPERIMENT LOG', 'Snapshot: '+value['snapshot_at'], 'Phase: '+PHASE,
           'Human-fit acceptance: NOT ACHIEVED',value['scope'],value['storage'],'']
    for entry in value['entries']:
        lines.extend([entry['id'],'  Stage: '+entry['stage'],'  Method: '+entry['method'],'  Status: '+entry['status']])
        result=entry['results']
        if entry['stage']=='SNN learning':
            if 'best_epoch' in result:lines.append('  Result: '+str(result['completed_epochs'])+' epochs; TRAIN-selected checkpoint epoch '+str(result['best_epoch']))
            diagnostic=result.get('visual_TRAIN_diagnostic',{})
            noisy=[r for r in diagnostic.get('records',[]) if float(r['noise'])>0]
            if noisy:lines.append('  Diagnostic noisy visual TRAIN BA: '+format(100*sum(r['balanced_accuracy'] for r in noisy)/len(noisy),'.2f')+'% (not human fit)')
        elif entry['id'].startswith('matched-visual/'):
            for name,metric in result.items():
                lines.append('  Result '+name+': mean noisy visual TRAIN BA '+format(100*metric['mean_noisy_balanced_accuracy'],'.2f')+
                    '%; class recalls '+', '.join(format(100*x,'.2f')+'%' for x in metric['mean_noisy_recall']))
        elif 'aggregate' in result:
            for name,metric in result['aggregate'].items():
                lines.append('  Human-CV '+name+': '+', '.join(k+'='+format(metric[k],'.6f') for k in ('total','choice_jsd','time_quantile','confidence_quantile')))
            lines.append('  Human-human acceptance: '+json.dumps(result.get('within_human_bounds',{}),sort_keys=True))
            if 'noise_only_null' in result:
                lines.append('  No-image null: '+', '.join(k+'='+format(result['noise_only_null'][k],'.6f') for k in ('total','choice_jsd','time_quantile','confidence_quantile')))
            if 'selected_minus_reference' in result:
                lines.append('  Selected minus reference (negative is lower error): '+', '.join(k+'='+format(result['selected_minus_reference'][k],'.6f') for k in ('total','choice_jsd','time_quantile','confidence_quantile')))
            if 'selected_minus_null' in result:
                lines.append('  Selected minus no-image null: '+', '.join(k+'='+format(result['selected_minus_null'][k],'.6f') for k in ('total','choice_jsd','time_quantile','confidence_quantile')))
                lines.append('  Full human-fit acceptance: FALSE; a better choice score or total does not establish acceptance.')
        elif entry['id']=='human-response-balance':
            for task,metric in result.items():
                lines.append('  Human '+task+' response frequencies: '+', '.join(c+' '+format(100*f,'.2f')+'%' for c,f in zip(metric['classes'],metric['all_noisy']['response_frequencies'])))
        elif entry['stage']=='Matched SNN / physical Wang controls':
            lines.append('  Execution status: '+entry['status']+'; scientific verification and human results are separate entries; '+result['account']+' / '+result['ref'])
        elif entry['stage']=='Paired learning / reported-score replay':
            for case,r in result['cases'].items():
                lines.append('  '+case+': local clean/noisy BA '+format(100*r['records'][0]['balanced_accuracy'],'.2f')+'/'+format(100*sum(v['balanced_accuracy'] for v in r['records'][1:])/5,'.2f')+'%; reported counts reproduced '+str(r.get('declared_scores_reproduced','new control')))
        elif entry['stage']=='Paired learning / conditional TRAIN connector CV':
            lines.append('  Independently reviewed cases: '+str(result['completed_cases'])+'/4; no Wang/human fit')
            for case,r in result['cases'].items():
                lines.append('  '+case+': noisy TRAIN BA '+format(100*r['metrics']['noisy_balanced_accuracy'],'.2f')+'%; recalls '+', '.join(format(100*v,'.2f')+'%' for v in r['metrics']['noisy_recall']))
        elif entry['stage']=='Paired learning / common frozen features':
            lines.append('  Exact execution: '+result['account']+' / '+result['ref']+' v'+str(result['version']))
            lines.append('  Four frozen SNN cases;7380shared image rows; no learning, Wang or human fitting')
            lines.append('  Independent feature verification: '+str(result['scientific_features_verified']))
            if result['captured_worker_signals'].get('progress'):
                lines.append('  Last captured extraction progress: '+json.dumps(result['captured_worker_signals']['progress'],sort_keys=True))
        elif entry['stage']=='Wang technical feasibility controls':
            lines.append('  Result: '+('INDEPENDENTLY VERIFIED controls only' if result.get('verified_controls') is not None else 'PENDING independent control verification')+'; '+result['account']+' / '+result['ref'])
            lines.append('  Plan: '+str(result['planned_candidates'])+'settings, '+str(result['coverage']['native_control_paths'])+'control executions, zero image trials; no human-fit result')
        elif entry['stage']=='Budget authorization':
            lines.append('  Approved account cap: '+format(result['account_cap_seconds']/3600,'g')+'h; notebook cap '+format(result['per_notebook_cap_seconds']/3600,'g')+'h; previous attempts remain charged')
        elif entry['id']=='experimental-and-modeled-timing':
            four=result['selected_four_class'];three=result['selected_three_class']
            lines.append('  Fourclass selected: '+str(four['timed_subjects'])+'of20subjects / '+str(four['recorded']['trials'])+'trials with actual display timestamps;2subjects /1440trials configured frames+refresh only')
            lines.append('  Image+ISI+mask: configured1+1+6frames at75Hz =106.67ms; selected actual median '+format(four['recorded']['sequence_percentiles_ms'][2],'.3f')+'ms')
            lines.append('  Threeclass: '+str(three['timed_block_files'])+'blocks with actual display timing. Model500/1000ms evidence embedding is an assumption; independent observer t0 absent')
        elif entry['id']=='matched-K3-timing-floor-diagnosis':
            floor=result['selected_paths_at_gate_plus_dwell']
            lines.append('  K3 selected unique paths at gate+dwell floor: '+str(floor['count'])+'/'+str(result['selected_unique_paths'])+' ='+format(100*floor['fraction'],'.2f')+'%')
            lines.append('  Source-heldout selected minus reference total loss: '+format(result['source_selected_minus_reference']['total'],'.6f')+'; positive means worse')
        elif entry['id']=='gap-integral-registered-hypothesis':
            lines.append('  Registered:24new causal policies/model,384new+496preserved=880views across16physical models; zero new neural executions')
        elif entry['stage']=='Raw-spike bank extension / integration':
            lines.append('  Integration passed: '+str(result['eligible_views'])+'eligible views, including '+str(result['eligible_new_area_views'])+'new area views; old496 preserved; not a human-fit score')
        elif entry['stage']=='Local nested human fit progress':
            lines.append('  CPU fit snapshot: '+entry['status']+'; '+str(result['completed_outer_folds'])+'outerfolds; independent review '+('pending' if result['independent_review_pending'] else 'verified'))
            if 'registered_local_fit_seconds' in result:
                allowance=result['recorded_attempt_allowance_seconds'];allowance_text='unknown' if allowance is None else format(allowance,'g')+'s'
                lines.append('  Recorded attempt allowance '+allowance_text+'; actual current fit '+str(result.get('actual_current_fit_wall_seconds'))+'s + retained previous fit '+format(result['retained_previous_fit_wall_seconds'],'.3f')+'s; registered cap '+format(result['registered_local_fit_seconds'],'g')+'s')
        elif entry['stage']=='Control-qualified Wang intrinsic image screen':
            lines.append('  Execution: '+entry['status']+'; '+result['account']+' / '+result['ref']+
                ('; native verification complete, local human comparison pending' if result.get('native_results_verified') else '; native verification/human fitting pending'))
            lines.append('  Coverage planned: '+str(result['coverage']['settings'])+'settings, '+str(result['coverage']['image_trials'])+'image paths; R1, not R10')
            signals=result.get('captured_worker_signals',{});progress=signals.get('progress') or {}
            if 'batches_done' in progress:lines.append('  Captured progress: '+str(progress['batches_done'])+'/'+str(progress.get('batches_total'))+'batches; '+progress.get('phase','unknown')+' at '+str(progress.get('measured_at')))
            if signals.get('gpu_is_fresh'):
                lines.append('  Fresh measured GPU snapshot: '+', '.join('GPU'+str(g['index'])+' '+str(g['utilization_percent'])+'%' for g in signals['gpu']['gpus'])+' at '+signals['gpu']['measured_at'])
            else:lines.append('  Fresh exact-version GPU utilization unavailable; assignment or RUNNING is not utilization evidence')
        elif entry['stage']=='Matched Conv3 SG / class-modulated STDP pilot':
            lines.append('  Execution: '+entry['status']+'; '+result['account']+' / '+result['ref']+'; training outcomes not yet verified; human fit pending')
            signals=result.get('captured_worker_signals',{});progress=signals.get('progress') or {}
            if progress:lines.append('  Captured matched progress: '+str(progress.get('phase'))+'; pairs '+str(progress.get('matched_completed_pairs','not reported'))+' at '+str(progress.get('measured_at')))
            else:lines.append('  No matched training progress reported yet in the captured exact-version log')
            if signals.get('gpu_is_fresh'):
                lines.append('  Fresh measured GPU snapshot: '+', '.join('GPU'+str(g['index'])+' '+str(g['utilization_percent'])+'%' for g in signals['gpu']['gpus'])+' at '+signals['gpu']['measured_at'])
            else:lines.append('  Fresh exact-version GPU utilization unavailable')
            if result.get('training_artifacts_verified'):
                lines.append('  Physical checkpoints/order/counters verified:1794paired inputs,2epochs; visual diagnostic scores still require independent recomputation')
                for arm,v in result['nominated_arms'].items():
                    lines.append('  Reported TRAIN-only '+arm+' nomination: epoch '+str(v['epoch'])+'; noisy balanced accuracy '+format(100*v['noisy_diagnostic_key'][0],'.2f')+'%; no connected/human fit claim')
        elif entry['id']=='K3-component-contrasts':
            for v in result['fixed_views']:
                lines.append('  Diagnostic '+v['id']+': '+str(v['metrics']['correct'])+'/150 ='+format(100*v['metrics']['accuracy'],'.2f')+'%; physical total mean input '+format(v['mean_physical_input_total_hz'],'.3f')+'Hz')
            lines.append('  Primary nested source-CV:84/150=56%; varying models/readouts selected within TRAIN folds, not one final fixed model')
        elif entry['id']=='kernel-TRAIN-class-RMS':
            for case,v in result['cases'].items():
                lines.append('  '+case+': '+', '.join('beta'+b+' clean/noisy BA '+format(100*m['clean_balanced_accuracy'],'.3f')+'/'+format(100*m['mean_noisy_balanced_accuracy'],'.3f')+'%' for b,m in v['beta_metrics'].items()))
            lines.append('  K3 TRAIN-RMS boosts horse and improves clean recall while worsening high-noise horse bias; no calibration nominated')
        elif entry['id']=='historical-K4-R10-choice-variability':
            for name,v in result['models'].items():
                lines.append('  '+name+': native entropy '+format(v['mean_native_entropy_bits'],'.4f')+'bits vs matched human-n10 '+format(v['mean_exact_human_n10_expected_entropy_bits'],'.4f')+'bits; unanimous R10 '+format(100*v['fraction_native_unanimous_any_outcome'],'.1f')+'%')
            lines.append('  Roshan comparison: Gaussian rate sigma4 before Poisson; empirical500ms input, nondecision318ms, wp1.65, strength51Hz; no extra Gaussian adopted here')
        elif entry['stage'].startswith('Prospective '):
            lines.append('  Prospective source only; no new real-data training, fitting or remote execution result')
        elif entry['id']=='locked-TEST-evidence':
            for case,v in result.items():
                lines.append('  Diagnostic '+case+': evidence accuracy '+format(100*v['noisy_evidence_accuracy'],'.2f')+'%, N='+str(v['images'])+'; not Wang/human fit')
        lines.extend('  Evidence: '+e['workspace_path']+' | SHA256 '+e['sha256'] for e in entry['evidence'])
        lines.extend('  Limitation: '+s for s in entry['limitations']);lines.append('')
    lines+=['Numerical results, settings, weight identities and source hashes: experiment_register.json',
            'This is a stored snapshot; use the terminal dashboard for freshly polled exact-version state.']
    (directory/'EXPERIMENT_LOG.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    changes=['CODE CHANGELOG SNAPSHOT','Snapshot: '+value['snapshot_at'],
             'Exact submitted code is identified by each notebook source bundle SHA256.','']
    changes.extend(c['commit']+' | '+c['date']+' | '+c['description'] for c in value['code']['recent_changes'])
    (directory/'CODE_CHANGELOG.txt').write_text('\n'.join(changes)+'\n',encoding='utf-8')
    return value


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=ROOT/'research')
    result=publish(p.parse_args().output);print(json.dumps(dict(entries=len(result['entries']),goal_complete=False)))
