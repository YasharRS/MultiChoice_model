"""Publish compact research provenance/results; no credentials or human rows.

This register is a snapshot of this phase, not a live process monitor. It keeps
failed methods, conditional evidence checks and actual human validation distinct.
Large models/caches stay in the hash-indexed work archive, outside Git.
"""
from __future__ import annotations
import argparse
import hashlib
import json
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


def matched_human_entries(root):
    """Only independently reviewed results, bound to their completed fit/bank."""
    entries=[];base=root/'matched_case_human'
    for task in ('3class','4class'):
        paths=sorted(base.glob('review_'+task+'*/comparison.json'),key=lambda p:p.stat().st_mtime,reverse=True)
        for path in paths:
            value=read(path)
            if (value.get('schema')!='verified_nested_matched_frozen_SNN_Wang_human_review_v1'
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
            entries.append(dict(id='matched-case-human-CV/'+task,stage='Full Wang / human comparison',
                method='Historical linear reference versus3frozen SNN cases x5physical Wang settings;496registered policies;5source+5subject outer folds,3inner folds',
                status='independently_verified_internal_R1',results=results,
                evidence=[evidence(path),evidence(fit_path),evidence(bank)],
                limitations=['R1 and150/200noisy images are screening coverage, not full-stimulus or new-population acceptance.',
                    'Lower choice loss alone is insufficient; time, confidence, reference and no-image null comparisons remain separate.',
                    'Selected settings may vary by outer fold. Full human-fit acceptance remains false.']))
            break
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
                    human_fit_accepted=False,scientific_results_pending=True),evidence=files,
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
                  'behavioral/research/case_intrinsic_control_grid.py']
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
        elif entry['stage']=='Wang technical feasibility controls':
            lines.append('  Result: PENDING independent control verification; '+result['account']+' / '+result['ref'])
            lines.append('  Plan: '+str(result['planned_candidates'])+'settings, '+str(result['coverage']['native_control_paths'])+'control executions, zero image trials; no human-fit result')
        elif entry['stage']=='Budget authorization':
            lines.append('  Approved account cap: '+format(result['account_cap_seconds']/3600,'g')+'h; notebook cap '+format(result['per_notebook_cap_seconds']/3600,'g')+'h; previous attempts remain charged')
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
