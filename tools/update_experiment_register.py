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
            status='unit_checks_passed_real_bank_pending',results=read(adapter),evidence=[evidence(adapter)],
            limitations=['Unit tests and historical outcome replay do not prove new-bank integration.',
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
                  'vision/multiwinner_training.py','decision/extended.py','decision/tunable.py']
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
        elif entry['id']=='human-response-balance':
            for task,metric in result.items():
                lines.append('  Human '+task+' response frequencies: '+', '.join(c+' '+format(100*f,'.2f')+'%' for c,f in zip(metric['classes'],metric['all_noisy']['response_frequencies'])))
        elif entry['stage']=='Matched SNN / physical Wang controls':
            lines.append('  Result: PENDING independently verified native output and human calibration; '+result['account']+' / '+result['ref'])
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
