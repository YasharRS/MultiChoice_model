"""Seal the completed sensory-reliability wave without another fit or simulation.

All exposed payloads and frozen checkpoints are read and independently hashed.
The scientific outcome is a negative/limited-improvement result, not acceptance.
Old costs and failed attempts are copied intact into an appended cost snapshot.
"""
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT.parent/'work/pooled_human_fit_20261101'
RUN='20261031t201300z-input-rel-20261102t035231z'
WORK=ROOT.parent/'work/kaggle_parallel_vision'/RUN


def native(path):
    path=str(Path(path).resolve())
    return '\\\\?\\'+path if os.name=='nt' and not path.startswith('\\\\?\\') else path


def sha(path):
    h=hashlib.sha256()
    with open(native(path),'rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def read(path):
    with open(native(path),encoding='utf-8') as stream:return json.load(stream)


def binding(path):return dict(path=str(Path(path).resolve()),sha256=sha(path))


def save_new(path,value):
    path=Path(path)
    if path.exists():raise FileExistsError('Never overwrite a sealed review: '+str(path))
    path.parent.mkdir(parents=True,exist_ok=True)
    with open(native(path),'x',encoding='utf-8',newline='\n') as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False)
        stream.write('\n')


def main():
    output=WORK/'scientific_review_01.json'
    if output.exists():raise FileExistsError(output)
    now=datetime.now(timezone.utc).isoformat()
    manifest=ROOT/'dist/kaggle_parallel_vision'/RUN/'jobs_manifest.json'
    terminal=WORK/'terminal_deployment_01.json'
    bank_path=WORK/'verified_01/comparison.json'
    report_path=BASE/'input_reliability_comparison_01/comparison.json'
    ledger_path=BASE/'input_reliability_fit_01/outer_ledger.json'
    registration_path=ROOT/'research/INPUT_RELIABILITY_LOCAL_FIT_20261102.json'
    bank,report,ledger,registration=map(read,(bank_path,report_path,ledger_path,registration_path))
    state=read(terminal)
    assert bank['status']=='verified' and bank['jobs_manifest_sha256']==sha(manifest)
    assert bank['deployment_sha256']==sha(terminal)
    assert report['status']=='complete' and ledger['status']=='complete'
    assert registration['native_bank']==binding(bank_path)
    for name,digest in registration['source_files'].items():assert sha(ROOT/name)==digest,name
    for name in ('independent_selection_review','independent_TRAIN_review','independent_arithmetic_review'):
        assert report[name]['status']=='verified',name
    assert report['independent_selection_review']['contexts']==20
    assert not report['human_fit_accepted'] and not report['raw_human_values_changed']
    records=[]
    for job in bank['jobs']:
        saved=next(v for v in state['jobs'].values() if v['ref']==job['ref'])
        assert saved['status']=='COMPLETE' and saved['version_number']==job['version']==1
        path=WORK/'artifact_inventory'/(saved['job']+'.json')
        assert sha(path)==job['inventory_sha256']
        inventory=read(path)
        assert inventory['backup_complete'] and inventory['ref']==saved['ref'] and inventory['version_number']==1
        files=[f for f in inventory['files'] if f.get('currently_published')]
        assert len(files)==inventory['currently_published_files']
        for f in files:
            assert f['backup_status'] in ('verified','downloaded') and sha(f['local_path'])==f['sha256'],f['name']
        weights=inventory['input_weights']
        assert weights['backup_complete']
        for f in weights['files']:assert f['backup_status']=='verified' and sha(f['local_path'])==f['sha256']
        published_report=next(f for f in files if f['name']=='human_outputs/report.json')
        worker=read(published_report['local_path'])
        wall=(datetime.fromisoformat(saved['checked_at'])-datetime.fromisoformat(saved['submitted_at'])).total_seconds()
        records.append(dict(job=saved['job'],task=job['task'],account=saved['account'],
            ref=saved['ref'],version=1,status='COMPLETE',files=len(files),bytes=sum(f['size_bytes'] for f in files),
            inventory=binding(path),frozen_input_checkpoint_hashes=[f['sha256'] for f in weights['files']],
            submission_to_terminal_snapshot_seconds=wall,actual_worker_wall_seconds=worker['wall_seconds'],
            published_report=binding(published_report['local_path'])))
    assert sum(r['files'] for r in records)==1562
    assert sum(c['native_paths'] for c in bank['candidates'])==2520
    previous=BASE/'account_costs_after_input_compression_01.json'
    costs=copy.deepcopy(read(previous))
    for r in records:
        account=costs['accounts'][r['account']]
        assert not any(a['ref']==r['ref'] and a.get('version')==1 for a in account['attempts'])
        account['attempts'].append(dict(ref=r['ref'],version=1,status='COMPLETE',
            wall_seconds=r['submission_to_terminal_snapshot_seconds'],
            actual_worker_wall_seconds=r['actual_worker_wall_seconds'],
            submission_to_terminal_snapshot_seconds=r['submission_to_terminal_snapshot_seconds'],
            conservative_full_budget=False,budget_round=RUN,
            interpretation='Conservative submission-to-terminal upper bound; not exact Kaggle quota usage.',
            assigned_physical_GPU_devices=2,terminal_state=binding(terminal),published_report=r['published_report']))
        account['used_seconds']+=r['submission_to_terminal_snapshot_seconds']
        account['remaining_seconds']=None
    costs.update(recorded_at=now,prior_snapshot=binding(previous),latest_run=RUN,
        source='All four terminal exact-v1 records and SHA-verified published worker reports; all previous attempts retained.')
    cost_path=BASE/'account_costs_after_input_reliability_01.json'
    save_new(cost_path,costs)
    tasks={}
    for task,entry in report['tasks'].items():
        result=read(BASE/f'input_reliability_fit_01/{task}/result.json')
        tasks[task]=dict(human_rows=entry['human_rows'],native_repeats_per_new_setting=1,
            selected_settings_by_grouping=entry['selected_settings_by_grouping'],
            source_metrics=entry['source']['selected']['parametric']['metrics']['weighted'],
            separate_acceptance=entry['source']['selected']['parametric']['separate_acceptance'],
            source_comparison=entry['source']['comparison']['parametric'],
            invalid_calibrations=len(entry['invalid_calibrations']),
            saved_calibrations=2*sum(len(c['cases']) for c in result['contexts']),
            branch_expansion=False,human_fit_accepted=False)
    review=dict(schema='input_reliability_scientific_review_v1',recorded_at=now,status='reviewed_not_accepted_branch_closed',
        native_bank=binding(bank_path),human_comparison=binding(report_path),local_fit_ledger=binding(ledger_path),
        local_registration=binding(registration_path),retained_local_fit_seconds=ledger['retained_local_fit_seconds'],
        final_calibration_reserve_seconds_per_task=35.,preservation=records,
        all_published_payload_hashes_rechecked=True,all_frozen_input_weights_hashes_rechecked=True,
        published_files=sum(r['files'] for r in records),published_bytes=sum(r['bytes'] for r in records),
        actual_new_native_paths=2520,conditions=4,all_conditions_full_noisy_R1=True,
        independent_selection_contexts=20,TRAIN_calibrations_replayed=report['independent_TRAIN_review']['calibrations_replayed'],
        tasks=tasks,retained_cost_snapshot=binding(cost_path),
        findings=[
            'Only the three-class ramp is selected in one source fold; cumulative integration does not pass the ownTRAIN stability gate.',
            'Three-class paired R1 joint improvement is 1.3076 percent, below the branch expansion criterion and worse than the best previous reviewed pipeline.',
            'Neither four-class absolute-noise condition passes the ownTRAIN choice gate; no observer is fitted for a rejected candidate.',
            'Stop this temporal/absolute-noise branch; do not expand a parameter grid or relabel the R1 screen as R10 confirmation.',
            'Both tasks still fail required choice acceptance and fair no-image comparisons; goal remains active.'
        ],
        no_new_fits_by_this_tool=True,no_new_neural_runs_by_this_tool=True,new_SNN_training=False,
        raw_human_data_uploaded=False,human_fit_accepted=False,goal_complete=False,
        source_sha256=sha(__file__))
    save_new(output,review)
    save_new(ROOT/'research/INPUT_RELIABILITY_REVIEW_20261102.json',review)
    print(json.dumps(dict(status=review['status'],published_files=review['published_files'],
        actual_native_paths=2520,review=str(output),retained=review['retained_local_fit_seconds'])))


if __name__=='__main__':main()
