"""Seal preserved human-head native paths and retain all previous GPU charges.

No optimization, submission or remote calls. Costs use a conservative terminal
snapshot interval and separately retain measured worker/notebook wall times;
none is presented as an exact account GPU-quota charge.
"""
import argparse,copy,hashlib,json,os,sys
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))


def native(path):
    p=str(Path(path).resolve())
    return '\\\\?\\'+p if os.name=='nt' and not p.startswith('\\\\?\\') else p


def sha(path):
    h=hashlib.sha256()
    with open(native(path),'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def read(path):
    with open(native(path),encoding='utf-8') as f:return json.load(f)


def binding(path):return dict(path=str(Path(path).resolve()),sha256=sha(path))


def save_new(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with open(native(path),'x',encoding='utf-8') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)


def seal(jobs,state,bank,prior_costs,output,costs_output):
    jobs,state,bank,prior_costs,output,costs_output=map(lambda p:Path(p).resolve(),(jobs,state,bank,prior_costs,output,costs_output))
    if output.exists() or costs_output.exists():raise FileExistsError('Keep original seals and do not charge a version twice')
    m,d,b=map(read,(jobs,state,bank));root=state.parent
    if (len(m['jobs'])!=1 or b['status']!='verified' or b['jobs_manifest_sha256']!=sha(jobs)
            or b['deployment_sha256']!=sha(state) or len(b['candidates'])!=4
            or any(c['native_paths']!=540 or c['native_repeats_per_image']!=1 for c in b['candidates'])):
        raise ValueError('Complete independently verified registered native transfer required')
    records=[]
    for job in m['jobs']:
        s=d['jobs'][job['job']];entry=next(x for x in b['jobs'] if x['ref']==s['ref'])
        if s['status']!='COMPLETE' or s['version_number']!=1 or s['ref']!=job['kernel_slug']:raise ValueError('Exact terminal v1 required')
        ip=root/'artifact_inventory'/(job['job']+'.json');i=read(ip)
        if (not i['backup_complete'] or i.get('errors') or entry['inventory_sha256']!=sha(ip)
                or i['ref']!=s['ref'] or i['version_number']!=1):raise ValueError('Complete immutable backup required')
        files=[f for f in i['files'] if f.get('currently_published')]
        if len(files)!=i['currently_published_files'] or len(files)!=i['downloaded_files']:raise ValueError('Published coverage differs')
        for f in files:
            if sha(f['local_path'])!=f['sha256'] or Path(native(f['local_path'])).stat().st_size!=f['size_bytes']:
                raise ValueError('Published payload bytes changed: '+f['name'])
        frozen=i['input_weights']
        if not frozen['backup_complete']:raise ValueError('Frozen checkpoint archive incomplete')
        hashes=[]
        for f in frozen['files']:
            if f['backup_status']!='verified' or sha(f['local_path'])!=f['sha256']:raise ValueError('Frozen input changed')
            hashes.append(f['sha256'])
        if not set(job['expected_checkpoint_sha256'].values()).issubset(hashes):raise ValueError('Actual frozen SNN checkpoint not preserved')
        worker=next(f for f in files if f['name']=='human_outputs/report.json');remote=next(f for f in files if f['name']=='remote_job_manifest.json')
        report,r=read(worker['local_path']),read(remote['local_path'])
        seconds=(datetime.fromisoformat(s['checked_at'])-datetime.fromisoformat(s['submitted_at'])).total_seconds()
        records.append(dict(ref=s['ref'],version=1,account=s['account'],status='COMPLETE',
            published_files=len(files),published_bytes=sum(f['size_bytes'] for f in files),inventory=binding(ip),
            frozen_input_hashes=hashes,worker_report=binding(worker['local_path']),
            worker_wall_seconds=report['wall_seconds'],notebook_wall_seconds=r.get('notebook_wall_seconds'),
            submission_to_terminal_snapshot_seconds=seconds))
    costs=copy.deepcopy(read(prior_costs))
    for row in records:
        account=costs['accounts'][row['account']]
        if any(a['ref']==row['ref'] and a.get('version')==row['version'] for a in account['attempts']):raise ValueError('Native version was already charged')
        account['attempts'].append(dict(ref=row['ref'],version=1,status='COMPLETE',wall_seconds=row['submission_to_terminal_snapshot_seconds'],
            actual_worker_wall_seconds=row['worker_wall_seconds'],notebook_wall_seconds=row['notebook_wall_seconds'],
            assigned_physical_GPU_devices=2,budget_round=m['run_id'],conservative_full_budget=False,
            interpretation='Conservative submission-to-terminal snapshot interval,not an exact GPU-quota charge',terminal_state=binding(state)))
        account['used_seconds']+=row['submission_to_terminal_snapshot_seconds'];account['remaining_seconds']=None
    now=datetime.now(timezone.utc).isoformat();costs.update(recorded_at=now,prior_snapshot=binding(prior_costs),latest_run=m['run_id'],all_prior_charges_retained=True)
    result=dict(schema='sealed_human_TRAIN_head_native_R1_v1',recorded_at=now,status='verified',
        native_bank=binding(bank),jobs_manifest=binding(jobs),terminal_state=binding(state),records=records,
        native_data_paths=2160,contexts=[c['context'] for c in b['candidates']],all_published_payloads_independently_rehashed=True,
        all_controls_eligible=all(c['readout_eligible'] for c in b['candidates']),
        final_R10_confirmation=False,fold_specific_pipeline_not_final_identity=True,new_human_fit_performed=False,
        goal_complete=False,source_sha256=sha(__file__))
    save_new(costs_output,costs);result['retained_account_costs']=binding(costs_output);save_new(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('jobs','state','bank','prior-costs','output','costs-output'):p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();r=seal(a.jobs,a.state,a.bank,a.prior_costs,a.output,a.costs_output)
    print(json.dumps(dict(status=r['status'],paths=r['native_data_paths'],all_controls_eligible=r['all_controls_eligible'])))
