"""Close adaptive native preservation/costs; all prior charges remain, quota separate."""
from pathlib import Path
from datetime import datetime,timezone
from concurrent.futures import ThreadPoolExecutor
import argparse,copy,hashlib,json,sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.kaggle_parallel_vision import write_json,state_lock
from tools.kaggle_account_quota import query
from tools.vision_artifacts import _io_path

RUN='20261031t201300z-wang-gp-f1-20261103t022656z'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with _io_path(Path(p)).open('rb') as f:
        for part in iter(lambda:f.read(1024*1024),b''):h.update(part)
    return h.hexdigest()
def bind(p):return dict(path=str(Path(p).resolve()),sha256=sha(p))

def close(output):
    output=Path(output).resolve();run=ROOT.parent/'work/kaggle_parallel_vision'/RUN
    if output.exists():raise FileExistsError('Never double charge a closed run')
    bank=read(run/'verified_01/comparison.json');manifest=read(ROOT/'dist/kaggle_parallel_vision'/RUN/'jobs_manifest.json');state=read(run/'terminal_deployment_01.json')
    if read(run/'native_controller.json')['status']!='native_bank_verified' or bank['status']!='verified' or bank.get('schema')!='native_Wang_context_GP_bank_v29' or bank['native_data_paths']!=9000 or len(bank['physical_candidates'])!=14 or len(bank['logical_context_views'])!=20:raise ValueError('Complete independently verified owned adaptive bank required')
    previous=ROOT.parent/'work/pooled_human_fit_20261103_v29/account_costs_after_Wang_BO_initial_01.json';old=read(previous);accounts=copy.deepcopy(old['accounts']);added=[];files=total=0
    for job in manifest['jobs']:
        s=state['jobs'][job['job']];inv=read(run/'artifact_inventory'/(job['job']+'.json'))
        if s['status']!='COMPLETE' or s['ref']!=job['kernel_slug'] or s['version_number']!=1 or not inv['backup_complete']:raise ValueError('Exact terminal/preservation identity differs')
        for f in inv['files']:
            p=Path(f['local_path']).resolve()
            if not p.is_relative_to(run.resolve()) or sha(p)!=f['sha256'] or _io_path(p).stat().st_size!=f['downloaded_bytes']:raise ValueError('Published payload preservation changed')
            files+=1;total+=f['downloaded_bytes']
        report_spec=next(f for f in inv['files'] if f['name']=='human_outputs/report.json');report=read(report_spec['local_path'])
        seconds=(datetime.fromisoformat(s['checked_at'])-datetime.fromisoformat(s['submitted_at'])).total_seconds()
        if seconds<=0:raise ValueError('Invalid observed runtime interval')
        item=dict(account=job['account'],ref=s['ref'],version=1,status='COMPLETE',wall_seconds=seconds,
            actual_worker_wall_seconds=report['wall_seconds'],actual_worker_report=bind(report_spec['local_path']),
            assigned_physical_GPU_devices=2,not_an_exact_Kaggle_quota_charge=True,conservative_full_budget=False,
            terminal_observation_kind='last_checked_terminal_snapshot_upper_bound_not_first_completion_or_billing',
            budget_round=RUN,terminal_state=bind(run/'terminal_deployment_01.json'),
            interpretation='Conservative submission-to-last-terminal-snapshot interval; can include later monitor/preservation wait. Actual worker wall and fresh official remaining quota are separate. All prior costs remain.')
        account=accounts[job['account']]
        if any((a.get('ref'),a.get('version'))==(item['ref'],1) for a in account['attempts']):raise ValueError('Submitted attempt already charged')
        account['attempts'].append(item);account['used_seconds']+=seconds;account['remaining_seconds']=None;added.append(item)
    if not files or len(added)!=6:raise ValueError('All six published output inventories must be rehashed')
    qp=run/'account_quota_after_adaptive_01.json'
    if qp.exists():
        quotas=read(qp)
        if set(quotas)!={j['account'] for j in manifest['jobs']} or any(quotas[j['account']]['profile']!=j['profile'] for j in manifest['jobs']):raise ValueError('Preserved official quota identity differs')
    else:
        with ThreadPoolExecutor(max_workers=6) as pool:
            futures=[pool.submit(query,j['account'],j['profile']) for j in manifest['jobs']];quotas={}
            for job,future in zip(manifest['jobs'],futures):
                try:quotas[job['account']]=future.result()
                except Exception as exc:quotas[job['account']]=dict(account=job['account'],profile=job['profile'],status='unavailable',error=type(exc).__name__,checked_at=datetime.now(timezone.utc).isoformat())
        write_json(qp,quotas)
    cache=ROOT.parent/'work/dashboard_live_20261031/account_gpu_quotas.json';cache_status='updated'
    try:
        with state_lock(cache):
            value=read(cache) if cache.exists() else {}
            for account,new in quotas.items():
                if new.get('checked_at','')>=value.get(account,{}).get('checked_at',''):value[account]=new
            write_json(cache,value)
    except RuntimeError:cache_status='busy_viewer_keeps_its_own_official_refresh; preserved_snapshot_not_lost'
    result=dict(schema='retained_account_costs_v1',recorded_at=datetime.now(timezone.utc).isoformat(),account_cap_seconds=None,accounts=accounts,
        prior_snapshot=bind(previous),all_historical_cost_snapshots=old.get('all_historical_cost_snapshots',[]),additional_deduplicated_terminal_attempts=added,
        all_prior_charges_retained=True,remaining_quota_not_inferred_from_costs=True,actual_quota_snapshot=bind(qp),new_native_bank=bind(run/'verified_01/comparison.json'),
        independent_published_rehash=dict(files=files,bytes=total,status='verified_every_available_payload'),dashboard_quota_cache_status=cache_status,source_sha256=sha(__file__))
    write_json(output,result);return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=close(a.output);print(json.dumps(dict(status='charged_once',attempts=len(r['additional_deduplicated_terminal_attempts']),preserved=r['independent_published_rehash'])))
