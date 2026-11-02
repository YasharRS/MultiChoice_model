"""Retain exact submitted attempts and fresh quota; never infer quota from wall time."""
from pathlib import Path
from datetime import datetime,timezone
from concurrent.futures import ThreadPoolExecutor
import copy,hashlib,json,sys
ROOT=Path(__file__).resolve().parents[2]/'Multichoice_model';sys.path.insert(0,str(ROOT))
from tools.kaggle_parallel_vision import write_json,state_lock
from tools.kaggle_account_quota import query
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def bind(p):return dict(path=str(Path(p).resolve()),sha256=hashlib.sha256(Path(p).read_bytes()).hexdigest())
base=ROOT.parent/'work/pooled_human_fit_20261101';run='20261031t201300z-native-precision-20261102t212946z'
r=ROOT.parent/'work/kaggle_parallel_vision'/run;output=base/'account_costs_after_native_precision_01.json';assert not output.exists()
previous=base/'account_costs_after_drive_matched_native_01.json';old=read(previous);accounts=copy.deepcopy(old['accounts']);added=[]
jobs=read(ROOT/'dist/kaggle_parallel_vision'/run/'jobs_manifest.json')['jobs'];terminal=r/'terminal_deployment_01.json';state=read(terminal)
assert read(r/'native_controller.json')['status']=='native_bank_verified'
for job in jobs:
    entry=state['jobs'][job['job']];assert entry['status']=='COMPLETE' and entry['version_number']==1 and entry['ref']==job['kernel_slug']
    inv=read(r/'artifact_inventory'/(job['job']+'.json'));f=next(f for f in inv['files'] if f['name']=='human_outputs/report.json')
    assert bind(f['local_path'])['sha256']==f['sha256'];report=read(f['local_path'])
    elapsed=(datetime.fromisoformat(entry['checked_at'])-datetime.fromisoformat(entry['submitted_at'])).total_seconds();assert elapsed>0
    new=dict(account=job['account'],ref=entry['ref'],version=1,status='COMPLETE',wall_seconds=elapsed,
        actual_worker_wall_seconds=report['wall_seconds'],actual_worker_report=bind(f['local_path']),conservative_full_budget=False,
        budget_round=run,terminal_state=bind(terminal),assigned_physical_GPU_devices=2,not_an_exact_Kaggle_quota_charge=True,
        interpretation='Conservative submission-to-observed-terminal interval; actual worker wall and fresh official quota retained separately. No inherited template charge reattributed.')
    a=accounts[job['account']];assert not any((x.get('ref'),x.get('version'))==(new['ref'],1) for x in a['attempts'])
    a['used_seconds']+=elapsed;a['remaining_seconds']=None;a['attempts'].append(new);added.append(new)
with ThreadPoolExecutor(max_workers=6) as pool:
    pending=[pool.submit(query,j['account'],j['profile']) for j in jobs];quotas={}
    for j,future in zip(jobs,pending):
        try:quotas[j['account']]=future.result()
        except Exception as exc:quotas[j['account']]=dict(account=j['account'],profile=j['profile'],status='unavailable',error=type(exc).__name__,checked_at=datetime.now(timezone.utc).isoformat())
quota_path=r/'account_quota_after_control_01.json';assert not quota_path.exists();write_json(quota_path,quotas)
cache=ROOT.parent/'work/dashboard_live_20261031/account_gpu_quotas.json'
with state_lock(cache):
    value=read(cache) if cache.exists() else {};value.update(quotas);write_json(cache,value)
write_json(output,dict(schema='retained_account_costs_v1',recorded_at=datetime.now(timezone.utc).isoformat(),account_cap_seconds=None,
    accounts=accounts,prior_snapshot=bind(previous),all_historical_cost_snapshots=old.get('all_historical_cost_snapshots',[]),
    additional_deduplicated_terminal_attempts=added,all_prior_charges_retained=True,remaining_quota_not_inferred_from_costs=True,
    actual_quota_snapshot=bind(quota_path),new_native_bank=bind(r/'verified_01/comparison.json'),
    note='All six new exact-version terminal attempts added once; all previous ledgers/costs retained; fixed R3 precision question is not an unchanged failed scientific retry.'))
print(json.dumps(dict(status='charged_once',new_attempts=len(added),remaining_hours={a:q.get('remaining_hours') for a,q in quotas.items()})))
