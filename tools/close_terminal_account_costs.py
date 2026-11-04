"""Close exact terminal attempts once, preserving all prior charges and quotas.

Wall intervals are conservative observation bounds, not Kaggle billing. This
tool never submits or fits. Each batch's available payloads are rehashed first.
"""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
from pathlib import Path
import argparse
import copy
import json
import sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.kaggle_parallel_vision import write_json,state_lock
from tools.kaggle_account_quota import query
from tools.vision_artifacts import _io_path,sha256_file


def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def bind(p):return dict(path=str(Path(p).resolve()),sha256=sha256_file(p))


def close(batches,previous,output):
    previous,output=Path(previous).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every cost closure; no double charging')
    old=read(previous)
    if old.get('account_cap_seconds') is not None:raise ValueError('Use the authoritative uncapped carried ledger')
    accounts=copy.deepcopy(old['accounts']);added=[];skipped=[];receipts=[];profiles={};files=total_bytes=0
    for manifest_path,terminal_path in batches:
        manifest_path,terminal_path=Path(manifest_path).resolve(),Path(terminal_path).resolve()
        manifest,state=read(manifest_path),read(terminal_path);root=terminal_path.parent
        if manifest['run_id']!=state['run_id']:raise ValueError('Run/terminal identity differs')
        for job in manifest['jobs']:
            saved=state['jobs'][job['job']]
            if saved.get('version_number')!=1 or saved.get('ref')!=job['kernel_slug'] or saved['status'] not in ('COMPLETE','ERROR','CANCEL_ACKNOWLEDGED','CANCELLED'):
                raise ValueError('Only exact known terminal versions may be closed')
            path=root/'artifact_inventory'/(job['job']+'.json');inv=read(path)
            if not inv.get('backup_complete') or inv.get('ref')!=saved['ref'] or inv.get('version_number')!=1:
                raise ValueError('Preserve every available output before cost closure')
            report=None
            for item in inv['files']:
                location=Path(item['local_path']).resolve()
                if (not location.is_relative_to(root) or item['backup_status'] not in ('downloaded','verified')
                        or _io_path(location).stat().st_size!=item['downloaded_bytes']
                        or sha256_file(location)!=item['sha256']):raise ValueError('Published payload scope/bytes/hash differs')
                files+=1;total_bytes+=item['downloaded_bytes']
                if item['name']=='human_outputs/report.json':report=location
            account=accounts[job['account']];profiles[job['account']]=job['profile']
            identity=(saved['ref'],1)
            if any((v.get('ref'),v.get('version'))==identity for v in account['attempts']):
                skipped.append(dict(ref=saved['ref'],version=1));continue
            seconds=(datetime.fromisoformat(saved['checked_at'])-datetime.fromisoformat(saved['submitted_at'])).total_seconds()
            if seconds<0:raise ValueError('Terminal observation predates submission')
            item=dict(account=job['account'],ref=saved['ref'],version=1,status=saved['status'],wall_seconds=seconds,
                actual_worker_wall_seconds=read(report).get('wall_seconds') if report else None,
                actual_worker_report=bind(report) if report else None,budget_round=manifest['run_id'],
                terminal_state=bind(terminal_path),assigned_physical_GPU_devices=job.get('required_GPU_workers',2),
                not_an_exact_Kaggle_quota_charge=True,
                interpretation='Submission to frozen terminal observation upper bound; worker wall and official quota are separate measurements.')
            account['attempts'].append(item);account['used_seconds']+=seconds;account['remaining_seconds']=None;added.append(item)
            receipts.append(dict(ref=saved['ref'],inventory=bind(path)))
    quotas={}
    with ThreadPoolExecutor(max_workers=min(6,len(profiles))) as pool:
        pending={name:pool.submit(query,name,profile) for name,profile in profiles.items()}
        for name,future in pending.items():
            try:quotas[name]=future.result()
            except Exception as exc:quotas[name]=dict(account=name,profile=profiles[name],status='unavailable',error=type(exc).__name__)
    result=dict(schema='retained_account_costs_v1',recorded_at=datetime.now(timezone.utc).isoformat(),
        account_cap_seconds=None,accounts=accounts,prior_snapshot=bind(previous),
        all_historical_cost_snapshots=old.get('all_historical_cost_snapshots',[]),
        additional_deduplicated_terminal_attempts=added,already_charged_not_added=skipped,
        all_prior_charges_retained=True,remaining_quota_not_inferred_from_costs=True,actual_quota_snapshot=quotas,
        independent_published_rehash=dict(files=files,bytes=total_bytes,inventories=receipts),
        source_sha256={Path(__file__).relative_to(ROOT).as_posix():sha256_file(__file__)},
        human_fit_accepted=False,goal_complete=False)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batch',nargs=2,action='append',required=True,metavar=('MANIFEST','TERMINAL'))
    for name in ('previous','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    with state_lock(a.output):r=close(a.batch,a.previous,a.output)
    print(json.dumps(dict(status='charged_once',new_attempts=len(r['additional_deduplicated_terminal_attempts']),files=r['independent_published_rehash']['files'])))
