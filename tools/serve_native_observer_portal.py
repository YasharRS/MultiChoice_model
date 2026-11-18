"""Serve the existing portal from exact observers, without duplicate Kaggle polls."""
from copy import deepcopy
from datetime import datetime,timezone
import argparse
import hashlib
import json
from pathlib import Path
from http.server import ThreadingHTTPServer
from tools.kaggle_research_portal import PortalHandler,PortalState


def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def stamp(value):return datetime.fromisoformat(value).timestamp()


def refresh(baseline,config,gate_path):
    value=deepcopy(baseline);now=datetime.now(timezone.utc);configured={j['ref']:j for j in config['jobs']}
    gate=read(gate_path) if gate_path.exists() else {}
    for account in value['accounts']:
        for row in account.get('jobs',[]):
            spec=configured.get(row['ref'])
            if spec:
                path=Path(spec['deployment']['path']);raw=path.read_bytes();doc=json.loads(raw)
                if hashlib.sha256(raw).hexdigest()!=spec['deployment']['sha256'] or doc['job']['kernel_slug']!=spec['ref']:
                    raise ValueError('Exact portal deployment changed')
                watch_path=path.with_name('watch.json');watch=read(watch_path) if watch_path.exists() else {}
                inv_path=path.parent/'artifact_inventory'/(doc['job']['job']+'.json')
                inv=read(inv_path) if inv_path.exists() else {}
                for data,key in [(watch,'version'),(inv,'version_number')]:
                    if data and (data.get('ref')!=row['ref'] or data.get(key)!=1):raise ValueError('Foreign local observation')
                if inv.get('session_status') in ('COMPLETE','ERROR','CANCEL_ACKNOWLEDGED'):
                    row.update(status=inv['session_status'],checked_at=inv.get('terminal_status_checked_at') or inv['checked_at'],
                        stage=f"{inv.get('downloaded_files',0)}/{inv.get('available_files',0)} published files preserved")
                elif watch.get('checked_at'):
                    row.update(status=watch['status'],checked_at=watch['checked_at'])
                row.update(source='Retained official exact-v1 observation; refreshed by the unique backup controller',latest_only=False)
                row['artifacts']=dict(verified_files=inv.get('downloaded_files'),bytes=inv.get('downloaded_bytes'),
                    available_files=inv.get('available_files'),backup_complete=inv.get('backup_complete',False))
                log=inv.get('live_log_backup',{}).get('manifest_path')
                if log and Path(log).is_file():
                    logs=read(log)
                    if logs.get('ref')!=row['ref'] or logs.get('version_number')!=1:raise ValueError('Foreign worker log')
                    for event in logs.get('events',[]):
                        for line in event.get('data','').splitlines():
                            for prefix in ('WANG_PROGRESS ','VISION_GPU '):
                                if not line.startswith(prefix):continue
                                try:record=json.loads(line[len(prefix):])
                                except ValueError:continue
                                if record.get('ref')!=row['ref'] or record.get('version_number')!=1:continue
                                if prefix=='WANG_PROGRESS ':
                                    done,total=record['batches_done'],record['batches_total']
                                    if not 0<=done<=total:raise ValueError('Invalid exact worker progress')
                                    row.update(phase=record['phase'],batches=dict(done=done,total=total,percent=100*done/total,
                                        source='retained_exact_worker_log',cached_data_batches=record['cached_data_batches'],fresh_data_batches_done=record['fresh_data_batches_done']))
                                    if row['status'] not in ('COMPLETE','ERROR','CANCEL_ACKNOWLEDGED'):row['stage']=f"{record['phase']} | {done}/{total} batches"
                                else:row['gpu']=dict(measured_at=record['measured_at'],devices=record['gpus'])
                row['cli']=None;row['error']=''
            elif row.get('status') in ('RUNNING','QUEUED','READ_ERROR'):
                row.update(status='UNKNOWN',source='Historical retained record; outside the three current exact observers')
            gpu=row.get('gpu') or {}
            if gpu.get('measured_at'):
                age=max(0,now.timestamp()-stamp(gpu['measured_at']));gpu.update(age_seconds=age,fresh=age<90 and row['status']=='RUNNING')
    value.update(updated_at=now.isoformat(),stage='پیگیری از مانیتور نسخه‌دقیق؛ بدون درخواست تکراری از پرتال')
    value.setdefault('feeds',{})['native_observer_transport']=dict(mode='retained_exact_SDK_observers',
        portal_API_calls=0,global_API_cooldown_seconds=max(0,gate.get('blocked_until_epoch',0)-now.timestamp()))
    return value


def main():
    p=argparse.ArgumentParser();p.add_argument('--directory',type=Path,required=True);p.add_argument('--baseline',type=Path,required=True)
    p.add_argument('--cache',type=Path,required=True);p.add_argument('--configuration',type=Path,required=True)
    p.add_argument('--API-gate',type=Path,required=True);p.add_argument('--port',type=int,default=8766)
    a=p.parse_args();baseline=read(a.baseline);config=read(a.configuration)
    a.cache.parent.mkdir(parents=True,exist_ok=True)
    state=PortalState(lambda:refresh(baseline,config,a.API_gate),20,a.cache)
    with ThreadingHTTPServer(('127.0.0.1',a.port),PortalHandler) as server:
        server.static_root=a.directory.resolve();server.portal_state=state
        print(f'Local observer portal http://127.0.0.1:{a.port}/?view=live',flush=True)
        state.start()
        try:server.serve_forever()
        finally:state.close()


if __name__=='__main__':main()
