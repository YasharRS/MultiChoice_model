"""Preserve all published TRAIN caches, then validate complete tasks independently."""
from __future__ import annotations
import argparse,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write


def main(a):
    job=read(a.jobs)['jobs'][0];started=time.monotonic();marker=a.state.parent/'postprocess.json';output=a.state.parent/'verified'
    try:
        while time.monotonic()-started<a.seconds:
            saved=read(a.state)['jobs'][job['job']];inventory=a.state.parent/'artifact_inventory'/(job['job']+'.json')
            terminal=saved.get('status') in ('COMPLETE','ERROR') and saved.get('ref')==job['kernel_slug'] and saved.get('version_number')==1
            if terminal and inventory.is_file() and read(inventory).get('backup_complete'):break
            write(marker,dict(status='waiting',phase='exact_version_and_full_backup',elapsed_seconds=time.monotonic()-started));time.sleep(30)
        else:raise TimeoutError('Observation timeout; no remote changes/retries')
        if output.exists():raise FileExistsError('Existing verification must be reviewed')
        write(marker,dict(status='running',phase='independent_train_verification_and_sparse_materialization'))
        collector='collect_activation_test.py' if a.kind=='activation-test' else 'collect_noisy_visual_train.py'
        subprocess.run([sys.executable,str(ROOT/'tools'/collector),'--jobs',str(a.jobs),'--state',str(a.state),'--output',str(output)],check=True,timeout=900)
        proof=read(output/'comparison.json');write(marker,dict(status='complete' if proof['status']=='verified' else 'needs_review',
            phase='augmented_train_cache_validation',proof=str((output/'comparison.json').resolve()),tasks={k:v['status'] for k,v in proof['tasks'].items()}));return 0
    except Exception as exc:
        write(marker,dict(status='needs_review',phase='stopped_without_retry',error=type(exc).__name__+': '+str(exc)));raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--jobs',type=Path,required=True);p.add_argument('--state',type=Path,required=True);p.add_argument('--seconds',type=int,default=6000);p.add_argument('--kind',choices=('noisy-train','activation-test'),default='noisy-train')
    raise SystemExit(main(p.parse_args()))
