"""Wait for one exact published threshold job, then independently verify it."""
from __future__ import annotations
import argparse,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write


def main(a):
    manifest=read(a.jobs);job=manifest['jobs'][0];started=time.monotonic();marker=a.state.parent/'postprocess.json'
    output=a.state.parent/'verified'
    try:
        while time.monotonic()-started<a.seconds:
            state=read(a.state);saved=state['jobs'][job['job']]
            if saved.get('status') in ('ERROR','CANCELLED','CANCEL_ACKNOWLEDGED'):raise ValueError('Native threshold job failed; retained outputs require review')
            inventory=a.state.parent/'artifact_inventory'/(job['job']+'.json')
            ready=saved.get('status')=='COMPLETE' and saved.get('ref')==job['kernel_slug'] and saved.get('version_number')==1
            if ready and inventory.is_file() and read(inventory).get('backup_complete'):break
            write(marker,dict(status='waiting',phase='exact_version_and_full_backup',elapsed_seconds=time.monotonic()-started));time.sleep(30)
        else:raise TimeoutError('Observation window ended; no remote changes or retries')
        if output.exists():raise FileExistsError('Existing verification must be reviewed, not overwritten')
        write(marker,dict(status='running',phase='independent_threshold_reference_verification'))
        subprocess.run([sys.executable,str(ROOT/'tools/collect_frozen_thresholds.py'),'--jobs',str(a.jobs),'--state',str(a.state),'--output',str(output)],check=True,timeout=900)
        write(marker,dict(status='complete',phase='verified_original_weights_threshold_cache',proof=str((output/'comparison.json').resolve())));return 0
    except Exception as exc:
        write(marker,dict(status='needs_review',phase='stopped_without_retry',error=type(exc).__name__+': '+str(exc)));raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--jobs',type=Path,required=True);p.add_argument('--state',type=Path,required=True);p.add_argument('--seconds',type=int,default=6000)
    raise SystemExit(main(p.parse_args()))
