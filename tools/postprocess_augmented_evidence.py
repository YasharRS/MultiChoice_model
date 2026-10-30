"""Wait for converged TRAIN selections, then prepare and validate native sensory inputs once."""
from __future__ import annotations
import argparse,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write,sha
from bridge.evidence_capsule import EvidenceCapsule


def main(a):
    base=ROOT.parent/'work/iterative_human_fit'/a.round_id;marker=base/'augmented_evidence_preparation.json';output=base/'augmented_connector_evidence';started=time.monotonic()
    try:
        expected=[base/'augmented_connectors'/t/'comparison.json' for t in ('3class','4class')]
        expected.extend(base/'temporal_connectors'/t/'comparison.json' for t in a.temporal_tasks)
        while time.monotonic()-started<a.seconds:
            statuses={str(p):read(p).get('status') if p.is_file() else 'waiting' for p in expected}
            if any(s in ('partial_budget','needs_review') for s in statuses.values()):raise ValueError('Inspect incomplete TRAIN CV before preparing evidence')
            if all(s=='complete' for s in statuses.values()):break
            write(marker,dict(status='waiting',phase='converged_train_selection',inputs=statuses,elapsed_seconds=time.monotonic()-started));time.sleep(20)
        else:raise TimeoutError('TRAIN CV observation window ended; existing workers unchanged')
        if output.exists():raise FileExistsError('Review an existing immutable bank instead of recreating it')
        write(marker,dict(status='running',phase='prepare_locked_spike_evidence'))
        with (base/'augmented_evidence_preparation.log').open('x') as stream:
            subprocess.run([sys.executable,'-u',str(ROOT/'tools/prepare_augmented_evidence.py'),'--round-id',a.round_id,'--output',str(output),
                '--temporal-tasks',*a.temporal_tasks],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=True,timeout=600)
        manifest=read(output/'manifest.json');checks={}
        for task,entry in manifest['tasks'].items():
            capsule=EvidenceCapsule(output,sha(output/'manifest.json'),task,entry['checkpoint_sha256'])
            checks[task]=dict(cases=list(capsule.cases),clean_images=len(capsule.samples['test_clean']),noisy_images=len(capsule.samples['test_noisy']))
        write(marker,dict(status='complete',phase='native_evidence_ready',manifest=str((output/'manifest.json').resolve()),manifest_sha256=sha(output/'manifest.json'),
            tasks=checks,wang_simulated=False,human_fitted=False));return 0
    except Exception as exc:
        write(marker,dict(status='needs_review',phase='stopped_without_retry',error=type(exc).__name__+': '+str(exc)));raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--round-id',required=True);p.add_argument('--temporal-tasks',nargs='*',choices=('3class','4class'),default=[])
    p.add_argument('--seconds',type=int,default=3600);raise SystemExit(main(p.parse_args()))
