"""Retain noisy-TRAIN spatial information using already verified published events."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.sparse import csr_matrix,vstack,save_npz
from behavioral.pilot.common import read,write,sha
from tools.collect_kaggle_wang_results import Inventory


def materialize(jobs,state,parent_proof,output,tasks=None):
    jobs,state,parent_proof,output=map(Path,(jobs,state,parent_proof,output))
    if output.exists():raise FileExistsError('Alternate TRAIN designs are immutable')
    old=read(parent_proof);manifest=read(jobs);deployment=read(state);job=manifest['jobs'][0]
    inv=Inventory(state.parent/'artifact_inventory'/(job['job']+'.json'),job,deployment['jobs'][job['job']],state.parent)
    if old['status']!='verified' or old['inventory_sha256']!=sha(inv.path) or not inv.value['backup_complete']:raise ValueError('Complete unchanged parent verification required')
    output.mkdir(parents=True);report=dict(old,parent_verification_sha256=sha(parent_proof),verifier_code_sha256=sha(__file__),tasks={},
        note='Spatially expanded source-grouped TRAIN design; no new SNN extraction or human/TEST training')
    for task,entry in old['tasks'].items():
        if tasks is not None and task not in tasks:continue
        if entry['representation']=='regional_sum':report['tasks'][task]=entry;continue
        if entry['representation']!='global_sum':raise ValueError('Unexpected original TRAIN representation')
        prefix='research_outputs/noisy_train/'+task+'/';raw=inv.json(prefix+'cache_manifest.json');thresholds=sorted(map(float,entry['designs']))
        if thresholds!=sorted(raw['thresholds']):raise ValueError('Verified TRAIN activation thresholds differ')
        times={t:[] for t in thresholds};totals={t:[] for t in thresholds}
        offset=0
        for chunk in raw['chunks']:
            if chunk['start']!=offset:raise ValueError('TRAIN chunk gap')
            path=inv.bound(prefix+chunk['array'],chunk);n=chunk['stop']-offset
            with np.load(path,allow_pickle=False) as a:
                for t in thresholds:
                    stem='t'+f'{t:g}'.replace('.','p')+'_';regions=a[stem+'regional_sum'];g=a[stem+'global_sum']
                    if regions.shape!=(n,30,400,3,3) or not np.array_equal(regions.sum(axis=(-2,-1)),g):raise ValueError('Regional partition/count mismatch')
                    x=regions.reshape(n,30,3600);times[t].append(csr_matrix(x.reshape(n*30,3600),dtype=np.uint16));totals[t].append(csr_matrix(x.sum(axis=1),dtype=np.uint16))
            offset=chunk['stop']
        if offset!=entry['n']:raise ValueError('Incomplete alternate TRAIN coverage')
        folder=output/task;folder.mkdir();designs={}
        for t in thresholds:
            designs[str(float(t))]={}
            for name,blocks in (('times',times[t]),('totals',totals[t])):
                x=vstack(blocks,format='csr');path=folder/f't{t:g}_{name}.npz';save_npz(path,x)
                designs[str(float(t))][name]=dict(path=str(path.resolve()),sha256=sha(path),shape=list(x.shape),nnz=int(x.nnz))
        report['tasks'][task]=dict(entry,representation='regional_sum',designs=designs)
    write(output/'comparison.json',report);return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('jobs','state','parent-proof','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--tasks',nargs='+',choices=('3class','4class'))
    a=p.parse_args();r=materialize(a.jobs,a.state,a.parent_proof,a.output,a.tasks);print(json.dumps(dict(status=r['status'],tasks={t:e['representation'] for t,e in r['tasks'].items()})))
