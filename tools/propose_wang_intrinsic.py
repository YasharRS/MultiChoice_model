"""Task-specific Bayesian batches from preserved, verified native CV histories."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write,sha
from behavioral.research.intrinsic_search import propose


def prepare(round_id,parts,next_part,count=4,start_index=0,variant='extended_runtime_v2'):
    if not 1<=count<=4 or not 0<=start_index<=16-count:raise ValueError('At most sixteen Bayesian candidates, four per batch')
    root=ROOT.parent/'work/iterative_human_fit'/round_id
    destination=root/('proposals_'+next_part+'.json')
    if destination.exists():raise FileExistsError('An existing candidate proposal is immutable')
    result=dict(schema='intrinsic_candidates_v1',circuit_variant=variant,candidates_by_task={},histories={},
        surrogate_only_for_proposals=True,full_native_validation_required=True,human_data_uploaded=False)
    for task in ('3class','4class'):
        reports=[];bindings=[]
        for part in parts:
            stage=ROOT.parent/'work/kaggle_parallel_vision'/(round_id+'-'+part)
            proof=stage/'verified/comparison.json';native=read(proof)
            fit=root/'cpu'/task/part/'result.json';fitted=read(fit)
            if native['status']!='verified' or fitted['status'] not in ('complete','no_fittable_circuit_candidate'):
                raise ValueError('Every previous stage must finish native verification and local fitting')
            if fitted.get('bank_sha256',sha(proof))!=sha(proof):raise ValueError('Fitting and verified neural bank differ')
            report=root/'cpu'/task/part/'coarse/comparison.json'
            cv=read(report)
            if not cv.get('cases'):raise ValueError('Search stage has no measured calibration cases')
            if cv['binding']['bank_sha256']!=sha(proof):raise ValueError('CV history is not bound to the verified native bank')
            reports.append(report);bindings.append(dict(part=part,proof_sha256=sha(proof),fit_sha256=sha(fit),cv_sha256=sha(report)))
        proposed=propose(reports,count,start_index,variant)
        attempted=sum(r['id']!='original-circuit' for r in proposed['history'])
        if attempted+count>24:raise ValueError('Round cap of 24 nonreference circuit candidates exceeded')
        result['candidates_by_task'][task]=proposed['candidates']
        result['histories'][task]=dict(proposed,source_bindings=bindings)
    write(destination,result);return destination


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--round-id',required=True);p.add_argument('--parts',nargs='+',required=True);p.add_argument('--next-part',required=True)
    p.add_argument('--count',type=int,default=4);p.add_argument('--start-index',type=int,default=0)
    p.add_argument('--variant',choices=('core_runtime_v1','extended_runtime_v2'),default='extended_runtime_v2')
    a=p.parse_args();path=prepare(a.round_id,a.parts,a.next_part,a.count,a.start_index,a.variant)
    print(json.dumps(dict(proposals=str(path.resolve()),sha256=sha(path),full_native_validation_required=True)))
