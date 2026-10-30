"""Actual six-parameter Wang search with an immutable spike-evidence connector.

The connector and sensory gain/window/contrast are controls, not optimization
variables in this experiment. Human CV losses guide Bayesian proposals only;
every proposed point still requires the full native spiking simulation.
"""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,write,sha
from behavioral.research.extended_plan import PARAMETER_ORDER,BOUNDS
from behavioral.research.intrinsic_search import propose
from decision.extended import ExtendedCircuit


def prepare(round_id,part,bank,prior_comparison,*,start=0,count=4,history=(),include_default=False):
    bank,prior_comparison=map(Path,(bank,prior_comparison));destination=ROOT.parent/'work/iterative_human_fit'/round_id/('proposals_'+part+'.json')
    if destination.exists():raise FileExistsError('Inspect existing immutable intrinsic proposals')
    if not 1<=count<=4 or start<0 or (history and start+count>16) or (not history and start+count>8):raise ValueError('Eight Sobol then at most sixteen Bayesian points, four per stage')
    manifest=read(bank);previous=read(prior_comparison)
    if manifest['status']!='prepared' or manifest['human_data_included'] or manifest['test_training']:raise ValueError('Require fixed TRAIN-derived evidence')
    result=dict(schema='capsule_intrinsic_candidates_v1',round_id=round_id,part=part,circuit_variant='extended_runtime_v2',
        evidence_manifest_sha256=sha(bank),prior_comparison_sha256=sha(prior_comparison),parameter_order=PARAMETER_ORDER,search_bounds=BOUNDS.tolist(),
        candidates_by_task={},fixed_evidence_case={},histories={},surrogate_only_for_proposals=True,full_native_validation_required=True,
        sensory_parameters_fitted=False,snn_training=False,human_data_uploaded=False,reference_scope='Original Wang dynamics with the same fixed new connector')
    for task in ('3class','4class'):
        name='robust-linear_temporal'
        if name not in manifest['tasks'][task]['cases']:raise ValueError('Registered TRAIN-selected temporal connector missing')
        result['fixed_evidence_case'][task]=name
        sensory={key:previous['tasks'][task]['original']['setting'][key] for key in ('gain','contrast','window_ms')}
        if history:
            reports=[];bindings=[]
            for stage in history:
                root=ROOT.parent/'work/kaggle_parallel_vision'/(round_id+'-'+stage);proof=root/'verified/comparison.json'
                fitted=ROOT.parent/'work/iterative_human_fit'/round_id/'cpu'/task/stage/'result.json';fit=read(fitted)
                report=fitted.parent/'coarse/comparison.json';cv=read(report)
                if read(proof)['status']!='verified' or fit['status'] not in ('complete','no_fittable_circuit_candidate') or fit.get('bank_sha256',sha(proof))!=sha(proof):raise ValueError('Native/fitting history is incomplete')
                if cv['binding']['bank_sha256']!=sha(proof):raise ValueError('CV/native provenance differs')
                for row in cv['cases']:
                    if row['setting']['evidence_case']!=name or any(row['setting'][key]!=sensory[key] for key in sensory):raise ValueError('Cannot optimize Wang across changing sensory maps or input settings')
                reports.append(report);bindings.append(dict(stage=stage,proof_sha256=sha(proof),fit_sha256=sha(fitted),cv_sha256=sha(report)))
            proposal=propose(reports,count,start,'extended_runtime_v2')
            if sum(r['id']!='original-circuit' for r in proposal['history'])+count>24:raise ValueError('Twenty-four-point round limit exceeded')
            candidates=proposal['candidates'];result['histories'][task]=dict(source_bindings=bindings,proposal=proposal)
        else:
            from scipy.stats import qmc
            points=qmc.Sobol(6,scramble=True,seed=0).random_base2(3)[start:start+count]
            candidates=[dict(id=f'sobol-{i:02d}',circuit=ExtendedCircuit(**dict(zip(PARAMETER_ORDER,BOUNDS[:,0]+point*(BOUNDS[:,1]-BOUNDS[:,0])))).to_dict(),
                unit_point=point.tolist(),proposal='six_dimensional_Sobol_seed0') for i,point in enumerate(points,start)]
        candidates=[dict(c,evidence_case=name,**sensory) for c in candidates]
        if include_default:candidates.insert(0,dict(id='original-circuit',evidence_case=name,circuit=ExtendedCircuit().to_dict(),proposal='fixed_default_Wang_control',**sensory))
        result['candidates_by_task'][task]=candidates
    write(destination,result);return destination


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('round-id','part'):p.add_argument('--'+name,required=True)
    for name in ('bank','prior-comparison'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--start',type=int,default=0);p.add_argument('--count',type=int,default=4);p.add_argument('--history',nargs='*',default=[]);p.add_argument('--include-default',action='store_true')
    a=p.parse_args();path=prepare(a.round_id,a.part,a.bank,a.prior_comparison,start=a.start,count=a.count,history=a.history,include_default=a.include_default)
    print(json.dumps(dict(proposals=str(path.resolve()),sha256=sha(path),six_intrinsic_parameters=True,sensory_fixed=True)))
