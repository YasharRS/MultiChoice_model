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


def fixed_inputs(manifest,previous,sensory_spec=None):
    if sensory_spec is None:
        if manifest.get('sensory_family')=='frozen_gray_activation':raise ValueError('The activation branch needs explicit, locked sensory controls')
        return {task:dict(evidence_case='robust-linear_temporal',**{key:previous['tasks'][task]['original']['setting'][key] for key in ('gain','contrast','window_ms')}) for task in ('3class','4class')}
    spec=read(sensory_spec)
    if spec['schema']!='fixed_wang_sensory_controls_v1' or spec['parameters_fitted'] or spec['evidence_manifest_sha256']!=manifest['_manifest_sha256'] or set(spec['tasks'])!={'3class','4class'}:raise ValueError('Explicit sensory control identity differs')
    for task,setting in spec['tasks'].items():
        if set(setting)!=set(('evidence_case','gain','contrast','window_ms')) or setting['evidence_case'] not in manifest['tasks'][task]['cases']:raise ValueError('Fixed sensory case missing or parameters ambiguous')
        if not np.isfinite(setting['gain']) or setting['gain']<=0 or setting['contrast'] not in (1,1.5,2,3) or setting['window_ms'] not in (250,500,1000,1500):raise ValueError('Invalid fixed sensory controls')
    return spec['tasks']


def prepare(round_id,part,bank,prior_comparison,*,start=0,count=4,history=(),include_default=False,sensory_spec=None,profiled_history=None):
    bank,prior_comparison=map(Path,(bank,prior_comparison));destination=ROOT.parent/'work/iterative_human_fit'/round_id/('proposals_'+part+'.json')
    if destination.exists():raise FileExistsError('Inspect existing immutable intrinsic proposals')
    if not 1<=count<=4 or start<0 or (history and start+count>16) or (not history and start+count>8):raise ValueError('Eight Sobol then at most sixteen Bayesian points, four per stage')
    manifest=read(bank);previous=read(prior_comparison);manifest['_manifest_sha256']=sha(bank)
    review_root=ROOT.parent/'work/iterative_human_fit'/round_id
    for review_path in (review_root/'fixed_evidence_search_review.json',review_root/('fixed_evidence_review_'+sha(bank)[:12]+'.json')):
        if not review_path.exists():continue
        review=read(review_path)
        if review.get('stop_further_proposals') and review.get('evidence_manifest_sha256')==sha(bank) and part not in review.get('allowed_existing_stages',[]):
            raise ValueError('Scientific review stopped further proposals for this fixed evidence bank; '+review.get('reason','finish/preserve submitted stages and review the stronger TRAIN-derived input branch'))
    if manifest['status']!='prepared' or manifest['human_data_included'] or manifest['test_training']:raise ValueError('Require fixed TRAIN-derived evidence')
    inputs=fixed_inputs(manifest,previous,sensory_spec)
    profiled=None if profiled_history is None else read(profiled_history)
    if profiled is not None:
        from behavioral.research.gated_readout import GATE_FRACTIONS
        if not history or profiled['schema']!='profiled_wang_search_history_v1' or profiled['round_id']!=round_id or profiled['stages']!=list(history) or profiled['evidence_manifest_sha256']!=sha(bank) or profiled['gate_fractions']!=list(GATE_FRACTIONS):raise ValueError('Profiled readout search history identity differs')
    result=dict(schema='capsule_intrinsic_candidates_v1',round_id=round_id,part=part,circuit_variant='extended_runtime_v2',
        evidence_manifest_sha256=sha(bank),prior_comparison_sha256=sha(prior_comparison),parameter_order=PARAMETER_ORDER,search_bounds=BOUNDS.tolist(),
        candidates_by_task={},fixed_evidence_case={},histories={},surrogate_only_for_proposals=True,full_native_validation_required=True,
        sensory_parameters_fitted=False,snn_training=False,human_data_uploaded=False,reference_scope='Original Wang dynamics with the same fixed new connector',
        fixed_sensory_settings=inputs,sensory_control_spec_sha256=None if sensory_spec is None else sha(sensory_spec),
        sensory_control_spec_path=None if sensory_spec is None else str(Path(sensory_spec).resolve()))
    if profiled is not None:result['profiled_readout_history']=dict(path=str(Path(profiled_history).resolve()),sha256=sha(profiled_history),acquisition_only=True)
    for task in ('3class','4class'):
        name=inputs[task]['evidence_case']
        if name not in manifest['tasks'][task]['cases']:raise ValueError('Registered TRAIN-selected temporal connector missing')
        result['fixed_evidence_case'][task]=name
        sensory={key:inputs[task][key] for key in ('gain','contrast','window_ms')}
        if history:
            reports=[];bindings=[]
            for stage in history:
                root=ROOT.parent/'work/kaggle_parallel_vision'/(round_id+'-'+stage);proof=root/'verified/comparison.json'
                fitted=ROOT.parent/'work/iterative_human_fit'/round_id/'cpu'/task/stage/'result.json';fit=read(fitted)
                report=fitted.parent/'coarse/comparison.json';cv=read(report)
                if read(proof)['status']!='verified' or fit['status'] not in ('complete','no_fittable_circuit_candidate') or fit.get('bank_sha256',sha(proof))!=sha(proof):raise ValueError('Native/fitting history is incomplete')
                if cv['binding']['bank_sha256']!=sha(proof):raise ValueError('CV/native provenance differs')
                if profiled is not None:
                    entry=profiled['tasks'][task][stage]
                    for key in ('report','coarse','fit','native_proof','gated_proof'):
                        if sha(entry[key])!=entry[key+'_sha256']:raise ValueError('Profiled history source changed')
                    derived=read(entry['gated_proof'])
                    if entry['native_proof_sha256']!=sha(proof) or derived['native_source_proof_sha256']!=sha(proof):raise ValueError('Profiled/native circuit lineage differs')
                    report=Path(entry['report']);cv=read(report)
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
    p.add_argument('--start',type=int,default=0);p.add_argument('--count',type=int,default=4);p.add_argument('--history',nargs='*',default=[]);p.add_argument('--include-default',action='store_true');p.add_argument('--sensory-spec',type=Path)
    p.add_argument('--profiled-history',type=Path)
    a=p.parse_args();path=prepare(a.round_id,a.part,a.bank,a.prior_comparison,start=a.start,count=a.count,history=a.history,include_default=a.include_default,sensory_spec=a.sensory_spec,profiled_history=a.profiled_history)
    print(json.dumps(dict(proposals=str(path.resolve()),sha256=sha(path),six_intrinsic_parameters=True,sensory_fixed=True)))
