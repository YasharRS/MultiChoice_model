"""Prepare initial joint inputs/full-Wang configurations after a failed fixed-input phase."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write,sha
from behavioral.research.joint_search import initial,propose,BOUNDS,GAINS,CONTRASTS,WINDOWS,PARAMETER_ORDER
from bridge.evidence_capsule import EvidenceCapsule
from decision.extended import ExtendedCircuit


def prepare(round_id,part,bank,start=0,count=4,include_reference=False,history=(),control_prior=None):
    bank=Path(bank);manifest=read(bank/'manifest.json');root=ROOT.parent/'work/iterative_human_fit'/round_id
    output=root/('proposals_'+part+'.json')
    if output.exists():raise FileExistsError('Never replace joint proposals')
    if manifest['round_id']!=round_id or manifest['status']!='prepared' or not 1<=count<=4 or (not history and not 0<=start<=8-count) or (history and not 8<=start<=24-count):raise ValueError('Invalid prepared joint initial/Bayesian batch')
    result=dict(schema='joint_wang_candidates_v1',round_id=round_id,part=part,circuit_variant='extended_runtime_v2',
        evidence_manifest_sha256=sha(bank/'manifest.json'),parameter_order=PARAMETER_ORDER,search_bounds=BOUNDS.tolist(),
        input_search=dict(gain_range=GAINS,gain_scale='log',contrast=CONTRASTS,window_ms=WINDOWS),
        candidates_by_task={},reference_by_task={},histories={},sobol_rate_rejections={},sensory_parameters_fitted=True,snn_training=False,human_data_uploaded=False,
        surrogate_only_for_proposals=True,full_native_validation_required=True,
        trust_region_reason='Previous broad fixed-input points were quiescent or failed human CV. Keep a local six-parameter region around responsive original dynamics while jointly testing sensory strength and duration; no one-parameter causal attribution is claimed.')
    for task,entry in manifest['tasks'].items():
        capsule=EvidenceCapsule(bank,sha(bank/'manifest.json'),task,entry['checkpoint_sha256'])
        if history:
            reports=[];bindings=[];policy=None
            for stage in history:
                native=ROOT.parent/'work/kaggle_parallel_vision'/(round_id+'-'+stage)/'verified/comparison.json'
                proof=root/('gated_readouts_'+stage)/'comparison.json';verified=read(proof)
                fitted=root/'cpu'/task/stage/'result.json';fit=read(fitted);cv=fitted.parent/'coarse/comparison.json';data=read(cv)
                if read(native)['status']!='verified' or verified['status']!='verified' or verified['native_source_proof_sha256']!=sha(native) or not verified.get('joint_search') or not verified.get('require_preferred_control'):raise ValueError('Joint history needs its exact native and preferred-control proofs')
                current=dict(gates=verified['gate_fractions'],preferred=verified['preferred_control_rule'])
                if policy is None:policy=current
                elif policy!=current:raise ValueError('Joint acquisition changed its causal readout/control policy')
                if fit['status'] not in ('complete','no_fittable_circuit_candidate') or fit.get('bank_sha256',sha(proof))!=sha(proof) or data['binding']['bank_sha256']!=sha(proof):raise ValueError('Joint human CV/native lineage differs')
                endpoint=next(j for j in verified['jobs'] if j['task']==task)
                if sha(endpoint['endpoint_path'])!=endpoint['endpoint_sha256'] or data['binding']['endpoint_sha256']!=endpoint['endpoint_sha256']:raise ValueError('Joint acquisition endpoint payload changed')
                if data['binding'].get('threshold_eligibility')!=endpoint['threshold_eligibility']:raise ValueError('Joint human report changed its measured native control gate')
                jobs=ROOT/'dist/kaggle_parallel_vision'/(round_id+'-'+stage)/'jobs_manifest.json'
                if sha(jobs)!=read(native)['jobs_manifest_sha256']:raise ValueError('Joint native submission manifest changed')
                if any(j['evidence_origin_manifest_sha256']!=sha(bank/'manifest.json') for j in read(jobs)['jobs']):raise ValueError('Joint history changed its frozen sensory bank')
                reports.append(cv);bindings.append(dict(stage=stage,native_sha256=sha(native),gated_sha256=sha(proof),fit_sha256=sha(fitted),cv_sha256=sha(cv)))
            prior=[]
            if control_prior is not None:
                from behavioral.research.control_prior import load
                prior=load(control_prior,task)
            proposal=propose(reports,capsule,count,start,prior);selected=proposal['candidates'];result['histories'][task]=dict(source_bindings=bindings,proposal=proposal,
                nominal_control_prior_sha256=None if control_prior is None else sha(control_prior))
        else:
            candidates,rejected=initial(capsule);result['sobol_rate_rejections'][task]=rejected
            selected=candidates[start:start+count]
        reference=dict(id='original-circuit',evidence_case=manifest['reference_case'],gain=8.,contrast=1.,window_ms=1000.,circuit=ExtendedCircuit().to_dict())
        result['reference_by_task'][task]=dict(reference,mapping_sha256=capsule.cases[reference['evidence_case']]['mapping_sha256'])
        if include_reference:selected=[dict(reference,proposal='unchanged_previous_global_temporal_Wang_control')]+selected
        result['candidates_by_task'][task]=selected
    write(output,result);return output


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('round-id','part'):p.add_argument('--'+name,required=True)
    p.add_argument('--bank',type=Path,required=True);p.add_argument('--start',type=int,default=0);p.add_argument('--count',type=int,default=4);p.add_argument('--include-reference',action='store_true')
    p.add_argument('--history',nargs='*',default=[])
    p.add_argument('--control-prior',type=Path)
    a=p.parse_args();path=prepare(a.round_id,a.part,a.bank,a.start,a.count,a.include_reference,a.history,a.control_prior);print(json.dumps(dict(path=str(path.resolve()),sha256=sha(path))))
