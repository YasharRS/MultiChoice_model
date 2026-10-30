"""Derive causal readout candidates from verified raw counts; no new neural paths."""
from __future__ import annotations
import argparse,json,os,sys
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,write,sha,THRESHOLDS
from behavioral.pilot.fitting import read_endpoints
from behavioral.research.gated_readout import gated_readout,GATE_FRACTIONS
from decision.readout import causal_rates
from behavioral.research.control_eligibility import preferred_response
from tools.collect_kaggle_wang_results import Inventory


def build(jobs,state,proof,output,require_preferred=False):
    jobs,state,proof,output=map(Path,(jobs,state,proof,output))
    if output.exists():raise FileExistsError('Derived native readout banks are immutable')
    manifest=read(jobs);deployment=read(state);bank=read(proof)
    if bank['status']!='verified' or bank['jobs_manifest_sha256']!=sha(jobs):raise ValueError('Verified exact native bank required')
    output.mkdir(parents=True);result=dict(schema='verified_gated_wang_readout_bank_v1',status='preparing',cohort_sha256=bank['cohort_sha256'],
        jobs=[],native_source_proof=str(proof.resolve()),native_source_proof_sha256=sha(proof),gate_fractions=GATE_FRACTIONS,
        code_sha256=sha(Path(__file__).parents[1]/'behavioral/research/gated_readout.py'),new_neural_simulations=0,
        views_are_not_independent_native_repetitions=True,human_fit_acceptance_criterion_changed=False,readout_rule_changed=True,human_outcomes_used_for_readouts=False,
        scope='Input-relative causal readout availability is a new decision-rule family. Original canonical outcomes remain preserved separately; only local human TRAIN folds may select a gate.')
    result.update(joint_search=manifest.get('stage')=='research_joint_wang',require_preferred_control=require_preferred,
        preferred_control_rule=dict(min_unique_fraction=.5,min_accuracy='strictly above 1/K',every_preferred_class_positive_recall=True),
        reference_settings={j['tasks'][0]:j['joint_reference'] for j in manifest['jobs'] if 'joint_reference' in j})
    for job in manifest['jobs']:
        task=job['tasks'][0];source=next(j for j in bank['jobs'] if j['task']==task)
        if sha(source['endpoint_path'])!=source['endpoint_sha256']:raise ValueError('Source endpoints changed')
        inv=Inventory(state.parent/'artifact_inventory'/(job['job']+'.json'),job,deployment['jobs'][job['job']],state.parent)
        original={(r['batch'],r['slot'],r['threshold_hz']):r for r in read_endpoints(source['endpoint_path'])}
        eligibility={};crossings={};preferred={};count=0;destination=output/(task+'_endpoints.jsonl')
        with destination.open('x') as stream:
            for batch in job['native_plan']['batches']:
                prefix=f"human_outputs/batches/batch_{batch['index']:04d}/";meta=inv.json(prefix+'batch.json')
                for name,spec in meta['artifacts'].items():inv.bound(prefix+name,spec)
                with np.load(inv.get(prefix+'activity.npz'),allow_pickle=False) as data:rates=causal_rates(data['pool_counts']);times=data['time_ms']
                for fraction in GATE_FRACTIONS:
                    base=batch['setting'];candidate=base['id'] if fraction==0 else base['id']+f'-gate{int(fraction*100):03d}'
                    setting=dict(base,id=candidate,physical_candidate_id=base['id'],readout_gate_fraction=fraction)
                    for threshold in THRESHOLDS:
                        value=gated_readout(rates,times,threshold_hz=threshold,window_ms=base['window_ms'],gate_fraction=fraction)
                        if batch['phase']=='background_control':crossings.setdefault(candidate,{})[str(threshold)]=int(np.count_nonzero(~value['timeout']))
                        if batch['phase']=='rotating_control':preferred.setdefault(candidate,{})[str(threshold)]=preferred_response(batch['items'],value['choice'],job['n_choices'])
                        for slot,item in enumerate(batch['items']):
                            if item is None:continue
                            row=dict(original[batch['index'],slot,threshold]);number=lambda key:float(value[key][slot]) if np.isfinite(value[key][slot]) else None
                            update=dict(choice=int(value['choice'][slot]),tie=bool(value['tie'][slot]),timeout=bool(value['timeout'][slot]),
                                L_s=None if number('neural_latency_ms') is None else number('neural_latency_ms')/1000,gap_hz=number('confidence_rate_gap_hz'))
                            if fraction==0:
                                for key,v in update.items():
                                    if (row[key] is None)!=(v is None) or v is not None and not np.isclose(row[key],v,rtol=1e-10,atol=1e-12):raise ValueError('Zero gate does not reproduce canonical native outcome')
                            row.update(update,candidate=candidate,setting=setting,physical_native_path=dict(ref=job['kernel_slug'],version=1,batch=batch['index'],slot=slot),
                                readout_gate_ms=50+fraction*base['window_ms'],readout_variant='input_relative_availability_gate')
                            stream.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n');count+=1
                print(json.dumps(dict(task=task,derived_batch=batch['index']+1,total=len(job['native_plan']['batches']))),flush=True)
        eligibility={name:{h:n<=1 and (not require_preferred or preferred[name][h]['eligible']) for h,n in values.items()} for name,values in crossings.items()}
        result['jobs'].append(dict(task=task,status='verified',endpoint_path=str(destination.resolve()),endpoint_sha256=sha(destination),
            native_trials=source['native_trials'],derived_endpoint_rows=count,threshold_eligibility=eligibility,background_crossings=crossings,
            source_endpoint_sha256=source['endpoint_sha256'],original_zero_gate_reproduced=True,new_neural_simulations=0))
        result['jobs'][-1]['preferred_controls']=preferred
        write(output/'comparison.json',result)
    result['status']='verified';write(output/'comparison.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('jobs','state','proof','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--require-preferred-control',action='store_true')
    a=p.parse_args();r=build(a.jobs,a.state,a.proof,a.output,a.require_preferred_control);print(json.dumps(dict(status=r['status'],new_neural_simulations=0)))
