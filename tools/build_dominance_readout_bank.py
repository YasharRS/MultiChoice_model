"""Augment a verified Wang bank with a distinct, causal dominance readout family.

No simulation, sensory change, SNN training or human-data fitting occurs here.
Original threshold/gated outcomes remain available as the preserved comparator.
"""
from __future__ import annotations
import argparse,copy,json,shutil,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,write,sha,THRESHOLDS
from behavioral.pilot.fitting import read_endpoints
from behavioral.research.dominance_readout import population_order,dominance_readout,MARGINS_HZ
from behavioral.research.control_eligibility import preferred_response
from decision.readout import causal_rates
from tools.collect_kaggle_wang_results import Inventory


def build(jobs,state,gated_proof,output):
    jobs,state,gated_proof,output=map(Path,(jobs,state,gated_proof,output))
    if output.exists():raise FileExistsError('Preserve immutable readout-family studies')
    manifest=read(jobs);deployment=read(state);source=read(gated_proof);native=read(source['native_source_proof'])
    if (source['status']!='verified' or native['status']!='verified' or native['jobs_manifest_sha256']!=sha(jobs) or
            source['native_source_proof_sha256']!=sha(source['native_source_proof']) or not source['require_preferred_control']):
        raise ValueError('Verified native/gated proofs with the existing control policy required')
    output.mkdir(parents=True)
    spec=dict(rule='first strictly suprathreshold population activity AND strictly positive winner-minus-runner-up margin',
        threshold_hz=THRESHOLDS,margin_hz=MARGINS_HZ,causal_rate_window_ms=50.,input_onset_ms=50.,availability_gate_fraction=0.,
        unresolved_equal_activity='no dominance crossing; unanswered timeout; never break ties by pool index',
        selection_scope='New exploratory readout family on previously observed stimuli; internal CV is not an independent final test',
        new_neural_repetitions=0,original_gated_readouts_retained=True)
    write(output/'readout_family_spec.json',spec)
    result=copy.deepcopy(source);result.update(schema='verified_dominance_augmented_wang_readout_bank_v1',status='preparing',jobs=[],
        source_gated_proof=str(gated_proof.resolve()),source_gated_proof_sha256=sha(gated_proof),
        readout_family_spec=spec,readout_family_spec_sha256=sha(output/'readout_family_spec.json'),
        readout_algorithm_sha256=dict(gated=source['code_sha256'],dominance=sha(ROOT/'behavioral/research/dominance_readout.py')),
        derivation_tool_sha256=sha(__file__),independent_final_test=False,
        new_neural_simulations=0,views_are_not_independent_native_repetitions=True,
        scope='Preserved threshold/gated rules plus a separately declared causal activity-and-dominance family; native spikes and sensory schedules are unchanged.')
    for job in manifest['jobs']:
        task=job['tasks'][0];prior=next(r for r in source['jobs'] if r['task']==task);raw=next(r for r in native['jobs'] if r['task']==task)
        if sha(prior['endpoint_path'])!=prior['endpoint_sha256'] or sha(raw['endpoint_path'])!=raw['endpoint_sha256']:
            raise ValueError('A preserved native endpoint payload changed')
        inv=Inventory(state.parent/'artifact_inventory'/(job['job']+'.json'),job,deployment['jobs'][job['job']],state.parent)
        canonical={(r['batch'],r['slot'],r['threshold_hz']):r for r in read_endpoints(raw['endpoint_path'])}
        crossings={};preferred={};destination=output/(task+'_endpoints.jsonl');added=0
        with Path(prior['endpoint_path']).open('rb') as a,destination.open('xb') as b:shutil.copyfileobj(a,b)
        with destination.open('a') as stream:
            for batch in job['native_plan']['batches']:
                prefix=f"human_outputs/batches/batch_{batch['index']:04d}/";meta=inv.json(prefix+'batch.json')
                inv.bound(prefix+'activity.npz',meta['artifacts']['activity.npz'])
                with np.load(inv.get(prefix+'activity.npz'),allow_pickle=False) as a:rates=causal_rates(a['pool_counts']);clock=a['time_ms']
                ordered=population_order(rates)
                for margin in MARGINS_HZ:
                    base=batch['setting'];identity=base['id']+f'-dom{int(margin):03d}'
                    setting=dict(base,id=identity,physical_candidate_id=base['id'],readout_gate_fraction=0.,readout_rule='dominance_gap',decision_margin_hz=margin)
                    for h in THRESHOLDS:
                        value=dominance_readout(ordered,clock,threshold_hz=h,margin_hz=margin)
                        if batch['phase']=='background_control':crossings.setdefault(identity,{})[str(h)]=int(np.count_nonzero(~value['timeout']))
                        if batch['phase']=='rotating_control':preferred.setdefault(identity,{})[str(h)]=preferred_response(batch['items'],value['choice'],job['n_choices'])
                        for slot,item in enumerate(batch['items']):
                            if item is None:continue
                            row=dict(canonical[batch['index'],slot,h]);number=lambda key:float(value[key][slot]) if np.isfinite(value[key][slot]) else None
                            row.update(candidate=identity,setting=setting,choice=int(value['choice'][slot]),tie=bool(value['tie'][slot]),timeout=bool(value['timeout'][slot]),
                                L_s=None if number('neural_latency_ms') is None else number('neural_latency_ms')/1000,
                                gap_hz=number('confidence_rate_gap_hz'),winner_rate_hz=number('winner_rate_hz'),runner_up_rate_hz=number('runner_up_rate_hz'),
                                readout_variant='activity_and_dominance_gap',readout_gate_ms=50.,native_seed=job.get('native_seed',1729),
                                physical_native_path=dict(ref=job['kernel_slug'],version=1,batch=batch['index'],slot=slot,seed=job.get('native_seed',1729)))
                            stream.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n');added+=1
                print(json.dumps(dict(task=task,derived_batch=batch['index']+1,total=len(job['native_plan']['batches']))),flush=True)
        entry=copy.deepcopy(prior)
        for identity,values in crossings.items():
            entry['background_crossings'][identity]=values;entry['preferred_controls'][identity]=preferred[identity]
            entry['threshold_eligibility'][identity]={h:n<=1 and preferred[identity][h]['eligible'] for h,n in values.items()}
        entry.update(endpoint_path=str(destination.resolve()),endpoint_sha256=sha(destination),
            derived_endpoint_rows=prior['derived_endpoint_rows']+added,dominance_endpoint_rows=added,new_neural_simulations=0)
        result['jobs'].append(entry);write(output/'comparison.json',result)
    result['status']='verified';write(output/'comparison.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('jobs','state','gated-proof','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();result=build(a.jobs,a.state,a.gated_proof,a.output)
    print(json.dumps(dict(status=result['status'],new_neural_simulations=0)))
