"""Recover comparable controls from preserved full-neuron GPU experiments.

Only identical current equations and nominal 40 Hz protocols are accepted.
Image inputs, SNN maps, human outcomes and old human-fit scores are not pooled.
No notebook is submitted or restarted by this tool.
"""
from __future__ import annotations
import argparse,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,write,sha,fingerprint,THRESHOLDS
from behavioral.research.control_prior import protocol,deduplicate
from behavioral.research.gated_readout import gated_readout,GATE_FRACTIONS
from behavioral.research.control_eligibility import preferred_response
from decision.extended import ExtendedCircuit
from decision.extended_validation import source_hashes
from decision.readout import causal_rates
from tools.collect_kaggle_wang_results import Inventory


def prepare(runs,output):
    output=Path(output)
    if output.exists():raise FileExistsError('Preserve immutable neural control catalogs')
    expected=source_hashes();records=[];inputs={};excluded=[]
    for run in runs:
        jobs=ROOT/'dist/kaggle_parallel_vision'/run/'jobs_manifest.json'
        state=ROOT.parent/'work/kaggle_parallel_vision'/run/'deployment.json';proof=state.parent/'verified/comparison.json'
        if not all(p.exists() for p in (jobs,state,proof)):raise ValueError('Missing preserved native source: '+run)
        manifest=read(jobs);deployment=read(state);native=read(proof)
        if native['status']!='verified' or native['jobs_manifest_sha256']!=sha(jobs):raise ValueError('Unverified native source: '+run)
        inputs[str(jobs)]=sha(jobs);inputs[str(proof)]=sha(proof)
        for job in manifest['jobs']:
            task=job['tasks'][0];actual=deployment['jobs'][job['job']]
            if actual['status']!='COMPLETE' or actual['version_number']!=1 or actual['ref']!=job['kernel_slug']:raise ValueError('Wrong exact native version')
            inv=Inventory(state.parent/'artifact_inventory'/(job['job']+'.json'),job,actual,state.parent)
            gate_path=inv.get('human_outputs/gpu_validation/report.json');gate=inv.json('human_outputs/gpu_validation/report.json')
            if not gate['passed'] or gate['source_hashes']!=expected:
                excluded.append(dict(run=run,task=task,reason='different current circuit equations/validation'));continue
            inputs[str(gate_path)]=sha(gate_path)
            for candidate in job['native_plan']['candidates']:
                batches=[b for b in job['native_plan']['batches'] if b['setting']['id']==candidate['id'] and b['phase'] in ('background_control','rotating_control')]
                if len(batches)!=2:raise ValueError('Exactly two nominal-control batches required')
                setting=batches[0]['setting'];window=float(setting['window_ms']);seed=job.get('native_seed',1729)
                if seed!=1729 or window not in (250,500,1000,1500):raise ValueError('Incompatible nominal-control seed/window')
                circuit=ExtendedCircuit.from_dict(setting['circuit']).to_dict();crossings={};preferred={};signature=hashlib.sha256();slots=[]
                for batch in batches:
                    prefix=f"human_outputs/batches/batch_{batch['index']:04d}/";meta=inv.json(prefix+'batch.json');meta_path=inv.get(prefix+'batch.json')
                    if meta['circuit_parameters']!=circuit or meta['native_seed']!=1729 or meta['input_window_ms']!=[50,50+window]:raise ValueError('Actual nominal-control circuit/time differs')
                    inv.bound(prefix+'activity.npz',meta['artifacts']['activity.npz']);path=inv.get(prefix+'activity.npz')
                    inputs[str(meta_path)]=sha(meta_path);inputs[str(path)]=sha(path)
                    with np.load(path,allow_pickle=False) as a:
                        counts=a['pool_counts'];clock=a['time_ms'];e=a['input_evidence'];gain=float(a['gain_hz'])
                        if counts.shape!=(20,job['n_choices'],30000) or np.any(counts>240):raise ValueError('Full population count geometry differs')
                        if not np.allclose(clock,np.arange(30000)*.1,atol=1e-8,rtol=0):raise ValueError('Nominal-control clock differs')
                        expected_rates=np.zeros_like(e)
                        for slot,item in enumerate(batch['items']):
                            if item is None:raise ValueError('Nominal controls need all twenty replica slots')
                            slots.append((item['control'],item.get('preferred')))
                            if item['control']=='equal':expected_rates[slot]=40.
                            elif item['control']=='preferred':
                                expected_rates[slot]=40*(1-.256/(job['n_choices']-1));expected_rates[slot,:,item['preferred']]=40*(1+.256)
                            elif item['control']!='background':raise ValueError('Unknown nominal control')
                        if not np.allclose(e*gain,expected_rates,rtol=1e-12,atol=1e-10):raise ValueError('Nominal controls received different sensory rates')
                        signature.update(np.ascontiguousarray(counts,dtype=np.uint16).tobytes());rates=causal_rates(counts)
                    for fraction in GATE_FRACTIONS:
                        for h in THRESHOLDS:
                            value=gated_readout(rates,clock,threshold_hz=h,window_ms=window,gate_fraction=fraction);key=f'{fraction:g}|{h:g}'
                            if batch['phase']=='background_control':crossings[key]=int(np.count_nonzero(~value['timeout']))
                            else:preferred[key]=preferred_response(batch['items'],value['choice'],job['n_choices'])
                eligible={key:n<=1 and preferred[key]['eligible'] for key,n in crossings.items()}
                records.append(dict(task=task,circuit=circuit,window_ms=window,seed=1729,slot_protocol=slots,
                    controls_eligible=any(eligible.values()),activity_signature=signature.hexdigest(),eligible_readouts=eligible,
                    background_crossings=crossings,preferred_controls=preferred,ref=actual['ref'],version=1,
                    source_jobs_manifest_sha256=sha(jobs),source_native_proof_sha256=sha(proof)))
                print(json.dumps(dict(run=run,task=task,candidate=candidate['id'],controls_eligible=any(eligible.values()))),flush=True)
    result=dict(schema='wang_nominal_control_prior_v1',status='verified',model_source_hashes=expected,
        protocol=protocol(),protocol_sha256=fingerprint(protocol()),inputs=inputs,records=deduplicate(records),excluded_sources=excluded,
        source_control_records=len(records),human_data_or_fit_scores_included=False,new_neural_simulations=0,
        repeated_source_runs_counted_as_independent_controls=False,for_surrogate_control_feasibility_only=True)
    write(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--runs',nargs='+',required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=prepare(a.runs,a.output);print(json.dumps(dict(status=r['status'],deduplicated_configurations=len(r['records']))))
