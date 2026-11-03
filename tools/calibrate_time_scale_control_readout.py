"""Prospective nominal-control-only threshold calibration on saved native spikes.

Original fixed20Hz failures remain unchanged. New circuit+readout combinations
are a separate scientific model. No human outcomes or image trajectories are
read for choosing their threshold; no neural simulation or observer fit occurs.
"""
import os
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[_name]='1'
import argparse
from pathlib import Path
import json
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,sha
from behavioral.research.case_locked_readout import apply_policy
from behavioral.research.control_eligibility import preferred_response
from decision.readout import causal_rates
from tools.windows_artifact_inventory import WindowsArtifactInventory
from tools.kaggle_parallel_vision import write_json


def bind(path):return dict(path=str(Path(path).resolve()),sha256=sha(path))


def bound(spec):
    if bind(spec['path'])!=spec:raise ValueError('Frozen control-calibration input changed')
    return read(spec['path'])


def inputs(registration):
    reg=read(registration)
    for name,digest in reg['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Registered decoder/control source changed')
    if reg['thresholds_hz']!=[10.,15.,20.,25.,30.,35.,40.] or reg['reference_threshold_hz']!=20.:
        raise ValueError('Prospective bounded readout domain changed')
    bank=bound(reg['native_bank']);manifest=bound(reg['jobs']);state=bound(reg['terminal_state'])
    if (bank['status']!='verified' or bank['native_data_paths']!=1620
            or bank['jobs_manifest_sha256']!=reg['jobs']['sha256']
            or bank['deployment_sha256']!=reg['terminal_state']['sha256']):
        raise ValueError('Complete independently verified physical bank is required')
    baseline=bound(reg['baseline_native_bank'])
    reference=next(c for c in baseline['candidates'] if c['candidate']['id']==reg['baseline_id'])
    if baseline['status']!='verified' or not reference['readout_eligible']:
        raise ValueError('Original20Hz reference must remain eligible')
    return reg,bank,manifest,state


def choose(table):
    valid=[v for v in table if v['eligible']]
    return min(valid,key=lambda v:(abs(v['threshold_hz']-20.),-v['threshold_hz']))['threshold_hz'] if valid else None


def control_batches(reg,manifest,state,candidate_id):
    job=next(j for j in manifest['jobs'] if any(c['id']==candidate_id for c in j['native_plan']['candidates']))
    root=Path(reg['terminal_state']['path']).parent
    inv=WindowsArtifactInventory(root/'artifact_inventory'/(job['job']+'.json'),job,state['jobs'][job['job']],root)
    if not inv.value['backup_complete']:raise ValueError('All published bytes must remain preserved')
    batches=[]
    for batch in job['native_plan']['batches']:
        if batch['setting']['id']!=candidate_id:continue
        if batch['phase'] not in ('background_control','rotating_control'):continue
        path=f"human_outputs/batches/batch_{batch['index']:04d}/activity.npz"
        with np.load(inv.get(path),allow_pickle=False) as data:
            counts=data['pool_counts'];clock=data['time_ms']
            if counts.shape!=(20,3,30000) or not np.allclose(clock,np.arange(30000)*.1,rtol=0,atol=1e-8):
                raise ValueError('Original full-neuron clock/geometry required')
            rates=causal_rates(counts,dt_ms=.1,pool_size=240,window_ms=50.)
        batches.append(dict(batch=batch,rates=rates,clock=clock,raw_artifact=bind(inv.get(path))))
    if {v['batch']['phase'] for v in batches}!={'background_control','rotating_control'} or len(batches)!=2:
        raise ValueError('Only the two exact nominal-control batches may be read')
    return job,batches


def run(registration,output):
    registration,output=Path(registration).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve each scientific control-calibration attempt')
    start,cpu=time.monotonic(),time.process_time();reg,bank,manifest,state=inputs(registration)
    results=[]
    for case in bank['candidates']:
        job,batches=control_batches(reg,manifest,state,case['candidate']['id'])
        table=[]
        for h in reg['thresholds_hz']:
            policy=dict(job['decision_readout'],threshold_hz=h)
            background=preferred=None
            for item in batches:
                value=apply_policy(item['rates'],item['clock'],policy,window_ms=1000.)
                if item['batch']['phase']=='background_control':background=int(np.count_nonzero(~value['timeout']))
                else:preferred=preferred_response(item['batch']['items'],value['choice'],3)
            table.append(dict(threshold_hz=h,background_crossings=background,preferred_control=preferred,
                              eligible=background<=1 and preferred['eligible']))
        original=next(v for v in table if v['threshold_hz']==20.)
        if (original['background_crossings']!=case['background_crossings']
                or original['preferred_control']!=case['preferred_control']
                or original['eligible']!=case['readout_eligible']):
            raise ValueError('Original fixed20Hz outcomes must reproduce exactly')
        selected=choose(table)
        results.append(dict(original_candidate=case['candidate'],original_fixed20_eligible=case['readout_eligible'],
            controls=[dict(batch=v['batch']['index'],phase=v['batch']['phase'],raw_artifact=v['raw_artifact'],
                           maximum_causal_rate_Hz=float(v['rates'].max())) for v in batches],
            table=table,selected_threshold_hz=selected,
            new_model_id=None if selected is None else case['candidate']['id']+'-ctrlh'+f'{selected:g}',
            selected_policy=None if selected is None else dict(job['decision_readout'],threshold_hz=selected)))
        print(json.dumps(dict(candidate=case['candidate']['id'],selected_threshold_hz=selected)),flush=True)
    output.mkdir(parents=True)
    result=dict(schema='neural_control_calibrated_time_scale_readout_v29',status='independent_control_review_pending',
        registration=bind(registration),baseline_selected_threshold_hz=20.,cases=results,
        selection_rule='Among unchanged nominal-control-eligible thresholds: closest to20Hz, ties prefer higher threshold.',
        original_fixed20_failures_retained=True,image_trajectories_read=False,raw_human_outcomes_read=False,
        new_neural_paths=0,new_observer_fits=0,held_evaluation_performed=False,
        human_fit_accepted=False,goal_complete=False,actual_process_seconds=time.process_time()-cpu,
        wall_seconds=time.monotonic()-start)
    write_json(output/'selection.json',result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--registration',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=run(a.registration,a.output)
    print(json.dumps(dict(status=r['status'],eligible_new_combinations=sum(v['selected_threshold_hz'] is not None for v in r['cases']))))
