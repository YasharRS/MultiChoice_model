"""Diagnose availability censoring on the new head's already verified spikes.

Two readouts reuse the same405 actual paths. No simulation, human outcomes,
readout search, observer fitting or extra independent repetitions occur here.
"""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_n]='1'
import argparse,json,time
from copy import deepcopy
from datetime import datetime,timezone
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,sha
from behavioral.research.case_locked_readout import apply_policy
from behavioral.research.control_eligibility import preferred_response
from tools.collect_locked_full_pilot import causal_rates
from tools.windows_artifact_inventory import WindowsArtifactInventory
from tools.fit_pooled_observation import read_native
from tools.kaggle_parallel_vision import write_json

BASE=ROOT.parent/'work/pooled_human_fit_20261103_v29'
RUN=ROOT.parent/'work/kaggle_parallel_vision/20261031t201300z-bounded-coupling-20261103t123456z'
REG=ROOT/'research/BOUNDED_NATIVE_READOUT_PROFILE_20261103_v29.json'


def bind(path):return dict(path=str(Path(path).resolve()),sha256=sha(path))
def bound(spec):
    if bind(spec['path'])!=spec:raise ValueError('Frozen diagnostic input changed')
    return read(spec['path'])


def register():
    if REG.exists():raise FileExistsError('Preserve prospective readout profile')
    value=dict(schema='prospective_new_head_availability_censoring_diagnostic_v29',registered_at=datetime.now(timezone.utc).isoformat(),
        native_bank=bind(RUN/'verified_02/comparison.json'),jobs=bind(ROOT/'dist/kaggle_parallel_vision'/RUN.name/'jobs_manifest.json'),
        terminal_state=bind(RUN/'terminal_deployment_01.json'),
        candidate_id='native-aware-K3-source0-positive',
        source_sha256={name:sha(ROOT/name) for name in ('tools/profile_bounded_native_readout.py',
            'tools/collect_locked_full_pilot.py','behavioral/research/case_locked_readout.py',
            'behavioral/research/gated_sustained_readout.py','behavioral/research/sustained_readout.py')},
        readout_comparison='Locked20Hz/50ms same-winner dwell at original.25availability versus diagnostic0availability; same actual trajectories. Exact original-policy endpoint replay required before any interpretation.',
        hypothesis='New positive coupling still has nearly noise-flat cow/dog latency. Quantify the imposed gate+dwell floor and distinguish availability censoring from actual first-passage variation.',
        scope='Only the same135ownTRAINimages/new positive head. Original old-H gate searches remain closed; this is a new-head mechanism profile, not a repeated search or selected readout.',
        readout_ids=['locked_gate25','diagnostic_gate0'],new_neural_paths=0,actual_neural_paths_reused=405,
        raw_human_outcomes_read=False,new_fits=0,selected_readout=None,held_evaluation_performed=False,
        human_fit_accepted=False,goal_complete=False)
    write_json(REG,value);return value


def run(output):
    output=Path(output).resolve();cpu,tick=time.process_time(),time.monotonic()
    if output.exists():raise FileExistsError('Do not repeat the unchanged profile')
    reg=read(REG)
    for name,digest in reg['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Diagnostic source changed')
    bank=bound(reg['native_bank']);manifest=bound(reg['jobs']);state=bound(reg['terminal_state'])
    if bank['status']!='verified':raise ValueError('Full native verification first')
    certificate=next(c for c in bank['candidates'] if c['candidate']['id']==reg['candidate_id'])
    job=next(j for j in manifest['jobs'] if j['native_plan']['candidates'][0]['id']==reg['candidate_id'])
    if sha(certificate['endpoint_path'])!=certificate['endpoint_sha256']:raise ValueError('Locked endpoint changed')
    locked={(r['index'],r['repeat']):r for r in read_native(certificate['endpoint_path'])}
    inv=WindowsArtifactInventory(RUN/'artifact_inventory'/(job['job']+'.json'),job,state['jobs'][job['job']],RUN)
    policies=dict(locked_gate25=job['decision_readout'],diagnostic_gate0=dict(job['decision_readout'],gate_fraction=0.))
    if job['decision_readout']!=dict(rule='gated_sustained_same_winner',threshold_hz=20.,margin_hz=0.,dwell_ms=50.,gate_fraction=.25):
        raise ValueError('This hypothesis concerns only the registered new-head readout')
    output.mkdir(parents=True);rows={name:[] for name in policies};controls={name:{} for name in policies}
    for batch in job['native_plan']['batches']:
        if batch['setting']['id']!=reg['candidate_id']:continue
        path=f"human_outputs/batches/batch_{batch['index']:04d}/activity.npz"
        with np.load(inv.get(path),allow_pickle=False) as data:
            rates=causal_rates(data['pool_counts']);clock=data['time_ms']
        for name,policy in policies.items():
            value=apply_policy(rates,clock,policy,window_ms=1000.)
            if batch['phase']=='background_control':
                controls[name]['background_crossings']=int(np.count_nonzero(~value['timeout']))
            elif batch['phase']=='rotating_control':
                controls[name]['preferred_control']=preferred_response(batch['items'],value['choice'],3)
            elif batch['phase']=='bounded_coupling_TRAIN_paired_R3_images':
                for slot,item in enumerate(batch['items']):
                    if item is None:continue
                    row=dict(index=item['index'],repeat=item['repeat'],slot=slot,source_id=item['source_id'],label=item['label'],noise_level=item['noise_level'],
                        choice=int(value['choice'][slot]),tie=bool(value['tie'][slot]),timeout=bool(value['timeout'][slot]),
                        L_s=float(value['neural_latency_ms'][slot]/1000) if np.isfinite(value['neural_latency_ms'][slot]) else None,
                        gap_hz=float(value['confidence_rate_gap_hz'][slot]) if np.isfinite(value['confidence_rate_gap_hz'][slot]) else None,
                        policy=policy,physical_native_path=locked[item['index'],item['repeat']]['physical_native_path'])
                    if name=='locked_gate25':
                        original=locked[item['index'],item['repeat']]
                        for field in ('choice','tie','timeout','L_s','gap_hz'):
                            if row[field]!=original[field]:raise ValueError('Original actual policy replay differs')
                    rows[name].append(row)
        print(json.dumps(dict(phase='cached_native_readout_profile',batch=batch['index'],locked_paths=len(rows['locked_gate25']))),flush=True)
    results={}
    for name,values in rows.items():
        if len(values)!=405 or {(r['index'],r['repeat']) for r in values}!=set(locked):raise ValueError('Complete405actual paths required')
        path=output/(name+'.jsonl')
        with path.open('x',encoding='utf-8') as stream:
            for row in sorted(values,key=lambda r:(r['index'],r['repeat'])):stream.write(json.dumps(row,allow_nan=False)+'\n')
        floor=(policies[name]['gate_fraction']*1000.+policies[name]['dwell_ms'])/1000.
        groups=[]
        for label in range(3):
            for noise in (.68,.74,.8,.86,.92):
                cell=[r for r in values if r['label']==label and r['noise_level']==noise];lat=[r['L_s'] for r in cell if r['L_s'] is not None]
                groups.append(dict(label=label,noise_level=noise,paths=len(cell),unique=sum(r['choice']>=0 for r in cell),
                    mean_native_L_s=float(np.mean(lat)) if lat else None,median_native_L_s=float(np.median(lat)) if lat else None,
                    fraction_at_imposed_gate_dwell_floor=sum(np.isclose(t,floor,atol=1e-12,rtol=0) for t in lat)/len(cell),
                    changed_choices=sum(r['choice']!=locked[r['index'],r['repeat']]['choice'] for r in cell)))
        results[name]=dict(endpoint=bind(path),policy=policies[name],imposed_gate_dwell_floor_s=floor,groups=groups,nominal_controls=controls[name])
    result=dict(schema='new_bounded_head_cached_native_readout_profile_v29',status='locked_policy_replayed_counterfactual_diagnostic',registration=bind(REG),
                readouts=results,new_neural_paths=0,actual_neural_paths_reused=405,new_fits=0,selected_readout=None,
                raw_human_outcomes_read=False,held_evaluation_performed=False,human_fit_accepted=False,goal_complete=False,
                actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(output/'report.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--register',action='store_true');p.add_argument('--output',type=Path);a=p.parse_args()
    if not a.register and a.output is None:p.error('--output is required')
    v=register() if a.register else run(a.output);print(json.dumps({n:v[n] for n in ('schema','status') if n in v}))
