"""Replay native controls and retain partial observations without inventing J."""
from pathlib import Path
import argparse
import json
import os
import sys
import time

for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[name]='1'

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
import numpy as np
from behavioral.research.goal32_native_objective import bound, bind, native_provenance, read
from behavioral.research.case_locked_readout import apply_policy
from behavioral.research.control_eligibility import preferred_response
from decision.readout import causal_rates
from tools.windows_artifact_inventory import WindowsArtifactInventory
from tools.kaggle_parallel_vision import write_json


def native_margin(background, preferred, k):
    # Exact finite-sample control categories make the strict positive-recall
    # and above-chance boundaries discrete. 1e-12 encodes those strict signs.
    values=[preferred['unique_fraction'],preferred['preferred_accuracy'],*preferred['recall']]
    if (k not in (3,4) or type(background) is not int or not 0<=background<=20
            or len(preferred['recall'])!=k or not np.isfinite(values).all()
            or min(values)<0 or max(values)>1):
        raise ValueError('Actual finite complete native-control measurements required')
    return max((background-1)/20., .5-preferred['unique_fraction'],
               1/k-preferred['preferred_accuracy']+1e-12,
               1e-12-min(preferred['recall']))


def prepare(registration, output):
    cpu,tick=time.process_time(),time.monotonic()
    reg=read(registration)
    if reg['schema']!='registered_native_feasibility_data_v1': raise ValueError('Registration required')
    for name,digest in reg['source_sha256'].items():
        from behavioral.research.goal32_native_objective import sha
        if sha(ROOT/name)!=digest: raise ValueError('Registered implementation changed')
    objective=bound(reg['objective_registration']);protocol=bound(objective['protocol'])
    scores={}
    for spec in reg['scores']:
        score=bound(spec);key=(score['task'],score['parameter_key'])
        if key in scores: raise ValueError('Duplicate measurements')
        scores[key]=(score,spec)
    rows=[]
    for bank_spec in reg['banks']:
        bank=bound(bank_spec);manifest=bound(bank['jobs_manifest']);terminal=bound(bank['terminal_state'])
        jobs={j['job']:j for j in manifest['jobs']}
        for entry in bank['candidates']:
            task=entry['task'];k=int(task[0]);point=entry['kinetic_point'];key=(task,point['parameter_key'])
            score,spec=scores.pop(key)
            native_provenance(bank,entry,task,point['parameter_key'])
            fold=next(x for x in protocol['tasks'][task]['folds']['source'] if x['fold']==0)
            if (score['native_bank']!=bank_spec or score['registration']!=reg['objective_registration']
                    or score['original_TRAIN_signature']!=fold['train_signature']
                    or score['original_TRAIN_margins']!=fold['human_human_margins']
                    or score['held_human_outcomes_read'] or score['score_is_surrogate_prediction']
                    or score['unit_point']!=point['unit_point']):
                raise ValueError('Different ownTRAIN or native identity')
            job=jobs[entry['job']]
            inv=WindowsArtifactInventory(Path(bank['terminal_state']['path']).parent/'artifact_inventory'/(job['job']+'.json'),
                job,terminal['jobs'][job['job']],Path(bank['terminal_state']['path']).parent)
            controls={}
            for batch in job['native_plan']['batches']:
                if batch['setting']['id']!=entry['candidate']['id'] or batch['phase'] not in ('background_control','rotating_control'): continue
                prefix=f"human_outputs/batches/batch_{batch['index']:04d}/"
                with np.load(inv.get(prefix+'activity.npz'),allow_pickle=False) as archive:
                    counts=archive['pool_counts'];clock=archive['time_ms']
                    rates=causal_rates(counts,dt_ms=.1,pool_size=240,window_ms=50.)
                decoded=apply_policy(rates,clock,job['decision_readout'],window_ms=1000.)
                if batch['phase']=='background_control':controls['background']=int(np.count_nonzero(~decoded['timeout']))
                else:controls['preferred']=preferred_response(batch['items'],decoded['choice'],k)
            if controls['background']!=entry['background_crossings'] or controls['preferred']!=entry['preferred_control']:
                raise ValueError('Independent native control replay differs')
            margin=native_margin(controls['background'],controls['preferred'],k)
            eligible=controls['background']<=1 and controls['preferred']['eligible']
            if (margin<=0)!=eligible or eligible!=entry['readout_eligible']:
                raise ValueError('Constraint sign differs from original acceptance')
            value=score.get('objective')
            if value is not None:
                if not eligible or score['status'] not in ('valid','measured_infeasible') or not score.get('independent_observer_replay_passed'):
                    raise ValueError('Failed control or observer cannot contribute a J')
            elif score['status'] not in ('native_control_infeasible','invalid','technical_failure'):
                raise ValueError('Unregistered numerical/technical failure needs separate review')
            if score['status']=='native_control_infeasible' and eligible:
                raise ValueError('Native failure status contradicts actual controls')
            rows.append(dict(task=task,unit_point=point['unit_point'],parameter_key=key[1],
                actual_score=spec,bank=bank_spec,native_control_margin=margin,native_controls=controls,
                control_eligible=eligible,J=value,choice_deltas=score['choice_guard_deltas'],
                native_control_only=value is None,score_status=score['status'],
                noise_variance=None,noise_status='unknown_not_zero'))
    if scores: raise ValueError('A score has no independently verified bank owner')
    if Path(output).exists(): raise FileExistsError('Preserve prior attempts')
    result=dict(schema='verified_partial_native_feasibility_observations_v1',status='verified',registration=bind(registration),
        records=rows,actual_native_points=len(rows),J_observations=sum(x['J'] is not None for x in rows),
        control_only_observations=sum(x['J'] is None for x in rows),raw_human_rows_read=False,
        surrogate_predictions_or_imputed_J=0,new_neural_paths=0,goal_complete=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(Path(output),result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--registration',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();v=prepare(a.registration,a.output)
    print(json.dumps({k:v[k] for k in ('status','actual_native_points','J_observations','control_only_observations','actual_process_seconds')}))
