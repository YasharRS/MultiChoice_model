"""Score a preserved native point for actual Ax/BoTorch constrained fitting.

No native simulations, held-out scoring or remote submission occurs here. A
fresh matched center bank is required. Worse choice outcomes remain infeasible even when their finite J is measured; every actual calibration/failure is retained locally.
"""
import os
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_name]='1'
from pathlib import Path
import argparse
from datetime import datetime,timezone
import hashlib
import json
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))

from behavioral.research.goal32_native_objective import (
    prepare as prepare_native,bind,read,bound,sha,joint_from_raw,calibrate_and_verify)
from tools.kaggle_parallel_vision import write_json,state_lock


SCHEMA = 'goal33_ax_native_objective_registration_v1'


def choice_constraint_deltas(models, tolerance=1e-12):
    from behavioral.research.population_gain_fit import GUARDS
    import math
    if set(models) != {'candidate','reference'} or any(set(v)!=set(GUARDS) for v in models.values()):
        raise ValueError('Every registered separate choice guard must be measured')
    values={name:float(models['candidate'][name]-models['reference'][name]-tolerance) for name in GUARDS}
    if not all(math.isfinite(v) for v in values.values()):
        raise ValueError('Nonfinite constraints are not observations')
    return values


def prepare(registration, bank, reference_bank, task, parameter_key):
    reg=read(registration)
    if (reg.get('schema')!=SCHEMA or reg.get('context')!='source_0'
            or reg.get('constraint_policy')!='measure_J_and_all_choice_deltas_no_observer_rescue'
            or reg.get('held_outcomes_used') is not False):
        raise ValueError('Prospectively registered Ax objective policy required')
    for name,digest in reg['source_sha256'].items():
        if sha(ROOT/name)!=digest:
            raise ValueError('Ax scorer/observer source changed: '+name)
    historical=bound(reg['native_objective_registration'])
    if (reg['protocol']!=historical['protocol']
            or reg['stimulus_preparation']!=historical['stimulus_preparation']
            or reg['confidence_families']!=historical['confidence_families']
            or reg['objective_formula']!=historical['objective_formula']
            or reg['choice_guards']!=historical['choice_guards']
            or reg['nonworse_tolerance']!=historical['nonworse_tolerance']):
        raise ValueError('Historical native data are incompatible with this objective')
    data=prepare_native(reg['native_objective_registration']['path'],bank,reference_bank,task,parameter_key)
    data['reg']=dict(historical,**reg)
    return data


def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def reference_identity(data,task,registration):
    return dict(task=task,context='source_0',registration=bind(registration),
        original_TRAIN_signature=data['fold']['train_signature'],
        reference_endpoint=data['reference_endpoint'],
        family=data['reg']['confidence_families'][task],
        original_margins=data['fold']['human_human_margins'],
        source_sha256=data['reg']['source_sha256'])


def reuse_reference(directory,identity):
    path=Path(directory)/'reference_observer_cache.json'
    cache=read(path)
    if cache['identity']!=identity or cache['identity_sha256']!=fingerprint(identity):
        raise ValueError('Reference observer is a different TRAIN/native/family/source identity')
    certificate=bound(cache['certificate'])
    if (certificate['status']!='independently_replayed_TRAIN_calibration'
            or certificate['objective']['status']!='valid_complete_means'
            or bind(certificate['result']['path'])!=certificate['result']):
        raise ValueError('Reference cache does not bind a valid unchanged calibration')
    return certificate,bind(path)


def score(registration,bank,reference_bank,task,parameter_key,output,reference_cache=None):
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve existing/live scorer attempts; do not duplicate')
    output.mkdir(parents=True)
    cpu,tick=time.process_time(),time.monotonic()
    record=dict(schema='goal33_actual_native_ownTRAIN_point_objective_v1',status='starting',
        task=task,context='source_0',parameter_key=parameter_key,
        registration=bind(registration),native_bank=bind(bank),reference_bank=bind(reference_bank),
        actual_native_objective=True,objective=None,noise_variance=None,
        noise_variance_status='unresolved_single_actual_repeat_not_zero_variance',
        score_is_surrogate_prediction=False,held_human_outcomes_read=False,
        new_native_paths=0,human_fit_accepted=False,goal_complete=False)
    control=dict(status='running',pid=os.getpid(),command=sys.argv,started_at=datetime.now(timezone.utc).isoformat())
    def progress(value):
        elapsed=time.monotonic()-tick
        if elapsed>watchdog:raise TimeoutError('Registered operational scorer watchdog')
        data=dict(value,task=task,parameter_key=parameter_key,pid=os.getpid(),elapsed_seconds=elapsed)
        write_json(output/'progress.json',data)
        print('GOAL33_OBJECTIVE '+json.dumps(data),flush=True)
    watchdog=1200.
    with state_lock(output/'controller.json'):
        write_json(output/'controller.json',control)
        try:
            data=prepare(registration,bank,reference_bank,task,parameter_key)
            reg,fold,train=data['reg'],data['fold'],data['train']
            watchdog=float(reg.get('worker_watchdog_seconds',1200.))
            if watchdog<=0:raise ValueError('Positive operational watchdog required')
            record.update(unit_point=data['entry']['kinetic_point']['unit_point'],
                actual_output_head_sha256=data['entry']['candidate']['mapping_sha256'],
                human_supervised_connector=task=='3class',
                original_TRAIN_signature=fold['train_signature'],human_TRAIN_rows=len(train),
                full_presented_native_images=180*int(task[0]),ownTRAIN_native_paths=len(data['rows']),
                reference_endpoint=data['reference_endpoint'],candidate_endpoint=data['endpoint'],
                original_TRAIN_margins=fold['human_human_margins'],choice_metrics=data['models'],
                choice_guards=data['gate']['guards'],native_controls_eligible=data['gate']['controls_eligible'])
            write_json(output/'ownTRAIN_choices.json',dict(status='complete',
                metrics=data['models'],gate=data['gate'],human_response_matrix=data['target'].matrix.tolist(),
                original_TRAIN_signature=fold['train_signature'],held_outcomes_read=False))
            from tools.summarize_pooled_human_fit import learn_noimage,predict_noimage,metrics_for_prediction
            mapping=learn_noimage(train,int(task[0]))
            null=metrics_for_prediction(data['target'],predict_noimage(mapping,[g[0] for g in data['target'].groups]))
            record['noimage']=dict(TRAIN_noise_only_fitted_control=True,raw=null,
                objective=joint_from_raw(null,fold['human_human_margins']),not_a_held_control_score=True)
            record['choice_guard_deltas']=choice_constraint_deltas(data['models'],reg['nonworse_tolerance'])
            record['constraint_noise_variances']=None
            record['choice_feasible']=bool(data['gate']['eligible'])
            if not data['gate']['controls_eligible']:
                record.update(status='native_control_infeasible',reason='native_controls_ineligible_scientific_not_retryable',
                    observer_fits_started=False,reference_observer_reused=False)
            else:
                identity=reference_identity(data,task,registration)
                progress(dict(phase='matched_reference_observer'))
                if reference_cache is not None:
                    reference,cache_binding=reuse_reference(reference_cache,identity)
                    record.update(reference_observer_reused=True,reference_observer_cache=cache_binding)
                else:
                    reference=calibrate_and_verify(train,data['reference'],task,fold,
                        output/'observers/reference',reg,progress)
                    cache=dict(schema='goal33_exact_ownTRAIN_reference_observer_cache_v1',
                        identity=identity,identity_sha256=fingerprint(identity),
                        certificate=bind(output/'observers/reference/independent_replay.json'))
                    write_json(output/'reference_observer_cache.json',cache)
                    record.update(reference_observer_reused=False,
                        reference_observer_cache=bind(output/'reference_observer_cache.json'))
                if data['endpoint']==data['reference_endpoint']:
                    candidate=reference
                    record['center_candidate_reuses_same_reference_calibration']=True
                else:
                    progress(dict(phase='candidate_observer'))
                    candidate=calibrate_and_verify(train,data['rows'],task,fold,
                        output/'observers/candidate',reg,progress)
                    record['center_candidate_reuses_same_reference_calibration']=False
                objective=candidate['objective'];ref=reference['objective']
                record.update(status='valid' if data['gate']['eligible'] else 'measured_infeasible',
                    objective=objective['total'],objective_details=objective,
                    matched_reference_objective=ref,
                    candidate_minus_reference_J=objective['total']-ref['total'],
                    primary_confidence=reg['confidence_families'][task],
                    candidate_calibration=candidate['result'],reference_calibration=reference['result'],
                    observer_fits_started=True,independent_observer_replay_passed=True,
                    all_required_mean_groups_predicted=True)
            record['source_sha256']=reg['source_sha256']
        except Exception as exc:
            import traceback
            (output/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
            record.update(status='invalid',objective=None,error=type(exc).__name__+': '+str(exc),
                          failure_is_not_a_valid_J=True)
        record.update(actual_process_seconds=time.process_time()-cpu,
            wall_seconds=time.monotonic()-tick,completed_at=datetime.now(timezone.utc).isoformat(),
            costs_are_additive_new_attempt_only=True,prior_costs_not_reset=True)
        write_json(output/'result.json',record)
        control.update(status='terminal_'+record['status'],result=bind(output/'result.json'),
                       completed_at=record['completed_at'])
        write_json(output/'controller.json',control)
    return record


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('registration','bank','reference-bank','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--task',choices=('3class','4class'),required=True)
    parser.add_argument('--parameter-key',required=True)
    parser.add_argument('--reference-cache',type=Path)
    args=parser.parse_args()
    result=score(args.registration,args.bank,args.reference_bank,args.task,args.parameter_key,
                 args.output,args.reference_cache)
    print(json.dumps({n:result.get(n) for n in ('status','task','parameter_key','objective','noise_variance','choice_guard_deltas')}))
    raise SystemExit(1 if result['status']=='invalid' else 0)
