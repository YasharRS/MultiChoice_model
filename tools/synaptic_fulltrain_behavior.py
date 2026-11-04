"""Original full-ownTRAIN guards, cached reference and one matched reporter.

No held evaluation, new parameter proposal, reference refit or best promotion.
The reference is reused only after exact420-image/R3/support/report replay.
"""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_n]='1'
from pathlib import Path
import argparse
import csv
import json
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.synaptic_fulltrain_api import read,bind,sha
from tools.v30_native_behavior_inputs import bound,load_paths,GUARDS
from tools.screen_nmda_charge_choices import own_rows
from behavioral.research.pooled_protocol import training_signature
from behavioral.research.pooled_observation import make_target
from behavioral.pilot.observation import make_native
from tools.propose_wang_bo_contexts import metrics
from tools.review_native_aware_choices_repair01 import response_counts,scalar_metrics
from tools.review_nmda_full_TRAIN_observers import verify_one
from tools.assemble_nmda_full_TRAIN_confirmation import canonical_setting
from tools.kaggle_parallel_vision import write_json


def inputs(policy_path,bank_path):
    reg=read(policy_path)
    for n,h in reg['source_sha256'].items():
        if sha(ROOT/n)!=h:raise ValueError('Registered behavioral source changed: '+n)
    if tuple(reg['choice_guards'])!=GUARDS or reg['nonworse_tolerance']!=1e-12 or reg['primary_confidence']!='M1':
        raise ValueError('Original choice guards/reporting family changed')
    design,manifest,protocol=map(bound,(reg['design'],reg['jobs_manifest'],reg['protocol']))
    if sha(protocol['dataset']['trials_path'])!=protocol['dataset']['trials_sha256']:
        raise ValueError('Original25200 observations changed')
    bank=read(bank_path)
    if (bank['status']!='verified' or bank['schema']!='verified_full_original_ownTRAIN_K3_sensory_a2p5_R3_union_v30'
            or bank['registration']!=reg['design'] or bank['native_data_paths']!=1260
            or bank['new_actual_paths']!=810 or bank['reused_cached_paths']!=450
            or not bank['readout_eligible']):raise ValueError('Independent full420-image native union required')
    complement=bound(bank['complementary_native_bank'])
    if complement['status']!='verified' or complement['jobs_manifest']!=reg['jobs_manifest']:
        raise ValueError('Wrong or incomplete complementary physics bank')
    cached=bound(reg['reference_native_bank']);entry=next(c for c in cached['candidates'] if c['point']=='100')
    fold=next(f for f in protocol['tasks']['3class']['folds']['source'] if f['fold']==0)
    ids=design['all_full_TRAIN_image_indices'];job=manifest['jobs'][0]
    if len(ids)!=420 or bank['image_indices']!=ids or fold['train_signature']!=design['original_source0_TRAIN_signature']:
        raise ValueError('Original420-image ownTRAIN context required')
    endpoint=dict(path=entry['endpoint_path'],sha256=entry['endpoint_sha256'])
    if not entry['readout_eligible'] or entry['image_indices']!=ids:raise ValueError('Reference native eligibility/support changed')
    reference,streams=load_paths(endpoint,ids,'3class',job['decision_readout'])
    if any(canonical_setting(r['setting'])!=canonical_setting(entry['candidate']) for r in reference):
        raise ValueError('Cached reference physical/input identity changed; metadata IDs are not model parameters')
    candidate,other=load_paths(bank['endpoint'],ids,'3class',job['decision_readout'],design['frozen_candidate'])
    if streams!=other or {r['source_id'] for r in candidate}!=set(fold['train_ids']):
        raise ValueError('Physical seeds/slots/source/noise/class pairing differs')
    point=design['frozen_candidate'];old=entry['candidate']
    if any(point[n]!=old[n] for n in ('evidence_case','mapping_sha256','gain','contrast','window_ms')):
        raise ValueError('Frozen sensory evidence/scaling/input differs from reference')
    if old['circuit']['tau_nmda_ms']!=100. or point['circuit']['sensory_event_scale']!=2.5:
        raise ValueError('Exact original/default reference and locked sensory point required')
    train=own_rows(protocol['dataset']['trials_path'],'3class',fold)
    if len(train)!=8400 or training_signature(train)!=fold['train_signature'] or len({r['subject_id'] for r in train})!=20:
        raise ValueError('All20people and all8400 original ownTRAIN observations required')
    anchor=bound(reg['reference_report_review'])
    reference_result=bound(reg['reference_report'])
    if (anchor['status']!='verified_reference_objective' or anchor['reference']['result']!=reg['reference_report']
            or reference_result['status']!='TRAIN_calibration_locked'
            or reference_result['native_paths']!=1260 or reference_result['human_TRAIN_rows']!=8400):
        raise ValueError('Byte-exact independently verified full-support reference reporter required')
    return reg,protocol,fold,train,dict(candidate=candidate,reference=reference)


def screen(policy,bank,output):
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every full ownTRAIN choice screen')
    cpu,tick=time.process_time(),time.monotonic();reg,protocol,fold,train,rows=inputs(policy,bank)
    target=make_target(train,3,norms=fold['norms']);scores={n:metrics(v,3,target.matrix) for n,v in rows.items()}
    guards={g:scores['candidate'][g]<=scores['reference'][g]+1e-12 for g in GUARDS}
    result=dict(schema='full_ownTRAIN_sensory_a2p5_native_choice_screen_v30',status='TRAIN_choice_screen_complete',
        policy=bind(policy),bank=bind(bank),all_cells=scores,choice_guards=guards,
        eligible_for_matched_report=all(guards.values()),response_matrices={n:make_native(v,3).matrix.tolist() for n,v in rows.items()},
        human_response_matrix=target.matrix.tolist(),original_ownTRAIN_signature=fold['train_signature'],
        human_rows=8400,images=420,people=20,native_paths_per_arm=1260,actual_neural_repeats=3,
        new_human_fits=0,held_human_outcomes_read=False,best_replaced=False,human_fit_accepted=False,goal_complete=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(output,result);return result


def review_choices(producer,output):
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every independent scalar review')
    cpu,tick=time.process_time(),time.monotonic();saved=read(producer)
    reg,protocol,fold,train,rows=inputs(saved['policy']['path'],saved['bank']['path'])
    if saved['policy']!=bind(saved['policy']['path']) or saved['bank']!=bind(saved['bank']['path']):raise ValueError('Bound choice inputs changed')
    independent=[];sources=set(fold['train_ids'])
    with Path(protocol['dataset']['trials_path']).open(encoding='utf-8-sig',newline='') as stream:
        for row in csv.DictReader(stream):
            if row['task']!='3class' or row['source_id'] not in sources:continue
            for n in ('noise_level','decision_time_s','reaction_time_s','confidence_0_100'):row[n]=float(row[n]) if row[n] else float('nan')
            for n in ('true_label_vision','choice_vision'):row[n]=int(row[n]) if row[n] else -1
            for n in ('valid_choice','valid_DT','valid_RT','valid_C'):
                if row[n] not in ('True','False'):raise ValueError('Original validity masks required')
                row[n]=row[n]=='True'
            independent.append(row)
    if training_signature(independent)!=fold['train_signature']:raise ValueError('Independent source membership differs')
    human=response_counts(independent,True,3);scores={n:scalar_metrics(human,response_counts(v,False,3),3) for n,v in rows.items()}
    if any(abs(x-saved['all_cells'][n][k])>1e-12 for n,v in scores.items() for k,x in v.items()):
        raise ValueError('Independent scalar response weighting differs')
    guards={g:scores['candidate'][g]<=scores['reference'][g]+1e-12 for g in GUARDS}
    if guards!=saved['choice_guards'] or all(guards.values())!=saved['eligible_for_matched_report']:
        raise ValueError('Original choice gate changed')
    result=dict(schema='independent_full_ownTRAIN_sensory_choice_review_v30',status='verified',producer=bind(producer),
        policy=saved['policy'],bank=saved['bank'],all_cells=scores,choice_guards=guards,eligible_for_matched_report=all(guards.values()),
        original_ownTRAIN_signature=fold['train_signature'],new_human_fits=0,held_human_outcomes_read=False,
        human_fit_accepted=False,goal_complete=False,actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(output,result);return result


def prepared(choice_review):
    proof=read(choice_review);choices=bound(proof['producer'])
    if proof['status']!='verified' or proof['policy']!=choices['policy'] or proof['bank']!=choices['bank']:
        raise ValueError('Complete independent choice review required')
    reg,protocol,fold,train,rows=inputs(proof['policy']['path'],proof['bank']['path'])
    if not proof['eligible_for_matched_report'] or not all(proof['choice_guards'].values()):
        raise ValueError('Failed native choices cannot be rescued by reporting fits')
    return proof,reg,fold,train,rows


def fit(choice_review,output):
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('Reconcile live/terminal attempt; never duplicate a fit')
    cpu,tick=time.process_time(),time.monotonic()
    proof,reg,fold,train,rows=prepared(choice_review);output.mkdir(parents=True)
    plan=dict(schema='full_ownTRAIN_sensory_one_reporter_cached_reference_plan_v30',choice_review=bind(choice_review),
        policy=proof['policy'],output=str(output),fit_cells=['candidate'],cached_reference=reg['reference_report'],
        prior_costs=reg['prior_costs'],max_single_thread_fitters=2,held_human_outcomes_read=False,goal_complete=False)
    write_json(output/'plan.json',plan)
    def progress(value):
        if time.monotonic()-tick>reg['worker_watchdog_seconds']:raise TimeoutError('Operational reporting watchdog')
        data=dict(value,pid=os.getpid(),elapsed_seconds=time.monotonic()-tick,task='3class',cell='candidate')
        write_json(output/'progress.json',data);print('SENSORY_FULLTRAIN '+json.dumps(data),flush=True)
    progress(dict(phase='matched_candidate_worker_started',status='running'))
    from tools.cpu_fit_slots import reserve
    from behavioral.research.nmda_charge_reporting import calibrate
    error=None;result={}
    try:
        with reserve(ROOT.parent/'work/cpu_fit_slots',timeout=60):
            result=calibrate(train,rows['candidate'],3,fold,output/'candidate',reg['attempt_watchdogs_seconds'],progress)
    except Exception as exc:
        error=type(exc).__name__+': '+str(exc)
        raise
    finally:
        path=output/'candidate/TRAIN_result.json'
        ledger=dict(schema='terminal_full_ownTRAIN_sensory_reporter_ledger_v30',status='attempt_terminal',plan=bind(output/'plan.json'),
            pid=os.getpid(),candidate_status=result.get('status','failed_before_result'),error=error,
            candidate_result=bind(path) if path.exists() else None,cached_reference=reg['reference_report'],
            actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
            previous=reg['prior_costs'],all_prior_costs_retained=True,no_reference_refit=True,held_human_outcomes_read=False,
            human_fit_accepted=False,goal_complete=False)
        write_json(output/'outer_ledger.json',ledger)
        progress(dict(phase='attempt_terminal',status=ledger['candidate_status']))
    return ledger


def review_fit(fits,output):
    fits,output=Path(fits).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every independent matched-report review')
    cpu,tick=time.process_time(),time.monotonic();ledger=read(fits/'outer_ledger.json');plan=bound(ledger['plan'])
    if ledger['status']!='attempt_terminal':raise ValueError('Fitter is not terminal')
    proof,reg,fold,train,rows=prepared(plan['choice_review']['path'])
    anchor=Path(reg['reference_report']['path'])
    reference=verify_one(anchor.parent,reg['reference_report'],train,rows['reference'],fold,3)
    if ledger['candidate_status']=='TRAIN_calibration_locked':
        candidate=verify_one(fits/'candidate',ledger['candidate_result'],train,rows['candidate'],fold,3)
        a,b=candidate['families']['M1'],reference['families']['M1']
        comparison=dict(candidate=a,reference=b,joint_relative_improvement=1-a['components']['total']/b['components']['total'],
            candidate_minus_reference={n:a['raw'][n]-b['raw'][n] for n in b['raw']})
    else:candidate=dict(status='invalid_attempt_preserved_no_valid_score');comparison=None
    result=dict(schema='independent_full_ownTRAIN_sensory_reporter_review_v30',status='verified_available_invalid_preserved',
        ledger=bind(fits/'outer_ledger.json'),choice_review=plan['choice_review'],candidate=candidate,reference=reference,comparison=comparison,
        full_original_ownTRAIN_images=420,native_repeats_per_image=3,cached_reference_replayed_not_refitted=True,
        held_human_outcomes_read=False,best_replaced=False,human_fit_accepted=False,goal_complete=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--action',required=True,choices=['screen','review-choices','fit','review-fit'])
    for n in ('policy','bank','producer','choice-review','fits','output'):p.add_argument('--'+n,type=Path)
    a=p.parse_args()
    if a.action=='screen':r=screen(a.policy,a.bank,a.output)
    elif a.action=='review-choices':r=review_choices(a.producer,a.output)
    elif a.action=='fit':r=fit(a.choice_review,a.output)
    else:r=review_fit(a.fits,a.output)
    print(json.dumps(dict(status=r['status'],eligible=r.get('eligible_for_matched_report'))))
