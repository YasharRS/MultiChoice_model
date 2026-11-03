"""Reuse a physical path only AFTER this context independently proposes it.

Never rewrite old f1 owners or import foreign adaptive parameters into a GP.
The sealed f2 suggestion is the new authorization to use an identical physical
measurement, with unchanged reference seeds/slots and no extra repetitions.
"""
import os
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[n]='1'
from pathlib import Path
from datetime import datetime,timezone
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,sha
from behavioral.research.wang_bo_observation import own_pilot_rows,calibrate
from behavioral.research.pooled_protocol import read_rows
from tools.fit_wang_bo_observers import checked_inputs as initial_inputs
from tools.fit_pooled_observation import read_native
from tools.check_native_precision_metrics import frequencies
from tools.wang_bo_adaptive_observer_inputs import bind,bound
from tools.kaggle_parallel_vision import write_json
REG=ROOT/'research/WANG_BO_INDEPENDENT_CACHE_REUSE_20261103_v29.json'
BASE=ROOT.parent/'work/pooled_human_fit_20261103_v29'
RUN='20261031t201300z-wang-gp-f1-20261103t022656z'

def inputs(reg):
    proposals=bound(reg['f2_proposals']);bank=bound(reg['native_bank']);policy=bound(reg['prior_policy']);obs=bound(policy['observer_geometry']);task,context=reg['task'],reg['context']
    selected=next(p for p in proposals['proposals'] if p['task']==task and p['context']==context)
    if len(selected['new_proposals'])!=1:raise ValueError('One independently proposed owncontext point required')
    point=selected['new_proposals'][0];member=next(m for m in bank['physical_candidates'] if m['task']==task and m['candidate']['id']==reg['physical_cached_candidate'])
    if (point['proposal_origin']!=context or point['candidate']['id']!=reg['logical_candidate_id']
            or {n:v for n,v in point['candidate'].items() if n!='id'}!={n:v for n,v in member['candidate'].items() if n!='id'}
            or bank['status']!='verified' or not member['readout_eligible'] or member['native_repeats_per_image']!=3
            or bind(member['endpoint_path'])!=reg['cached_endpoint']):raise ValueError('Proposed physics/cached source or control qualification differs')
    protocol,ids,samples,initial=initial_inputs(obs,task)
    if member['image_indices']!=ids:raise ValueError('Cached physical image scope differs')
    rows=read_native(member['endpoint_path']);job=next(j for j in bound(obs['native_jobs'])['jobs'] if j['tasks']==[task]);frequencies(rows,ids,samples,int(task[0]),job['decision_readout'])
    grouping,number=context.rsplit('_',1);fold=next(f for f in protocol['tasks'][task]['folds'][grouping] if f['fold']==int(number))
    return protocol,ids,samples,initial,rows,fold,point,member

def register():
    if REG.exists():raise FileExistsError('Preserve explicit new ownership/cache scope registration')
    frontier=BASE/'Wang_BO_f1_frontier_review_01.json';f=read(frontier)
    if len(f['independently_proposed_cache_matches'])!=1:raise ValueError('Exactly the reviewed cache reuse case required')
    match=f['independently_proposed_cache_matches'][0]
    if (match['task'],match['context'])!=('3class','source_2') or not match['readout_eligible']:raise ValueError('Do not change scope based on a cached score')
    policy=ROOT/'research/WANG_BO_ADAPTIVE_OBSERVER_POLICY_20261103_v29.json';p=read(policy);obs=bound(p['observer_geometry'])
    names=('tools/fit_proposed_native_cache.py','tools/review_proposed_native_cache.py','tools/observer_replay_roundoff.py','behavioral/research/wang_bo_observation.py')
    r=dict(schema='prospective_independently_proposed_native_cache_reuse_v29',registered_at=datetime.now(timezone.utc).isoformat(),
        frontier_review=bind(frontier),f2_proposals=bind(BASE/'Wang_BO_ownTRAIN_GP_after_f1_01/proposals.json'),prior_policy=bind(policy),
        native_bank=bind(ROOT.parent/'work/kaggle_parallel_vision'/RUN/'verified_01/comparison.json'),
        source_sha256={n:sha(ROOT/n) for n in names},task=match['task'],context=match['context'],logical_candidate_id=match['logical_candidate_id'],physical_cached_candidate=match['physical_cached_candidate'],cached_endpoint=match['endpoint'],
        authorization='A new explicit f2 logical ownership, justified by its already frozen independently selected exact parameters. No amendment of old f1owners or foreign target/loss import. Physical records remain byte-exact.',
        per_fit_watchdog_seconds=obs['per_fit_watchdog_seconds'],confidence_max_nfev=obs['confidence_max_nfev'],
        same7parameter_reporter=True,static_q95_and_SNN_connector_unchanged=True,actual_cached_native_paths=540,native_repeats_per_image=3,
        no_extra_independent_repetitions=True,prior_local_ledger=bind(BASE/'Wang_BO_ownTRAIN_GP_after_f1_01/proposals.json'),new_GPU_submissions=0,new_Wang_paths=0,held_outcomes_used=False,human_fit_accepted=False,goal_complete=False)
    inputs(r);write_json(REG,r);return r

def run(output):
    output=Path(output).resolve();reg=read(REG);tick,cpu=time.monotonic(),time.process_time()
    if output.exists():raise FileExistsError('Observe existing cached-point fit; never repeat it')
    for n,d in reg['source_sha256'].items():
        if sha(ROOT/n)!=d:raise ValueError('Prospective cache scope/fitter/reviewer changed')
    protocol,ids,samples,initial,native,fold,point,member=inputs(reg)
    human=[r for r in read_rows(protocol['dataset']['trials_path']) if r['task']==reg['task']];train,proof=own_pilot_rows(human,fold,reg['context'].rsplit('_',1)[0],{samples[i]['source_id'] for i in ids})
    if proof['original_ownTRAIN_signature']!=point['original_ownTRAIN_signature'] or proof['pilot_TRAIN_signature']!=point['pilot_TRAIN_signature']:raise ValueError('Own human TRAIN scope differs from the independently generated proposal')
    values=[r for r in native if r['source_id'] in set(proof['source_ids'])];output.mkdir(parents=True)
    write_json(output/'plan.json',dict(registration=bind(REG),TRAIN_proof=proof,new_ownership=reg['logical_candidate_id'],original_physical_member=member,model_is_full_native_Wang=True,new_GPU_submissions=0,new_Wang_paths=0,held_outcomes_used=False))
    def progress(d):write_json(output/'progress.json',dict(d,task=reg['task'],context=reg['context'],cached_native_reuse=True))
    fit=calibrate(train,values,int(reg['task'][0]),fold,output/'report_fit',limits=reg['per_fit_watchdog_seconds'],max_nfev=reg['confidence_max_nfev'],progress=progress)
    result=dict(schema='independently_proposed_cached_native_reporting_result_v29',status=fit['status'],registration=bind(REG),plan=bind(output/'plan.json'),TRAIN_result=bind(output/'report_fit/TRAIN_result.json'),
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,prior_local_ledger=reg['prior_local_ledger'],new_GPU_submissions=0,new_Wang_paths=0,extra_repetitions_claimed=0,held_outcomes_used=False,human_fit_accepted=False,goal_complete=False)
    write_json(output/'result.json',result);return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--register',action='store_true');p.add_argument('--output',type=Path);a=p.parse_args()
    if a.register:r=register()
    else:
        from tools.cpu_fit_slots import reserve
        with reserve(ROOT.parent/'work/cpu_fit_slots',timeout=60):r=run(a.output)
    print(json.dumps(dict(status=r.get('status'))))
