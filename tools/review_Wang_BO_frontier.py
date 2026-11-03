"""OwnTRAIN search frontier after real native f1; never a held model ranking."""
from pathlib import Path
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,sha
from tools.wang_bo_adaptive_observer_inputs import bind,bound
from tools.compare_owned_counter_TRAIN import choice_metrics
from behavioral.research.wang_bo_search import CONSTRAINTS
from tools.kaggle_parallel_vision import write_json
BASE=ROOT.parent/'work/pooled_human_fit_20261103_v29'

def review(output):
    output=Path(output).resolve();tick,cpu=time.monotonic(),time.process_time()
    if output.exists():raise FileExistsError('Retain every frontier/bottleneck review')
    fits=BASE/'Wang_BO_adaptive_observers_01';sealpath=BASE/'Wang_BO_adaptive_observers_TRAIN_review_01/TRAIN_verification.json';ledger=read(fits/'outer_ledger.json');seal=read(sealpath);reg=bound(ledger['registration']);policy=bound(reg['policy']);old=bound(policy['initial_TRAIN_review'])
    if seal['observer_ledger']!=bind(fits/'outer_ledger.json') or seal['held_evaluation_performed'] or seal['status'] not in ('verified','verified_available_invalid_preserved'):raise ValueError('Independent TRAIN seal required')
    checked={(c['task'],c['context'],c['arm']):c for c in old['checked']+seal['checked']};rows=[];contexts=[]
    for a in ledger['attempts']:
        task=a['task'];k=int(task[0]);saved=bound(a['result'])
        for ctx in saved['contexts']:
            ref=bound(ctx['models']['reference']['TRAIN_result']);baseline=choice_metrics(ref['calibrations']['parametric']['training'],k);local=[]
            for arm,model in ctx['models'].items():
                row=dict(task=task,context=ctx['name'],arm=arm,status=model['status'],adaptive=arm.startswith('bo-v29-'),J=None,choice_admissible=False)
                if model['status']=='TRAIN_calibration_locked':
                    if (task,ctx['name'],arm) not in checked or checked[task,ctx['name'],arm]['TRAIN_result']!=model['TRAIN_result']:raise ValueError('Unverified actual model score')
                    fitted=bound(model['TRAIN_result']);m=choice_metrics(fitted['calibrations']['parametric']['training'],k);dif={n:m[n]-baseline[n] for n in CONSTRAINTS};o=fitted['v29_objective']
                    row.update(J=o['total'],raw=o['raw'],components={n:o[n] for n in ('choice_component','time_component','confidence_component')},choice_guard_differences=dif,choice_admissible=max(dif.values())<=1e-12,TRAIN_result=model['TRAIN_result'])
                local.append(row);rows.append(row)
            before=[r for r in local if not r['adaptive'] and r['choice_admissible']];after=[r for r in local if r['choice_admissible']]
            key=lambda r:(r['J'],r['arm']!='reference',r['arm']);b=min(before,key=key);c=min(after,key=key);refJ=ref['v29_objective']['total'];new=next(r for r in local if r['adaptive'])
            contexts.append(dict(task=task,context=ctx['name'],reference_J=refJ,initial_admissible_best=b['arm'],initial_best_J=b['J'],after_f1_admissible_best=c['arm'],after_f1_best_J=c['J'],
                initial_gain_fraction=(refJ-b['J'])/refJ,f1_incremental_gain_fraction=(b['J']-c['J'])/b['J'],
                new_native_status=new['status'],new_native_J=new['J'],new_joint_improves_reference=new['J'] is not None and new['J']<refJ,
                both_blocks_below_five_percent=(refJ-b['J'])/refJ<.05 and (b['J']-c['J'])/b['J']<.05))
    proposals=read(BASE/'Wang_BO_ownTRAIN_GP_after_f1_01/proposals.json');bank=read(ROOT.parent/'work/kaggle_parallel_vision/20261031t201300z-wang-gp-f1-20261103t022656z/verified_01/comparison.json');matches=[]
    for p in proposals['proposals']:
        for q in p['new_proposals']:
            setting={n:v for n,v in q['candidate'].items() if n!='id'}
            for oldpoint in bank['physical_candidates']:
                if oldpoint['task']==p['task'] and {n:v for n,v in oldpoint['candidate'].items() if n!='id'}==setting:
                    matches.append(dict(task=p['task'],context=p['context'],logical_candidate_id=q['candidate']['id'],physical_cached_candidate=oldpoint['candidate']['id'],endpoint=bind(oldpoint['endpoint_path']),readout_eligible=oldpoint['readout_eligible'],original_ownTRAIN_signature=q['original_ownTRAIN_signature'],pilot_TRAIN_signature=q['pilot_TRAIN_signature']))
    result=dict(schema='actual_native_Wang_f1_ownTRAIN_frontier_v29',observer_ledger=bind(fits/'outer_ledger.json'),TRAIN_review=bind(sealpath),source_sha256=sha(__file__),rows=rows,contexts=contexts,independently_proposed_cache_matches=matches,
        bottleneck_review='First ownadaptive native point improves no context jointscore versus reference; all past data and candidate failures remain. Inspect admissible percontext gains, not a retrospective global model. This is TRAIN evidence, not validated held improvement or proof that all Wang parameters fail.',
        next_action='Do not dispatch an unchanged blanket grid. First validate/use any exact independently proposed cached f2point under a NEW ownership registration, without rewriting old f1owners or charging new GPU repetitions. Preserve all other unmeasured f2suggestions; decide one failure-directed scope after review.',
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,new_fits=0,held_outcomes_used=False,changes_any_selection=False,human_fit_accepted=False,Wang_added_value_established=False,goal_complete=False)
    write_json(output,result);return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=review(a.output);print(json.dumps(dict(contexts=len(r['contexts']),new_joint_improvements=sum(c['new_joint_improves_reference'] for c in r['contexts']),two_flat_blocks=sum(c['both_blocks_below_five_percent'] for c in r['contexts']),exact_cache_matches=len(r['independently_proposed_cache_matches']))))
