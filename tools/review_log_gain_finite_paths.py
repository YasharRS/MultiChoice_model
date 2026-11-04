"""Independent reconstruction of the fixed-seed equal-R3 actual-path control."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib
import json
import math
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.population_gain_api import BASE,read,bind
from tools.fit_log_population_gain import checked_inputs
from tools.fit_population_gain import REG as PARENT_REG
from tools.review_population_gain import original_rows,matrix,loss,close
from tools.review_native_aware_choices_repair01 import scalar_metrics
from tools.kaggle_parallel_vision import write_json


def review(output):
    cpu,tick=time.process_time(),time.monotonic();output=Path(output)
    if output.exists():raise FileExistsError('Preserve independent review')
    controlpath=BASE/'log_gain_equal_path_control_01.json';control=read(controlpath);reg=read(control['registration']['path'])
    if bind(control['registration']['path'])!=control['registration'] or bind(reg['source']['path'])!=reg['source']:
        raise ValueError('Prospective actual-path rule changed')
    fitproof=read(reg['fit_review']['path']);producer=read(fitproof['producer']['path'])
    if fitproof['status']!='verified' or fitproof['producer']!=bind(fitproof['producer']['path']):raise ValueError('Frozen innerTRAIN model required')
    policy,c=checked_inputs();k=c['k'];protocol=read(read(PARENT_REG)['protocol']['path'])
    rows=original_rows(protocol,'3class',set(c['source_fold']),c['fold']);margins=c['fold']['human_human_margins']
    table={gain:{(r['index'],r['repeat']):r for r in rr} for gain,rr in c['paths'].items()};selected=[]
    if len(control['selected_actual_paths'])!=450:raise ValueError('Wrong actual path count')
    for draw in control['selected_actual_paths']:
        i,r=draw['index'],draw['repeat'];ref=table[1.][i,r]
        alpha=producer['folds'][c['source_fold'][ref['source_id']]]['fit']['alpha']
        u=int(hashlib.sha256(('seed0|log-gain-equal-path-control|'+str(i)+'|'+str(r)).encode()).hexdigest()[:16],16)/float(2**64)
        expected=.5 if u<alpha/2 else 2. if u<alpha else 1.
        if draw['fraction']!=expected or draw['alpha']!=alpha:raise ValueError('Outcome-dependent draw or changed seed')
        row=table[expected][i,r]
        if draw['physical_native_path']!=row['physical_native_path']:raise ValueError('Chosen outcome is not its actual native path')
        selected.append(row)
    if len({(r['index'],r['repeat']) for r in selected})!=450:raise ValueError('Duplicated image/repeat')
    h,cm,rm=matrix(rows,True,k),matrix(selected,False,k),matrix(c['paths'][1.],False,k)
    candidate,reference=scalar_metrics(h,cm,k),scalar_metrics(h,rm,k)
    for label,expected in (('candidate_metrics',candidate),('reference_metrics',reference)):
        for name,value in expected.items():close(value,control[label][name],'Independently recounted endpoint differs')
    guards={n:candidate[n]<=reference[n]+1e-12 for n in policy['choice_guards']}
    folds=[]
    for inner in range(5):
        ss={s for s,f in c['source_fold'].items() if f==inner};subset=lambda rr:[r for r in rr if r['source_id'] in ss]
        human=matrix(subset(rows),True,k);cc=matrix(subset(selected),False,k);rr=matrix(subset(c['paths'][1.]),False,k)
        a,b=loss(human,cc,k,margins),loss(human,rr,k,margins)
        close(a,control['conditional_inner_folds'][inner]['candidate_loss'],'Fold score differs')
        close(b,control['conditional_inner_folds'][inner]['reference_loss'],'Reference fold differs')
        folds.append((a,b))
    gain=1-sum(a for a,b in folds)/sum(b for a,b in folds);improved=sum(a<b-1e-12 for a,b in folds)
    close(gain,control['conditional_choice_loss_improvement'],'Mean loss gain differs')
    readiness=all(guards.values()) and gain>=.05 and improved>=3
    if guards!=control['choice_guards'] or readiness!=control['readiness_check_pass']:raise ValueError('Original guard/readiness differs')
    result=dict(schema='independent_equal_R3_native_log_gain_control_review_v30',status='verified',
        recorded_at=datetime.now(timezone.utc).isoformat(),producer=bind(controlpath),fit_review=reg['fit_review'],
        actual_paths_checked=450,neural_repetitions_per_image_per_arm=3,new_neural_paths=0,new_human_fits=0,
        candidate_metrics=candidate,reference_metrics=reference,choice_guards=guards,
        conditional_choice_loss_improvement=gain,improved_folds=improved,readiness_check_pass=readiness,
        independent_original_target_recount=True,independent_draw_rule_replayed=True,
        mean_increase_not_controlled=True,conditional_adaptive_pilot_not_outervalidation=True,
        new_observer_fits=0,best_replaced=False,human_fit_accepted=False,goal_complete=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(output,result);return result


if __name__=='__main__':
    r=review(BASE/'log_gain_equal_path_review_01.json');print(json.dumps(dict(status=r['status'],readiness=r['readiness_check_pass'],gain=r['conditional_choice_loss_improvement'])))
