"""Recount original TRAIN responses and raw native categories with scalar code."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.protected_kinetic_api import read,bind
from tools.screen_protected_kinetic_choices import inputs,REG
from tools.review_population_gain import original_rows,matrix,compare_matrix,close,loss
from tools.review_native_aware_choices_repair01 import scalar_metrics
from tools.kaggle_parallel_vision import write_json
from behavioral.research.pooled_protocol import training_signature
GUARDS=('choice_jsd','accuracy_mae','max_response_bias','tie_fraction','timeout_fraction')


def review(producer,output):
    producer,output=Path(producer).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve independent choice reviews')
    tick,cpu=time.monotonic(),time.process_time();saved=read(producer)
    reg,scope,protocol,fold,_,_,rows,controls=inputs(saved['native_bank']['path'])
    if saved['registration']!=bind(REG) or saved['policy']!=reg['policy']:raise ValueError('Prospective behavioral authority differs')
    if bind(saved['native_bank']['path'])!=saved['native_bank']:raise ValueError('Actual bank changed')
    pilot=original_rows(protocol,'3class',set(saved['pilot_source_ids']),fold)
    if (len(pilot)!=2700 or training_signature(pilot)!=saved['pilot_TRAIN_signature']
        or saved['original_TRAIN_signature']!=fold['train_signature'] or saved['original_TRAIN_rows']!=8400):
        raise ValueError('Independently recounted original TRAIN rows differ')
    human=matrix(pilot,True,3);compare_matrix(saved['human_response_matrix'],human);margins=fold['human_human_margins'];models={}
    if saved['human_human_margins']!=margins:raise ValueError('Original200TRAIN human-human margins differ')
    for name,paths in rows.items():
        m=matrix(paths,False,3);compare_matrix(saved['models'][name]['response_matrix'],m)
        values=scalar_metrics(human,m,3);objective=loss(human,m,3,margins)
        for n,v in values.items():close(v,saved['models'][name]['metrics'][n],'Separate native choice metric differs')
        close(objective,saved['models'][name]['choice_loss'],'Original normalized objective differs')
        if saved['models'][name]['actual_native_paths']!=405:raise ValueError('Missing true native repeats')
        models[name]=dict(metrics=values,choice_loss=objective)
    noimage={g:[sum(human[g[0],c][col] for c in range(3))/3 for col in range(5)] for g in human}
    compare_matrix(saved['noimage']['response_matrix'],noimage)
    close(loss(human,noimage,3,margins),saved['noimage']['choice_loss'],'No-image frequency control differs')
    for n,v in scalar_metrics(human,noimage,3).items():close(v,saved['noimage']['metrics'][n],'No-image separate metric differs')
    if set(saved['guards'])!=set(GUARDS):raise ValueError('Every original choice guard is required')
    guards={g:models['N120']['metrics'][g]<=models['reference']['metrics'][g]+1e-12 for g in GUARDS}
    eligible=bool(controls and all(guards.values()))
    if (guards!=saved['guards'] or eligible!=saved['eligible_for_matched_observers']
        or controls!=saved['native_controls_eligible'] or saved['full_joint_J'] is not None):raise ValueError('Choice gate or claimed objective differs')
    lossref=models['reference']['choice_loss'];gain=1-models['N120']['choice_loss']/lossref if lossref else 0.
    close(gain,saved['choice_loss_relative_improvement'],'Relative gain differs')
    leave=[]
    for repeat in (0,1,2):
        a=matrix([r for r in rows['N120'] if r['repeat']!=repeat],False,3);b=matrix([r for r in rows['reference'] if r['repeat']!=repeat],False,3)
        leave.append(loss(human,a,3,margins)-loss(human,b,3,margins))
    if len(saved['paired_leave_one_repeat_choice_differences'])!=3:raise ValueError('All three conditional leave-one-repeat diagnostics required')
    for a,b in zip(leave,saved['paired_leave_one_repeat_choice_differences']):close(a,b,'Conditional paired-repeat diagnostic differs')
    variance=2/3*sum((v-sum(leave)/3)**2 for v in leave)
    close(variance,saved['conditional_R3_choice_difference_variance'],'Conditional neural variance differs')
    result=dict(schema='independent_exact_protected_kinetic_choice_review_v30',status='verified',recorded_at=datetime.now(timezone.utc).isoformat(),
        producer=bind(producer),registration=saved['registration'],native_bank=saved['native_bank'],human_rows_recounted=2700,actual_native_paths_per_model=405,
        models=models,guards=guards,choice_loss_relative_improvement=gain,eligible_for_matched_observers=eligible,
        new_neural_paths=0,new_observer_fits=0,held_human_outcomes_read=False,best_replaced=False,human_fit_accepted=False,goal_complete=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('producer','output'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();r=review(a.producer,a.output);print(json.dumps(dict(status=r['status'],eligible=r['eligible_for_matched_observers'])))
