"""Independent scalar native/human choice metrics, masks and feasibility."""
import os
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_name]='1'
import argparse
import json
from pathlib import Path
import time
from tools.screen_class_mix_step_native import inputs,GUARDS
from tools.review_native_aware_choices_repair01 import response_counts,scalar_metrics
from tools.seal_nmda_charge_image_review import read,meta,write_new


def review(producer,output):
    cpu,tick=time.process_time(),time.monotonic();report=read(producer)
    if meta(report['registration']['path'])!=report['registration']:raise ValueError('Registered policy changed')
    reg,bank,fold,train,rows,entries,scope=inputs(report['registration']['path'],report['native_bank']['path'])
    human=response_counts(train,True,4)
    computed={name:scalar_metrics(human,response_counts(rr,False,4),4) for name,rr in rows.items()}
    if any(abs(v-report['reference_metrics'][k])>1e-12 for k,v in computed['reference'].items()):
        raise ValueError('Independent reference metrics differ')
    cases=[]
    for entry in report['cases']:
        name=entry['id'];values=computed[name]
        if any(abs(v-entry['choice_metrics'][k])>1e-12 for k,v in values.items()):
            raise ValueError('Independent native metrics differ')
        guards={g:values[g]<=computed['reference'][g]+1e-12 for g in GUARDS}
        eligible=scope['native_controls_eligible'][name] and all(guards.values())
        if (entry['choice_guards']!=guards or entry['eligible_for_matched_TRAIN_observer_calibration']!=eligible
                or entry['joint_objective'] is not None):raise ValueError('Original feasibility/no-fake-score rule changed')
        cases.append(dict(id=name,choice_guards=guards,independent_metrics=values,
            eligible_for_matched_TRAIN_observer_calibration=eligible))
    if (scope!=report['scope'] or report['original_human_human_margins']!=fold['human_human_margins']):
        raise ValueError('Original TRAIN signatures/margins changed')
    result=dict(schema='independent_native_mix_step_TRAIN_choice_review_v29',status='verified',
        producer=meta(producer),registration=report['registration'],native_bank=report['native_bank'],
        scope=scope,cases=cases,reference_metrics=computed['reference'],
        independent_scalar_subject_source_balancing=True,observer_fits=0,
        held_human_outcomes_read=False,best_replaced=False,human_fit_accepted=False,
        Wang_added_value_established=False,goal_complete=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_new(output,result)
    print(json.dumps(dict(status='verified',qualified=[c['id'] for c in cases if c['eligible_for_matched_TRAIN_observer_calibration']])))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--producer',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();review(a.producer,a.output)
