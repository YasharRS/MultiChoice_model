"""Scalar replay from original TRAIN rows/native paths, independent of matrices."""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_n]='1'
from pathlib import Path
from datetime import datetime,timezone
import argparse,json,sys,time,math
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.nmda_train_confirmation_api import BASE,read,bind
from tools.screen_nmda_charge_choices import inputs
from tools.review_native_aware_choices_repair01 import response_counts
from tools.kaggle_parallel_vision import write_json


def near(a,b):
    if abs(a-b)>1e-12:raise ValueError('Independent scalar/matrix bias discrepancy')


def review(report,output):
    tick,cpu=time.monotonic(),time.process_time();report,output=Path(report).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve independent bias replay')
    producer=read(report);reg=read(producer['registration']['path'])
    if producer['registration']!=bind(producer['registration']['path']):raise ValueError('Diagnostic registration changed')
    old=read(reg['choice_report']['path'])
    _,_,cells,rows,contexts=inputs(old['registration']['path'],old['native_bank']['path'])
    human=response_counts(contexts['4class']['train'],True,4)
    reference=response_counts(rows['K4_W100'],False,4);candidate=response_counts(rows['K4_W75'],False,4)
    classes=['car','cow','cup','pear'];groups=sorted(human)
    if len(groups)!=20 or len(contexts['4class']['train'])!=3400:raise ValueError('Original pilot scope differs')
    for record in producer['conditions']:
        g=record['noise_level'],classes.index(record['true_class'])
        for key,actual in [('human_response',human),('reference_response',reference),('candidate_response',candidate)]:
            for a,b in zip(record[key],actual[g]):near(a,b)
    for column,record in enumerate(producer['global_responses']):
        h=math.fsum(human[g][column] for g in groups)/20
        r=math.fsum(reference[g][column] for g in groups)/20
        c=math.fsum(candidate[g][column] for g in groups)/20
        for name,v in [('human',h),('reference',r),('candidate',c),('reference_bias',r-h),('candidate_bias',c-h),('absolute_bias_change',abs(c-h)-abs(r-h))]:near(record[name],v)
        for contribution in record['by_true_class']:
            label=classes.index(contribution['true_class']);subset=[g for g in groups if g[1]==label]
            near(contribution['reference_bias_contribution'],math.fsum(reference[g][column]-human[g][column] for g in subset)/20)
            near(contribution['candidate_bias_contribution'],math.fsum(candidate[g][column]-human[g][column] for g in subset)/20)
    pear=[g for g in groups if g[1]==3]
    result=dict(schema='independent_K4_NMDA_TRAIN_bias_attribution_replay_v29',status='verified',
        producer=bind(report),original_behavior_policy=old['registration'],
        independently_recounted_original_TRAIN_rows=3400,native_paths_per_point=510,
        every_condition_response_and_class_contribution_replayed=True,
        mean_Pear_to_Cup=dict(human=math.fsum(human[g][2] for g in pear)/5,
            reference=math.fsum(reference[g][2] for g in pear)/5,candidate=math.fsum(candidate[g][2] for g in pear)/5),
        interpretation='Area75reducesPearover-response but increasesCowover-response; humanPear-to-Cup errors remain underrepresented. This is a TRAIN-specific error-pattern finding, not proof that SNN or Wang alone is the cause.',
        new_native_paths=0,new_fits=0,held_human_outcomes_used=False,human_fit_accepted=False,goal_complete=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--report',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=review(a.report,a.output);print(json.dumps(dict(status=r['status'],Pear_to_Cup=r['mean_Pear_to_Cup'])))
