"""Describe the new K4 NMDA pilot's TRAIN-only response-bias tradeoff, no fit."""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_n]='1'
from pathlib import Path
from datetime import datetime,timezone
import json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from tools.nmda_train_confirmation_api import BASE,read,sha,bind
from tools.kaggle_parallel_vision import write_json


def run(registration):
    cpu,tick=time.process_time(),time.monotonic();reg=read(registration)
    for n,h in reg['source_sha256'].items():
        if sha(ROOT/n)!=h:raise ValueError('Registered diagnostic source changed')
    for spec in (reg['choice_report'],reg['choice_review'],reg['jobs_manifest']):
        if bind(spec['path'])!=spec:raise ValueError('Previously verified TRAIN artifact changed')
    report,review=read(reg['choice_report']['path']),read(reg['choice_review']['path'])
    if review['status']!='verified' or review['producer_report']!=reg['choice_report']:
        raise ValueError('Independent original response replay required')
    job=next(j for j in read(reg['jobs_manifest']['path'])['jobs'] if j['tasks']==['4class'])
    phase='NMDA_area75_paired_ownTRAIN_R3_images'
    groups=sorted({(i['noise_level'],i['label']) for b in job['native_plan']['batches']
                   if b['phase']==phase for i in b['items'] if i is not None})
    if len(groups)!=20:raise ValueError('All5noises x4classes required')
    classes=['car','cow','cup','pear'];names=classes+['tie','no_decision']
    data=report['response_matrices'];human=np.asarray(data['K4_W100']['human_response_matrix'])
    reference=np.asarray(data['K4_W100']['model_response_matrix']);candidate=np.asarray(data['K4_W75']['model_response_matrix'])
    if (human.shape!=(20,6) or reference.shape!=human.shape or candidate.shape!=human.shape
            or not np.array_equal(human,data['K4_W75']['human_response_matrix'])
            or any(not np.allclose(a.sum(axis=1),1,rtol=0,atol=1e-12) for a in (human,reference,candidate))):
        raise ValueError('Original response matrices differ')
    hp,rp,cp=(a.mean(axis=0) for a in (human,reference,candidate))
    for key,p in [('K4_W100',rp),('K4_W75',cp)]:
        if abs(float(np.max(np.abs(p-hp)))-report['all_cells'][key]['max_response_bias'])>1e-12:
            raise ValueError('Global balanced response-bias replay disagrees')
    conditions=[]
    for n,(noise,label) in enumerate(groups):
        conditions.append(dict(noise_level=noise,true_class=classes[label],
            human_response=human[n].tolist(),reference_response=reference[n].tolist(),candidate_response=candidate[n].tolist(),
            candidate_minus_reference=(candidate[n]-reference[n]).tolist(),
            reference_accuracy_residual=float(reference[n,label]-human[n,label]),
            candidate_accuracy_residual=float(candidate[n,label]-human[n,label])))
    global_deltas=[]
    for i,name in enumerate(names):
        contributions=[]
        for label in range(4):
            subset=[n for n,(_,y) in enumerate(groups) if y==label]
            contributions.append(dict(true_class=classes[label],
                reference_bias_contribution=float(np.mean(reference[subset,i]-human[subset,i])/4),
                candidate_bias_contribution=float(np.mean(candidate[subset,i]-human[subset,i])/4)))
        global_deltas.append(dict(response=name,human=float(hp[i]),reference=float(rp[i]),candidate=float(cp[i]),
            reference_bias=float(rp[i]-hp[i]),candidate_bias=float(cp[i]-hp[i]),
            absolute_bias_change=float(abs(cp[i]-hp[i])-abs(rp[i]-hp[i])),by_true_class=contributions))
    output=Path(reg['output'])
    if output.exists():raise FileExistsError('Preserve every diagnostic outcome')
    result=dict(schema='K4_fixed_head_NMDA_pilot_bias_attribution_v29',status='verified_descriptive_TRAIN_diagnostic_not_fit',
        registration=bind(registration),source_context='source_0',images=170,people=20,human_observations=3400,
        actual_repeats=3,classes=names,global_responses=global_deltas,conditions=conditions,
        worst_reference_response=names[int(np.argmax(np.abs(rp-hp)))],worst_candidate_response=names[int(np.argmax(np.abs(cp-hp)))],
        neural_or_visual_cause_identified=False,new_native_paths=0,new_human_fits=0,held_human_outcomes_used=False,
        reuses_only_previously_verified_TRAIN_matrices=True,changes_any_model_or_acceptance=False,
        best_replaced=False,human_fit_accepted=False,goal_complete=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(output,result);return result


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--registration',type=Path,required=True)
    r=run(p.parse_args().registration)
    print(json.dumps(dict(status=r['status'],worst_reference=r['worst_reference_response'],worst_candidate=r['worst_candidate_response'],responses=r['global_responses'])))
