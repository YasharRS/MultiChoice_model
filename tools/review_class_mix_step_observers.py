"""Independent task-generic time-LP and M1 start/objective/mean verification."""
import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_key]='1'
from pathlib import Path
import argparse
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from tools.nmda_charge_image_api import read,bind,sha
from tools.fit_class_mix_step_observers import prepared,verify_cached_positive
from tools.review_wang_bo_observers import check_calibration
from tools.review_mean_confidence_transfer import verify_model,recount
from tools.kaggle_parallel_vision import write_json


def verify_one(folder,spec,train,rows,fold,k):
    if bind(spec['path'])!=spec:raise ValueError('Bound fitted result changed')
    result=read(spec['path']);folder=Path(folder)
    if (result['status']!='TRAIN_calibration_locked' or result['native_paths']!=len(rows)
            or result['human_TRAIN_rows']!=len(train) or result['primary_confidence']!='M1'
            or result['confidence_fit_scale']!=100. or result['matched_free_time_coefficients']!=2
            or result['matched_free_M1_coefficients']!=4):raise ValueError('Support or observer freedom changed')
    time_proof=check_calibration(train,rows,k,fold,read(folder/'time_histogram.json'))
    m0,bad0=verify_model(bind(folder/'M0.json'),train,rows)
    m1,bad1=verify_model(bind(folder/'M1.json'),train,rows,m0)
    if m1['status']!='converged':raise ValueError('Invalid primary calibration has no valid score')
    verified={}
    for family,model in (('M0',m0),('M1',m1)):
        if model['status']!='converged':continue
        confidence=recount(train,rows,model)
        if confidence['missing_groups'] or len(confidence['curves'])!=5*k:raise ValueError('Every class/noise mean must be represented')
        raw=dict(time_proof['replay']['raw'],C_mean_mae=confidence['mean_absolute_error_points'])
        margins=fold['human_human_margins']
        components=dict(choice_component=.5*(raw['choice_jsd']/margins['choice_jsd']+raw['accuracy_mae']/margins['accuracy']),
            time_component=.5*(raw['DT_mean_mae_s']/margins['DT']+raw['RT_mean_mae_s']/margins['RT']),confidence_component=raw['C_mean_mae']/margins['C'])
        components['total']=sum(components.values())/3.
        saved=result['calibrations'][family]['v29_objective']
        for n,v in raw.items():np.testing.assert_allclose(saved['raw'][n],v,rtol=0,atol=1e-9)
        for n,v in components.items():np.testing.assert_allclose(saved[n],v,rtol=0,atol=1e-9)
        curves=result['calibrations'][family]['training']['curves']
        if len(curves)!=5*k:raise ValueError('Every saved class/noise curve is required')
        for a,b in zip(curves,confidence['curves']):
            if a['noise_level']!=b['noise_level'] or a['label']!=b['label']:raise ValueError('Confidence curve condition alignment changed')
            np.testing.assert_allclose([a['human']['C'],a['model']['C']],[b['human_C'],b['model_C']],rtol=0,atol=1e-9)
        verified[family]=dict(raw=raw,components=components,confidence_curves=confidence['curves'])
    if result['v29_objective']!=result['calibrations']['M1']['v29_objective']:raise ValueError('A secondary family replaced primary')
    return dict(status='verified',result=spec,time_proof=time_proof,families=verified,M0_invalid_starts_preserved=bad0,M1_invalid_starts_preserved=bad1)


def review(fits,output):
    fits,output=Path(fits).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve independent TRAIN report review')
    cpu,tick=time.process_time(),time.monotonic();ledger=read(fits/'outer_ledger.json');plan=read(ledger['plan']['path'])
    if ledger['status'] not in ('TRAIN_attempts_terminal','TRAIN_no_choice_qualified_candidates') or ledger['unfinished_workers'] or ledger['unscheduled_cells']:raise ValueError('A live/unresolved fitter is not terminal')
    if bind(ledger['plan']['path'])!=ledger['plan']:raise ValueError('Bound attempts plan changed')
    for n,h in plan['source_sha256'].items():
        if sha(ROOT/n)!=h:raise ValueError('Bound fitting/review source changed')
    policy,choices,proof,cells,rows,contexts,eligible,needed=prepared(plan['policy']['path'],plan['choices']['path'],plan['choice_review']['path'])
    if plan['eligible_candidate_cells']!=eligible or plan['needed_cells']!=needed:raise ValueError('Preregistered choice gates changed')
    verified={};attempts={a['cell']:a for a in ledger['attempts']}
    if set(attempts)!=set(plan['fit_cells']):raise ValueError('Every fit or failure must be preserved')
    if 'K3_H100' in needed:
        cached,certificate=verify_cached_positive(policy,rows,contexts)
        if cached!=plan['cached_K3_H100']:raise ValueError('Cached unchanged reference differs')
        verified['K3_H100']=certificate
    for cell,a in attempts.items():
        if a['returncode']!=0 or not a['result'] or a['status']!='TRAIN_calibration_locked':
            verified[cell]=dict(status='invalid_attempt_preserved_no_valid_score',attempt=a);continue
        task=cells[cell]['task'];context=contexts[task]
        verified[cell]=verify_one(fits/cell,a['result'],context['train'],rows[cell],context['fold'],int(task[0]))
    comparisons=[]
    for c in choices['cases']:
        if c['cell'] not in eligible:
            comparisons.append(dict(cell=c['cell'],status='choice_or_control_failure_no_new_observer_fit'));continue
        left,right=verified[c['cell']],verified[c['reference_cell']]
        if left['status']!='verified' or right['status']!='verified':
            comparisons.append(dict(cell=c['cell'],status='invalid_reporter_no_valid_joint_score'));continue
        a,b=left['families']['M1'],right['families']['M1']
        comparisons.append(dict(cell=c['cell'],reference_cell=c['reference_cell'],status='verified',candidate=a,reference=b,
            candidate_minus_reference=dict(raw={n:a['raw'][n]-b['raw'][n] for n in b['raw']},components={n:a['components'][n]-b['components'][n] for n in b['components']})))
    result=dict(schema='independent_native_mix_step_ownTRAIN_reporter_comparison_v29',status='verified',ledger=bind(fits/'outer_ledger.json'),
        plan=ledger['plan'],choice_review=plan['choice_review'],verified_cells=verified,comparisons=comparisons,
        no_held_evaluation=True,no_whole_pipeline_or_final_R10_promotion=True,human_fit_accepted=False,Wang_added_value_established=False,goal_complete=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--fits',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=review(a.fits,a.output);print(__import__('json').dumps(dict(status=r['status'])))
