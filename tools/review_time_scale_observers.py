"""Independently replay cached reference and new ownTRAIN mean reporters.

Time LP vertex checks and confidence start/objective checks are retained from
the qualified reviewers; no observer is refitted and no held outcome is read.
"""
import os
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[_name]='1'
import argparse
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,sha
from tools.screen_time_scale_choices import bind,bound
from tools.fit_time_scale_observers import prepared_inputs
from tools.review_wang_bo_observers import check_calibration
from tools.review_mean_confidence_transfer import verify_model,recount
from tools.kaggle_parallel_vision import write_json


def verify_one(folder,spec,train,rows,fold):
    folder=Path(folder);result=bound(spec)
    if (result['status']!='TRAIN_calibration_locked' or result['native_paths']!=405
            or result['human_TRAIN_rows']!=2700 or result['primary_confidence']!='M1'
            or result['confidence_fit_scale']!=100.
            or result['matched_free_time_coefficients']!=2 or result['matched_free_M1_coefficients']!=4):
        raise ValueError('Matched support, fixed family or equal reporting freedom changed')
    time_proof=check_calibration(train,rows,3,fold,read(folder/'time_histogram.json'))
    m0,failed0=verify_model(bind(folder/'M0.json'),train,rows)
    m1,failed1=verify_model(bind(folder/'M1.json'),train,rows,m0)
    if m1['status']!='converged':raise ValueError('Nonconverged primary observer has no valid score')
    families={}
    for name,model in (('M0',m0),('M1',m1)):
        if model['status']!='converged':continue
        confidence=recount(train,rows,model)
        if confidence['missing_groups'] or confidence['mean_absolute_error_points'] is None:
            raise ValueError('Missing confidence groups cannot receive a valid score')
        raw=dict(time_proof['replay']['raw'],C_mean_mae=confidence['mean_absolute_error_points'])
        margins=fold['human_human_margins']
        components=dict(choice_component=.5*(raw['choice_jsd']/margins['choice_jsd']+raw['accuracy_mae']/margins['accuracy']),
            time_component=.5*(raw['DT_mean_mae_s']/margins['DT']+raw['RT_mean_mae_s']/margins['RT']),
            confidence_component=raw['C_mean_mae']/margins['C'])
        components['total']=sum(components.values())/3.
        saved=result['calibrations'][name]
        for key,value in raw.items():np.testing.assert_allclose(saved['v29_objective']['raw'][key],value,rtol=0,atol=1e-9)
        for key,value in components.items():np.testing.assert_allclose(saved['v29_objective'][key],value,rtol=0,atol=1e-9)
        curves=saved['training']['curves']
        if len(curves)!=len(confidence['curves']) or len(curves)!=15:raise ValueError('All class/noise mean groups required')
        for left,right in zip(curves,confidence['curves']):
            if left['noise_level']!=right['noise_level'] or left['label']!=right['label']:
                raise ValueError('Confidence condition alignment changed')
            np.testing.assert_allclose([left['human']['C'],left['model']['C']],
                [right['human_C'],right['model_C']],rtol=0,atol=1e-9)
        families[name]=dict(raw=raw,components=components,confidence_curves=confidence['curves'])
    if result['v29_objective']!=result['calibrations']['M1']['v29_objective']:
        raise ValueError('Secondary confidence map replaced the primary')
    return dict(status='verified',result=spec,time_proof=time_proof,
        M0_invalid_starts_preserved=failed0,M1_invalid_starts_preserved=failed1,families=families)


def review(fits,output):
    fits,output=map(lambda p:Path(p).resolve(),(fits,output))
    if output.exists():raise FileExistsError('Preserve every independent observer review')
    start,cpu=time.monotonic(),time.process_time()
    ledger=read(fits/'outer_ledger.json');plan=bound(ledger['plan'])
    if (ledger['status'] not in ('TRAIN_attempts_terminal','TRAIN_no_choice_qualified_points')
            or ledger['unfinished_workers'] or ledger['unscheduled_ids']):
        raise ValueError('Unresolved/live fitter cannot be treated as terminal')
    for name,digest in plan['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Bound observer/reviewer source changed')
    policy,choices,proof,fold,train,reference,ref,eligible,native=prepared_inputs(
        plan['policy']['path'],plan['choices']['path'],plan['choice_TRAIN_review']['path'])
    if plan['eligible_ids']!=eligible or ledger['eligible_ids']!=eligible:
        raise ValueError('An independently qualified point was added or omitted')
    if (len(ledger['attempts'])!=len(eligible)
            or {a['candidate'] for a in ledger['attempts']}!=set(eligible)):
        raise ValueError('Each eligible point needs exactly one preserved attempt')
    cached=policy['reference_positive_reporter']
    baseline=verify_one(cached['folder'],cached['result'],train,ref,fold)
    old_review=bound(cached['independent_TRAIN_review'])
    old=next(v for v in old_review['checked'] if v['arm']=='candidate')['families']['M1']
    for name,value in baseline['families']['M1']['components'].items():
        np.testing.assert_allclose(old['components'][name],value,rtol=0,atol=1e-9)
    cases=[]
    for attempt in ledger['attempts']:
        name=attempt['candidate'];spec=attempt['result']
        result=bound(spec) if spec else None
        if attempt['returncode']!=0 or not result or result['status']!='TRAIN_calibration_locked':
            cases.append(dict(candidate_id=name,status='invalid_attempt_preserved_no_valid_score',attempt=attempt));continue
        verified=verify_one(fits/name,spec,train,native[name],fold)
        base=baseline['families']['M1'];candidate=verified['families']['M1']
        difference=dict(raw={key:candidate['raw'][key]-base['raw'][key] for key in base['raw']},
            components={key:candidate['components'][key]-base['components'][key] for key in base['components']})
        cases.append(dict(candidate_id=name,status='verified',proof=verified,candidate_minus_reference=difference))
    result=dict(schema='independent_time_scale_M1_TRAIN_mean_comparison_v29',status='verified',
        ledger=bind(fits/'outer_ledger.json'),plan=ledger['plan'],policy=ledger['policy'],reference=baseline,
        reference_calibration_reused_without_refitting=True,cases=cases,
        valid_candidate_scores=sum(c['status']=='verified' for c in cases),
        all_scientific_choice_failures_retained=len(choices['cases'])-len(eligible),
        choice_TRAIN_review=plan['choice_TRAIN_review'],matched_primary_family='M1',
        independent_review_is_not_global_optimizer_proof=True,
        held_outcomes_used=False,whole_pipeline_or_final_R10_promotion=False,
        human_fit_accepted=False,goal_complete=False,actual_process_seconds=time.process_time()-cpu,
        wall_seconds=time.monotonic()-start)
    write_json(output,result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fits',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=review(a.fits,a.output)
    print(__import__('json').dumps(dict(status=r['status'],valid_candidate_scores=r['valid_candidate_scores'])))
