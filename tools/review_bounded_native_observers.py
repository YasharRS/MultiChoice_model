"""Independent matched-R3 time optimality, M1 starts and behavioral mean replay."""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_n]='1'
import argparse
from pathlib import Path
import json
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read
from tools.fit_bounded_native_observers import inputs
from tools.screen_native_aware_choices_repair01 import bind,bound
from tools.review_wang_bo_observers import check_calibration
from tools.review_mean_confidence_transfer import verify_model,recount
from tools.kaggle_parallel_vision import write_json


def review(fits,output):
    fits,output=Path(fits).resolve(),Path(output).resolve()
    if output.exists():
        raise FileExistsError('Preserve every independent TRAIN review')
    start,cpu=time.monotonic(),time.process_time()
    ledger=read(fits/'outer_ledger.json');reg=bound(ledger['registration']);case,fold,train,native=inputs(reg)
    if {a['arm'] for a in ledger['attempts']}!={'reference','candidate'}:
        raise ValueError('Both equal-support observers are required')
    checked=[];valid={}
    for arm in ('reference','candidate'):
        attempt=next(a for a in ledger['attempts'] if a['arm']==arm)
        result=bound(attempt['result']) if attempt['result'] else None
        if result is None or result['status']!='TRAIN_calibration_locked':
            checked.append(dict(arm=arm,status='invalid_attempt_preserved_no_valid_score',result=attempt['result']))
            continue
        if (result['native_paths']!=405 or result['human_TRAIN_rows']!=2700
                or result['primary_confidence']!='M1' or result['confidence_fit_scale']!=100.):
            raise ValueError('Support, confidence family or fitting scale changed')
        folder=fits/arm
        time_fit=read(folder/'time_histogram.json')
        time_proof=check_calibration(train,native[arm],3,fold,time_fit)
        m0,failed0=verify_model(bind(folder/'M0.json'),train,native[arm])
        m1,failed1=verify_model(bind(folder/'M1.json'),train,native[arm],m0)
        if m1['status']!='converged':
            raise ValueError('Nonconverged primary model was assigned a valid score')
        families={}
        for family,model in (('M0',m0),('M1',m1)):
            if model['status']!='converged':
                continue
            confidence=recount(train,native[arm],model)
            if confidence['missing_groups'] or confidence['mean_absolute_error_points'] is None:
                raise ValueError('Missing confidence groups cannot receive a valid score')
            raw=dict(time_proof['replay']['raw'],C_mean_mae=confidence['mean_absolute_error_points'])
            margins=fold['human_human_margins']
            components=dict(choice_component=.5*(raw['choice_jsd']/margins['choice_jsd']+raw['accuracy_mae']/margins['accuracy']),
                            time_component=.5*(raw['DT_mean_mae_s']/margins['DT']+raw['RT_mean_mae_s']/margins['RT']),
                            confidence_component=raw['C_mean_mae']/margins['C'])
            components['total']=sum(components.values())/3.
            saved=result['calibrations'][family]
            for name,value in raw.items():
                np.testing.assert_allclose(saved['v29_objective']['raw'][name],value,rtol=0,atol=1e-9)
            for name,value in components.items():
                np.testing.assert_allclose(saved['v29_objective'][name],value,rtol=0,atol=1e-9)
            curves=saved['training']['curves']
            for a,b in zip(curves,confidence['curves']):
                if a['noise_level']!=b['noise_level'] or a['label']!=b['label']:
                    raise ValueError('Confidence means changed condition order')
                np.testing.assert_allclose([a['human']['C'],a['model']['C']],[b['human_C'],b['model_C']],rtol=0,atol=1e-9)
            families[family]=dict(raw=raw,components=components,confidence_curves=confidence['curves'])
        if result['v29_objective']!=result['calibrations']['M1']['v29_objective']:
            raise ValueError('A secondary confidence map replaced the preselected primary')
        checked.append(dict(arm=arm,status='verified',result=attempt['result'],time_proof=time_proof,
                            M0_invalid_starts_preserved=failed0,M1_invalid_starts_preserved=failed1,families=families))
        valid[arm]=families['M1']
    difference=None
    if set(valid)=={'reference','candidate'}:
        difference=dict(raw={n:valid['candidate']['raw'][n]-valid['reference']['raw'][n] for n in valid['reference']['raw']},
                        components={n:valid['candidate']['components'][n]-valid['reference']['components'][n] for n in valid['reference']['components']})
    result=dict(schema='independent_bounded_native_M1_reporter_TRAIN_verification_v29',
                status='verified' if difference is not None else 'verified_invalid_attempts_preserved',
                ledger=bind(fits/'outer_ledger.json'),registration=ledger['registration'],checked=checked,
                candidate_id=case['candidate']['id'],candidate_minus_reference=difference,
                original_choice_guards_remain_required=True,matched_family='M1',
                held_outcomes_used=False,whole_pipeline_or_final_R10_promotion=False,
                human_fit_accepted=False,goal_complete=False,actual_process_seconds=time.process_time()-cpu,
                wall_seconds=time.monotonic()-start)
    write_json(output,result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--fits',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();v=review(a.fits,a.output);print(json.dumps(dict(status=v['status'],difference=v['candidate_minus_reference'])))
