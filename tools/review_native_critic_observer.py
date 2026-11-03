"""Independent endpoint/LP/start/convergence replay of the actual-Wang fit."""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[_n]='1'
from pathlib import Path
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,sha
from tools.fit_native_critic_observer import inputs,bound,bind
from tools.review_wang_bo_observers import check_calibration
from tools.kaggle_parallel_vision import write_json


def review(fits,output):
    tick,cpu=time.monotonic(),time.process_time();fits,output=Path(fits).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve independent review attempts')
    report=read(fits/'result.json');reg=bound(report['registration']);case,fold,train,native,reference=inputs(reg)
    if report['reference_observer']!=reg['reference_observer'] or report['pilot_TRAIN_signature']!=case['pilot_TRAIN_signature']:raise ValueError('Reference reuse or TRAIN scope differs')
    candidate=bound(report['candidate_observer']);checked=[];valid=candidate['status']=='TRAIN_calibration_locked'
    for arm,model in (('reference',reference),('candidate',candidate)):
        if model['status']!='TRAIN_calibration_locked':continue
        for kind in ('histogram','parametric'):
            calibration=model['calibrations'][kind]
            proof=check_calibration(train,native[arm],4,fold,calibration)
            checked.append(dict(arm=arm,kind=kind,checks=proof))
        actual=next(c['checks']['replay']['components'] for c in checked if c['arm']==arm and c['kind']=='parametric')
        if actual is None:raise ValueError('Incomplete endpoints cannot receive a valid joint score')
        for name,value in actual.items():np.testing.assert_allclose(value,model['v29_objective'][name],atol=1e-9,rtol=0)
    delta=None
    if valid:
        a,b=candidate['v29_objective'],reference['v29_objective']
        delta={n:float(a[n]-b[n]) for n in ('total','choice_component','time_component','confidence_component')}
    result=dict(schema='independent_single_actual_native_Wang_TRAIN_observer_verification_v29',status='verified' if valid else 'verified_invalid_candidate_preserved',
        producer_result=bind(fits/'result.json'),registration=report['registration'],checked=checked,reference_reused_byte_exactly=True,
        raw_reference=reference['v29_objective']['raw'],raw_candidate=candidate.get('v29_objective',{}).get('raw') if valid else None,
        candidate_minus_reference=delta,lower_joint_error=bool(valid and delta['total'] < -1e-12),
        held_outcomes_used=False,whole_pipeline_or_final_R10_promotion=False,human_fit_accepted=False,goal_complete=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--fits',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=review(a.fits,a.output);print(json.dumps(dict(status=r['status'],delta=r['candidate_minus_reference'])))
