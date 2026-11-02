"""Synthetic confidence recovery and current-bank TRAIN-only preflight."""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[_n]='1'
from pathlib import Path
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.special import expit
from behavioral.pilot.common import read,sha
from behavioral.pilot.observation import make_native,quadrature
from behavioral.research.pooled_observation import make_target,score
from behavioral.research.human_native_comparison import training_rows,native_rows
from behavioral.research.mean_confidence_transfer import scales,fit,means
from tools.confidence_transfer_common import load_task,inner_partitions,signature,require
from tools.fit_human_bridge_native import binding
from tools.kaggle_parallel_vision import write_json


def synthetic(output):
    tick=time.monotonic();cpu=time.process_time();rng=np.random.default_rng(0);rows=[]
    for j in range(90):
        label=(j//6)%3;noise=(j//18+1)/10
        rows.append(dict(noise_level=noise,label=label,source_id=str(j),choice=label,
            L_s=float(np.exp(-2+noise*2+label*.15+rng.normal(0,.2))),gap_hz=float(np.exp(1+label*.7+noise*2+rng.normal(0,.3))),
            tie=False,timeout=False))
    native=make_native(rows,3);s=scales(native)
    x=(np.column_stack((native.log_gap,native.log_latency))-s['mean'])/s['rms']
    truth=(100*expit(.5+1.0*x[:,0,None]-1.3*x[:,1,None]+.5*quadrature(0)[None,:,2])).mean(1)
    human=[dict(task='3class',subject_id='synthetic',source_id=r['source_id'],noise_level=r['noise_level'],true_label_vision=r['label'],
        choice_vision=r['choice'],decision_time_s=1.,reaction_time_s=1.5,confidence_0_100=float(truth[i]),
        valid_choice=True,valid_DT=True,valid_RT=True,valid_C=True) for i,r in enumerate(rows)]
    target=make_target(human,3,norms=dict(choice_jsd=1.,DT=1.,RT=1.,C=100.))
    m0=fit(target,native,'M0',attempt_seconds=30.,max_nfev=2000)
    m1=fit(target,native,'M1',attempt_seconds=30.,max_nfev=2000,m0=m0)
    error=float(np.max(np.abs(means(native,m1)-target.means['C']))) if m1['status']=='converged' else None
    accepted=error is not None and error<1. and m1['objective']<m0['objective']
    result=dict(schema='synthetic_current_mean_confidence_recovery_v1',status='passed' if accepted else 'failed',
        M0=m0,M1=m1,max_condition_mean_error_points=error,registered_tolerance_points=1.,
        interpretation='Prediction recovery only; mean endpoints do not identify nuisance dispersion or a physiological confidence mechanism.',
        real_human_rows_used=0,actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,source_sha256=sha(__file__))
    write_json(output,result);return result


def preflight(registration,output):
    tick=time.monotonic();cpu=time.process_time();reg=read(registration);records=[]
    for n,h in reg['source_sha256'].items():
        if sha(ROOT/n)!=h:raise ValueError('Registered source changed')
    for task in reg['tasks']:
        protocol,human,views=load_task(reg,task);k=int(task[0])
        for grouping in ('source','subject'):
            for fold in protocol['tasks'][task]['folds'][grouping]:
                name=f"{grouping}_{fold['fold']}";train=training_rows(human,fold,grouping)
                partitions=inner_partitions(train,grouping,k)
                for arm in ('reference','pipeline'):
                    v=views[name,arm];nf=native_rows(v['native'],fold,grouping);n=make_native(nf,k);t=make_target(train,k,norms=fold['norms'])
                    if score(t,n,v['old_calibration'])!=v['old_calibration']['training']:raise ValueError('Old frozen TRAIN calibration replay differs')
                    records.append(dict(task=task,context=name,arm=arm,native_paths=len(nf),unique_decisions=len(n.valid_indices),
                        native_signature=signature(nf),reference_fallback=v['reference_fallback'],inner_folds=len(partitions),TRAIN_signature=fold['train_signature']))
    result=dict(schema='current_mean_confidence_TRANSFER_preflight_v1',status='passed',registration=binding(registration),records=records,
        checked_context_arm_views=len(records),real_confidence_fits=0,held_outcomes_used=False,
        new_native_paths=0,actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,source_sha256=sha(__file__))
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--registration',type=Path);p.add_argument('--synthetic',action='store_true');p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError('Keep preflight/recovery attempts')
    r=synthetic(a.output) if a.synthetic else preflight(a.registration,a.output)
    print(json.dumps(dict(status=r['status'],max_error=r.get('max_condition_mean_error_points'),views=r.get('checked_context_arm_views'))))
    raise SystemExit(0 if r['status']=='passed' else 2)
