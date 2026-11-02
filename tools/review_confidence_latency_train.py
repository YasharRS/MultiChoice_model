"""Independent arithmetic replay of an ownTRAIN confidence timing audit.

Uses the prior review's row-wise weighting/prediction implementation and a
rank-correlation dot product, not the producer's pooled support/Spearman code.
No fitting, held scoring or new model selection.
"""
from pathlib import Path
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[_n]='1'
import argparse,json,sys,time
import numpy as np
from scipy.stats import rankdata
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,sha
from behavioral.research.pooled_protocol import read_rows
from behavioral.research.human_native_comparison import training_rows,native_rows
from behavioral.research.pooled_observation import endpoint_valid
from tools.fit_human_bridge_native import check_native as check3,binding
from tools.fit_native_link_observers import check_native as check4
from tools.fit_pooled_observation import checked_protocol
from tools.review_locked_pooled_means import weights,path_means
from tools.kaggle_parallel_vision import write_json


def rank_correlation(a,b):
    a,b=np.asarray(a,float),np.asarray(b,float);keep=np.isfinite(a)&np.isfinite(b)
    a,b=rankdata(a[keep]),rankdata(b[keep]);a-=a.mean();b-=b.mean()
    denominator=float(np.linalg.norm(a)*np.linalg.norm(b))
    return None if len(a)<3 or not denominator else float(a@b/denominator)


def review(report_path,output):
    tick=time.monotonic();cpu=time.process_time();report=read(report_path);reg=read(report['registration']['path'])
    if binding(report['registration']['path'])!=report['registration']:raise ValueError('Audit registration changed')
    if report['held_outcomes_used'] or report['new_fits'] or report['new_native_paths']:raise ValueError('TRAIN diagnostic scope changed')
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('Keep prior independent reviews')
    protocol=checked_protocol(reg['protocol']['path']);human=read_rows(protocol['dataset']['trials_path']);checks=[]
    for task,spec in reg['tasks'].items():
        plan=read(spec['plan']['path']);oldreg=read(plan['registration']['path'])
        reference,heads=(check3 if task=='3class' else check4)(plan['native_bank']['path'],oldreg)
        for grouping in ('source','subject'):
            for fold in protocol['tasks'][task]['folds'][grouping]:
                context=grouping+'_'+str(fold['fold']);train=training_rows([r for r in human if r['task']==task],fold,grouping)
                hr=[r for r in train if endpoint_valid(r,'C')];hw=weights(hr,True)
                for arm in ('reference','pipeline'):
                    record=next(r for r in report['records'] if (r['task'],r['context'],r['arm'])==(task,context,arm))
                    if record['training_signature']!=fold['train_signature']:raise ValueError('TRAIN context changed')
                    raw=native_rows(reference if arm=='reference' else heads.get(context,reference),fold,grouping)
                    observer=read(record['observer_result']['path']);cal=next(c['calibration'] for c in observer['calibrations'] if c['kind']=='parametric')
                    valid,prediction=path_means(raw,cal);nw=weights(raw,False)
                    groups=sorted({(float(r['noise_level']),int(r['true_label_vision'])) for r in hr});h=[];g=[];l=[];p=[]
                    for noise,label in groups:
                        ids=[i for i,r in enumerate(hr) if float(r['noise_level'])==noise and int(r['true_label_vision'])==label]
                        h.append(float(np.average([hr[i]['confidence_0_100'] for i in ids],weights=hw[ids])))
                        ids=[i for i in valid if raw[i]['noise_level']==noise and raw[i]['label']==label]
                        positions=[j for j,i in enumerate(valid) if i in ids]
                        g.append(float(np.average([np.log1p(raw[i]['gap_hz']) for i in ids],weights=nw[ids])) if ids else np.nan)
                        l.append(float(np.average([np.log(max(raw[i]['L_s'],.0001)) for i in ids],weights=nw[ids])) if ids else np.nan)
                        p.append(float(np.average(prediction['C'][positions],weights=nw[ids])) if ids else np.nan)
                    calculated={'spearman_C_log_gap':rank_correlation(h,g),'spearman_C_log_neural_latency':rank_correlation(h,l),'spearman_C_old_prediction':rank_correlation(h,p)}
                    lo=min(x[0] for x in groups);hi=max(x[0] for x in groups)
                    for key,values in [('human_low_to_high_noise_C_change',h),('old_predicted_low_to_high_noise_C_change',p)]:
                        calculated[key]=float(np.nanmean([v for v,c in zip(values,groups) if c[0]==hi])-np.nanmean([v for v,c in zip(values,groups) if c[0]==lo]))
                    errors=[]
                    for key,value in calculated.items():
                        if value is None:
                            if record[key] is not None:raise ValueError('Undefined association became a score')
                        else:
                            error=abs(value-record[key]);errors.append(error)
                            if error>1e-10:raise ValueError('Independent confidence audit replay differs')
                    checks.append(dict(task=task,context=context,arm=arm,arithmetic_checks=len(calculated),max_error=max(errors or [0.])))
    if len(checks)!=40:raise ValueError('All original40context/arm views required')
    result=dict(schema='independent_TRAIN_confidence_timing_review_v1',status='verified',report=binding(report_path),
        source_sha256=sha(__file__),checked=checks,independent_arithmetic_checks=sum(c['arithmetic_checks'] for c in checks),
        held_outcomes_used=False,new_fits=0,new_native_paths=0,new_bootstraps=0,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,human_fit_accepted=False,goal_complete=False)
    output.mkdir(parents=True);write_json(output/'review.json',result);return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--report',required=True,type=Path);parser.add_argument('--output',required=True,type=Path)
    a=parser.parse_args();r=review(a.report,a.output);print(json.dumps(dict(status=r['status'],checks=r['independent_arithmetic_checks'])))
