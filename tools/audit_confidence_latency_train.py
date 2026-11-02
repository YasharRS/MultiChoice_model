"""OwnTRAIN-only support for one gap-plus-neural-latency confidence control.

No calibration, native simulation, held scoring or parameter selection. Existing
neural paths and reviewed observer fits are immutable; output is aggregate only.
"""
from __future__ import annotations
import os
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_name]='1'
import argparse,datetime,json,sys,time
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,sha
from behavioral.pilot.observation import make_native
from behavioral.research.human_native_comparison import training_rows,native_rows
from behavioral.research.pooled_protocol import read_rows
from behavioral.research.pooled_observation import make_target,score,_native_group,_pool
from tools.fit_human_bridge_native import check_native as check3,binding
from tools.fit_native_link_observers import check_native as check4
from tools.fit_pooled_observation import checked_protocol
from tools.kaggle_parallel_vision import write_json


def correlation(a,b):
    a,b=np.asarray(a,float),np.asarray(b,float)
    keep=np.isfinite(a)&np.isfinite(b);a,b=a[keep],b[keep]
    if len(a)<3 or np.ptp(a)==0 or np.ptp(b)==0:return None
    return float(spearmanr(a,b).statistic)


def audit(registration,output):
    started=time.monotonic();cpu=time.process_time();reg=read(registration)
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve prior diagnostic attempts')
    if reg['source_sha256']!=sha(__file__):raise ValueError('Registered audit source changed')
    for key in ('protocol','prior_ledger'):
        if binding(reg[key]['path'])!=reg[key]:raise ValueError('Bound '+key+' changed')
    protocol=checked_protocol(reg['protocol']['path']);all_rows=read_rows(protocol['dataset']['trials_path'])
    records=[]
    for task,spec in reg['tasks'].items():
        for key in ('plan','observer_ledger','TRAIN_review'):
            if binding(spec[key]['path'])!=spec[key]:raise ValueError('Verified observer binding changed')
        plan=read(spec['plan']['path']);review=read(spec['TRAIN_review']['path'])
        if review['status']!='verified' or review['held_evaluation_performed']:
            raise ValueError('An independently sealed TRAIN observer bank is required')
        if review['observer_ledger']!=spec['observer_ledger'] or review['plan']!=spec['plan']:
            raise ValueError('TRAIN verification belongs to another bank')
        base_reg=read(plan['registration']['path'])
        if binding(plan['registration']['path'])!=plan['registration'] or binding(plan['native_bank']['path'])!=plan['native_bank']:
            raise ValueError('Native/registration provenance changed')
        reference,heads=(check3 if task=='3class' else check4)(plan['native_bank']['path'],base_reg)
        rows=[r for r in all_rows if r['task']==task];k=int(task[0])
        if len(rows)!=spec['human_rows'] or len({r['subject_id'] for r in rows})!=20:
            raise ValueError('Original human coverage changed')
        for grouping in ('source','subject'):
            cases=read(Path(spec['plan']['path']).parent/grouping/'TRAIN_task.json')['contexts']
            for fold in protocol['tasks'][task]['folds'][grouping]:
                name=grouping+'_'+str(fold['fold']);train=training_rows(rows,fold,grouping)
                target=make_target(train,k,norms=fold['norms']);entry=next(c for c in cases if c['name']==name)
                for arm in ('reference','pipeline'):
                    native=reference if arm=='reference' else heads.get(name,reference)
                    nf=native_rows(native,fold,grouping);neural=make_native(nf,k)
                    observer=entry['models'][arm]['TRAIN_result']
                    if binding(observer['path'])!=observer:raise ValueError('Locked observer changed')
                    fitted=read(observer['path'])
                    case=next(c for c in fitted['calibrations'] if c['kind']=='parametric')
                    if case['status']!='converged':raise ValueError('No valid old calibration')
                    actual=score(target,neural,case['calibration'])
                    if actual!=case['calibration']['training']:raise ValueError('Old TRAIN mean replay differs')
                    group,w,total=_native_group(neural)
                    g=_pool(neural.log_gap,group,w,total);l=_pool(neural.log_latency,group,w,total)
                    p=np.array([c['model']['C'] if c['model']['C'] is not None else np.nan for c in actual['curves']])
                    human=target.means['C'];noises=sorted({float(c[0]) for c in target.groups})
                    endpoints=[]
                    for noise in (noises[0],noises[-1]):
                        ids=[i for i,v in enumerate(target.groups) if float(v[0])==noise]
                        endpoints.append(dict(noise=noise,human_C=float(np.nanmean(human[ids])),
                            old_predicted_C=float(np.nanmean(p[ids])),mean_log_gap=float(np.nanmean(g[ids])),
                            mean_log_neural_latency=float(np.nanmean(l[ids]))))
                    records.append(dict(task=task,context=name,arm=arm,training_signature=fold['train_signature'],
                        training_rows=len(train),native_paths=len(nf),valid_native_paths=len(neural.valid_indices),
                        condition_count=len(target.groups),old_C_mean_mae=float(actual['C_mean_mae']),
                        spearman_C_log_gap=correlation(human,g),spearman_C_log_neural_latency=correlation(human,l),
                        spearman_C_old_prediction=correlation(human,p),
                        human_low_to_high_noise_C_change=endpoints[1]['human_C']-endpoints[0]['human_C'],
                        old_predicted_low_to_high_noise_C_change=endpoints[1]['old_predicted_C']-endpoints[0]['old_predicted_C'],
                        low_high_noise=endpoints,observer_result=observer))
    summary={}
    for task in reg['tasks']:
        own=[r for r in records if r['task']==task and r['context'].startswith('source_') and r['arm']=='pipeline']
        support=[r for r in own if r['spearman_C_log_neural_latency'] is not None and r['spearman_C_log_neural_latency']<-.2]
        summary[task]=dict(source_contexts=len(own),negative_neural_latency_association_contexts=len(support),
            median_C_log_gap_spearman=float(np.median([r['spearman_C_log_gap'] for r in own])),
            median_C_log_neural_latency_spearman=float(np.median([r['spearman_C_log_neural_latency'] for r in own])),
            median_human_noise_C_change=float(np.median([r['human_low_to_high_noise_C_change'] for r in own])),
            median_model_noise_C_change=float(np.median([r['old_predicted_low_to_high_noise_C_change'] for r in own])),
            TRAIN_support_for_registered_latency_control=len(support)>=3)
    result=dict(schema='ownTRAIN_confidence_gap_latency_support_v1',status='diagnostic_complete_not_new_fit',
        recorded_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),registration=binding(registration),
        summary=summary,records=records,new_fits=0,new_native_paths=0,new_bootstraps=0,
        held_outcomes_used=False,raw_human_rows_exported=False,acceptance_changed=False,
        prior_ledger=reg['prior_ledger'],all_prior_costs_retained=True,
        new_actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-started,
        interpretation='Finite-sample class-by-noise TRAIN association, not a fitted confidence improvement or an independent mechanism test.',
        human_fit_accepted=False,goal_complete=False)
    output.mkdir(parents=True);write_json(output/'report.json',result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--registration',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    a=p.parse_args();r=audit(a.registration,a.output)
    print(json.dumps(dict(status=r['status'],summary=r['summary']),ensure_ascii=False))
