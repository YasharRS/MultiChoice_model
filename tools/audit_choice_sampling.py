"""Quantify one-path sampling variability without changing the human-fit bands."""
from __future__ import annotations
import argparse,json,os,sys
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,write,sha
from behavioral.pilot.cohort import load_rows
from behavioral.research.choice_sampling import conditional_choice_reference


def audit(human_root,fit_root,task,benchmark,output):
    human_root,fit_root,benchmark,output=map(Path,(human_root,fit_root,benchmark,output))
    if output.exists():raise FileExistsError('Keep sampling references immutable')
    protocol=read(fit_root/'coarse/cv_protocol.json');binding=protocol['binding']
    if binding['cohort_sha256']!=sha(human_root/'cohort.json') or binding['trials_sha256']!=sha(human_root/'trials.csv'):raise ValueError('Human/protocol source changed')
    rows=load_rows(human_root,task);sources=set(binding['folds']['source']);rows=[r for r in rows if r['source_id'] in sources]
    bound=read(benchmark)['thresholds_95']['choice_jsd'];results=[]
    for grouping,mapping in binding['folds'].items():
        field='source_id' if grouping=='source' else 'subject_id'
        for fold in range(5):
            test=[r for r in rows if mapping[r[field]]==fold]
            for repeats in (1,5,10,20):
                value=conditional_choice_reference(test,int(task[0]),repeats,draws=200,seed=1000*int(task[0])+100*fold+repeats+(0 if grouping=='source' else 50))
                value.update(grouping=grouping,fold=fold,fraction_at_or_below_fixed_choice_bound=float(np.mean(np.array(value['choice_jsd_samples'])<=bound)))
                results.append(value)
    result=dict(schema='human_conditional_choice_sampling_reference_v1',task=task,cohort_sha256=sha(human_root/'cohort.json'),
        trials_sha256=sha(human_root/'trials.csv'),protocol_sha256=sha(fit_root/'coarse/cv_protocol.json'),benchmark_sha256=sha(benchmark),fixed_choice_bound=bound,
        fit_parameters_changed=False,criterion_changed=False,neural_results_included=False,rows=results,summary={})
    for grouping in ('source','subject'):
        result['summary'][grouping]={str(repeats):dict(mean_choice_jsd=float(np.mean([r['choice_jsd_mean'] for r in results if r['grouping']==grouping and r['native_like_draws_per_image']==repeats])),
            mean_fraction_below_fixed_bound=float(np.mean([r['fraction_at_or_below_fixed_choice_bound'] for r in results if r['grouping']==grouping and r['native_like_draws_per_image']==repeats]))) for repeats in (1,5,10,20)}
    result['summary']['pooled_cv']=pooled_summary(results,bound)
    write(output,result);return result


def pooled_summary(results,bound):
    summary={}
    for repeats in (1,5,10,20):
        selected=[r for r in results if r['native_like_draws_per_image']==repeats]
        if {(r['grouping'],r['fold']) for r in selected}!={(g,f) for g in ('source','subject') for f in range(5)} or len(selected)!=10:raise ValueError('All ten CV folds required')
        values=np.mean([r['choice_jsd_samples'] for r in selected],axis=0)
        summary[str(repeats)]=dict(mean_choice_jsd=float(values.mean()),quantiles={str(q):float(np.quantile(values,q)) for q in (.025,.5,.975)},fraction_below_fixed_bound=float(np.mean(values<=bound)))
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('human-root','fit-root','benchmark','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--task',choices=('3class','4class'),required=True);a=p.parse_args();r=audit(a.human_root,a.fit_root,a.task,a.benchmark,a.output)
    print(json.dumps(dict(task=r['task'],fixed_choice_bound=r['fixed_choice_bound'],summary=r['summary'])))
