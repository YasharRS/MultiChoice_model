"""Compare full historicalR10/currentR1/currentR10 on one human protocol.

Reporting only: no fitted coefficients, readout choice or acceptance is changed.
"""
from __future__ import annotations
import os
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[n]='1'
import argparse,csv,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,sha,write
from tools.summarize_pooled_human_fit import METRICS
from tools.summarize_staged_pooled_fit import complete_arm


def arms(report,task,grouping):
    data=report['tasks'][task][grouping]
    return data.get('arms',data)


def protocol_hash(report):
    binding=report['binding']
    if 'protocol_sha256' in binding:return binding['protocol_sha256']
    if sha(binding['plan_path'])!=binding['plan_sha256']:raise ValueError('CurrentR10 fitting plan changed')
    return read(binding['plan_path'])['protocol_sha256']


def plot(task,reports,classes,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    k=len(classes);fig,axes=plt.subplots(4,k,figsize=(4.3*k,11.5),squeeze=False,constrained_layout=True)
    full=reports['currentR10']['tasks'][task]['source'];base=full['noimage']['oof']
    if base is None:plt.close(fig);return None
    styles={'historicalR10':('#999999','--'),'currentR1':('#e09531',':'),'currentR10':('#2678a2','-')}
    for col,c in enumerate(classes):
        human=[r for r in base['curves'] if r['label']==col];x=[r['noise_level'] for r in human]
        for row,(name,label) in enumerate((('accuracy','Correct choice probability'),('DT','Mean decisionTimes (s)'),('RT','Mean reactionTimes (s)'),('C','Mean confidence (0–100)'))):
            ax=axes[row,col]
            def y(records,side):return [r[side+'_accuracy'] if name=='accuracy' else r[side][name] for r in records]
            ax.plot(x,y(human,'human'),'ko-',label='Human20')
            for stage,report in reports.items():
                family=arms(report,task,'source')['parametric']
                if not complete_arm(family):continue
                curves=[r for r in family['oof']['curves'] if r['label']==col];color,style=styles[stage]
                ax.plot(x,y(curves,'model'),style,color=color,label=stage)
            ax.plot(x,y(human,'model'),':',color='#555555',label='No-image TRAIN control')
            if name=='C' and complete_arm(full['histogram']):
                curves=[r for r in full['histogram']['oof']['curves'] if r['label']==col]
                ax.plot(x,y(curves,'model'),'-.',color='#ad5798',label='currentR10 histogram')
            ax.set(xticks=x,xlabel='Noise fraction',ylabel=label);ax.grid(alpha=.2)
            if row==0:ax.set_title(c)
            if name=='accuracy':ax.set_ylim(0,1)
            elif name=='C':ax.set_ylim(0,100)
            else:ax.set_ylim(bottom=0)
            if col==0:ax.legend(fontsize=7)
    # Equal vertical scales across classes, set from all observed/plotted values.
    for row in (1,2):
        top=max([float(v) for ax in axes[row] for line in ax.lines for v in line.get_ydata() if v is not None and np.isfinite(v)]+[.01])
        for ax in axes[row]:ax.set_ylim(0,top*1.12)
    fig.suptitle(task+': full-stimulus pooled source-grouped OOF comparison\nR1 vsR10 changes neural sampling only; historical pipeline differs. Internal adaptive validation, not a fresh final test.',fontsize=11)
    path=output/(task+'_stages_by_class.png');fig.savefig(path,dpi=175);plt.close(fig);return str(path)


def compare(historical,current_r1,current_r10,output):
    paths={n:Path(p).resolve() for n,p in (('historicalR10',historical),('currentR1',current_r1),('currentR10',current_r10))}
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve each stage comparison')
    reports={n:read(p) for n,p in paths.items()}
    if len({protocol_hash(d) for d in reports.values()})!=1:raise ValueError('Same original full human protocol required')
    if reports['currentR10'].get('schema')!='current_reference_R10_human_comparison_v1':raise ValueError('Wrong currentR10 scope')
    review=reports['currentR10']['independent_arithmetic_review']
    if review['status']!='verified' or review['calibrations_replayed']!=40:raise ValueError('All40 currentR10 fits must be independently replayed')
    for n in ('historicalR10','currentR1'):
        if not reports[n].get('all_40_fits_converged'):raise ValueError('Prior40fold calibrations incomplete')
        for fit in reports[n]['binding']['fit_results']:
            if sha(fit['path'])!=fit['sha256']:raise ValueError('Bound prior calibration changed')
    records=[]
    for task in ('3class','4class'):
        if len({tuple(d['tasks'][task]['classes']) for d in reports.values()})!=1:raise ValueError('Class order differs')
        if {d['tasks'][task]['human_rows'] for d in reports.values()}!={10800 if task=='3class' else 14400}:raise ValueError('Human coverage differs')
        for grouping in ('source','subject'):
            baseline=reports['currentR10']['tasks'][task][grouping]['noimage']
            for stage,report in reports.items():
                source=report['tasks'][task][grouping];control=source['noimage']
                for metric in METRICS:
                    np.testing.assert_allclose(control['metrics']['weighted'][metric],baseline['metrics']['weighted'][metric],rtol=0,atol=1e-10)
                for kind in ('parametric','histogram'):
                    arm=arms(report,task,grouping)[kind]
                    if not complete_arm(arm):raise ValueError('Complete paired folds required for comparative scores')
                    for metric in METRICS:
                        value=arm['metrics']['weighted'][metric];base=control['metrics']['weighted'][metric]
                        records.append(dict(task=task,grouping=grouping,stage=stage,confidence=kind,metric=metric,value=value,
                            margin_ratio=arm['ratios_to_train_bootstrap']['weighted'][metric],within_human_margin=arm['separate_acceptance'][metric],
                            noimage_value=base,better_than_noimage=bool(value<base-1e-12)))
    output.mkdir(parents=True)
    with (output/'endpoint_comparison.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    figures={task:plot(task,reports,reports['currentR10']['tasks'][task]['classes'],output) for task in ('3class','4class')}
    result=dict(schema='full_pooled_R10_stage_comparison_v1',status='verified_paired_protocol',
        inputs={n:dict(path=str(p),sha256=sha(p)) for n,p in paths.items()},endpoint_rows=records,figures=figures,
        scope='Descriptive comparison on the same original20subjects/task, all540/720noisy stimuli and same source/subject folds. R1→R10 changes native sampling, not the fixed current model. Historical pipeline differs in multiple components.',
        native_precision_requires_separate_cluster_report=True,model_selection_performed=False,new_fits=0,goal_complete=False,independent_final_test=False,
        code_sha256=sha(__file__))
    write(output/'comparison.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('historical','current-r1','current-r10','output'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();r=compare(a.historical,a.current_r1,a.current_r10,a.output);print(json.dumps(dict(status=r['status'])))
