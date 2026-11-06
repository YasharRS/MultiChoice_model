"""Deliver reviewed TRAIN evidence results without relabelling them Wang fits."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from tools.run_conv3_rff_ablation import read,binding
from tools.kaggle_parallel_vision import write_json


def summarize(run,output,replication=None):
    run,output=Path(run).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve reviewed summaries')
    output.mkdir()
    record=dict(schema='reviewed_conv3_RFF_pilot_summary_v1',tasks={},inputs={},
        interpretation='One original source_0 ownTRAIN context, three inner source folds, fixed regularization/bandwidth and one coupled frequency family. CPU evidence diagnostic only.',
        SNN_retrained=False,Wang_simulated=False,time_confidence_fitted=False,held_outcomes_read=False,
        best_model_replaced=False,human_fit_accepted=False)
    lines=['# Conv3 RFF ablation — reviewed TRAIN-only pilot','',record['interpretation'],'',
        'K3 retains human fractional-choice CE and its visual prior. K4 retains visual-only training. This does not test whether either scope is globally optimal.',
        'No neural choice, DT, RT or confidence improvement is established by this CPU experiment.','',
        '| Task | Representation | CPU status | Choice JSD | Accuracy mismatch (pp) | Maximum response bias (pp) | Further-validation gate |',
        '|---|---|---|---:|---:|---:|---|']
    for task in ('3class','4class'):
        proof=run/('review_K3_01' if task=='3class' else 'review_K4_01')/'review.json'
        review=read(proof)
        if review['status']!='verified_CPU_diagnostic_only':raise ValueError('Independent review required')
        report=read(run/task/'result.json')
        record['inputs'][task]=dict(producer=binding(run/task/'result.json'),review=binding(proof))
        record['tasks'][task]=review['tasks'][task]
        for c in review['tasks'][task]['candidates']:
            m=c['mean_inner'] if c['status']=='valid_CPU_diagnostic' else None
            values=[f"{m['choice_jsd']:.6f}",f"{100*m['accuracy_mae']:.3f}",f"{100*m['max_response_bias']:.3f}"] if m else ['invalid / not scored']*3
            lines.append('| '+' | '.join([task,c['name'],c['status'],*values,str(c['eligible_for_further_validation'])])+' |')
        record['tasks'][task]['measured_process_seconds']=report['process_seconds']
    failed=read(run.parent/'conv3_rff_ablation_20261106_01/failure_review.json')
    record['prior_technical_attempt']=dict(receipt=binding(run.parent/'conv3_rff_ablation_20261106_01/failure_review.json'),
        K3_measured_process_seconds=failed['K3_measured_process_CPU_seconds_at_stop'],
        K4_measured_process_seconds=failed['K4_measured_process_CPU_seconds'])
    record['all_available_attempt_process_seconds']=sum(t['measured_process_seconds'] for t in record['tasks'].values())+failed['K3_measured_process_CPU_seconds_at_stop']+failed['K4_measured_process_CPU_seconds']
    lines+=['','Failed/interrupted attempts remain preserved and charged. There is no replacement of a protected model, outer-held evaluation or remote submission.',
        'A negative fixed-hyperparameter result is not proof that all settings of that representation fail. A positive result still needs multi-context and full native-Wang confirmation.']
    if replication:
        replication=Path(replication).resolve()
        extra=read(replication/'review_01/review.json')
        if extra['status']!='verified_CPU_replication_only':raise ValueError('Replication must be independently verified')
        record['K3_replication']=extra
        record['inputs']['K3_replication']=binding(replication/'review_01/review.json')
        charge=read(replication/'result.json')['process_seconds']
        record['all_available_attempt_process_seconds']+=charge+extra['process_seconds']
        lines+=['','## Subsequent K3 replication','',
            f"RFF512 passed all original CPU improvement guards in {extra['qualified_source_contexts']}/5 source contexts (source_0 reused from the reviewed pilot). Required: 3/5. No native promotion.",'',
            '| Source context | Qualified | JSD: RFF512 | JSD: matched CE256 | Accuracy mismatch:512 (pp) | Accuracy mismatch:256 (pp) |',
            '|---|---|---:|---:|---:|---:|']
        for c in extra['contexts']:
            a,b=c['mean_inner'],c['matched_CE256']
            lines.append(f"| {c['name']} | {c['qualified']} | {a['choice_jsd']:.6f} | {b['choice_jsd']:.6f} | {100*a['accuracy_mae']:.3f} | {100*b['accuracy_mae']:.3f} |")
        record['native_promotion']=False
    (output/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    order=['rff_256','rff_128','rff_512','linear_3600']
    metrics=[('choice_jsd',1,'Choice-distribution mismatch (JSD)'),
             ('accuracy_mae',100,'Accuracy mismatch (percentage points)'),
             ('max_response_bias',100,'Maximum response bias (percentage points)')]
    fig,axes=plt.subplots(2,3,figsize=(13.5,7.8))
    fig.subplots_adjust(left=.07,right=.985,top=.84,bottom=.19,hspace=.5,wspace=.32)
    for row,task in enumerate(('3class','4class')):
        rows={r['name']:r for r in record['tasks'][task]['candidates']}
        for col,(key,scale,label) in enumerate(metrics):
            ax=axes[row,col];values=[];colors=[]
            for name in order:
                r=rows[name]
                values.append(r['mean_inner'][key]*scale if r['status']=='valid_CPU_diagnostic' else np.nan)
                colors.append('#007f8b' if name=='rff_256' else '#39945c' if r['eligible_for_further_validation'] else '#929daa')
            ax.bar(range(4),np.nan_to_num(values),color=colors,width=.65)
            maximum=max([v for v in values if np.isfinite(v)],default=1)
            ax.set(ylim=(0,maximum*1.22),xticks=range(4),xticklabels=['RFF 256\nreference','RFF 128','RFF 512','No RFF\n3,600 features'],
                   ylabel=label,title=f'{task[0]} choices · lower is better')
            for i,v in enumerate(values):
                if np.isfinite(v):ax.text(i,v+maximum*.025,f'{v:.4f}' if col==0 else f'{v:.2f}',ha='center',fontsize=9)
                else:ax.text(i,maximum*.10,'No valid\ncomplete fit',ha='center',fontsize=9,color='#9e3428')
            ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    fig.suptitle('Conv3 representation ablation | TRAIN-only evidence diagnostic',fontsize=16,y=.965)
    fig.text(.5,.91,'Same frozen SNN, regional counts, 30 causal bins and TRAIN RMS · three inner source folds within source_0',ha='center',fontsize=10)
    notes=['Normalized evidence is scored here; these are not measured Wang choice probabilities.',
           'No new native simulation or human DT / RT / confidence fit. Invalid/nonconverged attempts receive no valid score.',
           'Fixed-hyperparameter pilot; no outer held responses. Teal: reference. Green: passed source_0 pilot. Gray: did not.']
    if replication:notes.append(f"Subsequent K3 replication: RFF512 passed {extra['qualified_source_contexts']}/5 source contexts; 3/5 required. No native promotion.")
    for i,line in enumerate(notes):fig.text(.07,.11-i*.025,line,fontsize=9,color='#485563')
    for ext in ('png','svg'):fig.savefig(output/('RFF_ablation_TRAIN_only.'+ext),dpi=180,facecolor='white')
    plt.close(fig)
    record['outputs']={p.name:binding(p) for p in output.iterdir() if p.is_file()}
    write_json(output/'summary.json',record)
    return record


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--output',required=True);p.add_argument('--replication')
    args=p.parse_args();summarize(args.run,args.output,args.replication)
