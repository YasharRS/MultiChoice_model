"""Scientific figures from independently verified connected Vision/Wang outputs.

No simulation, fitting or selection occurs here. Primary plots use only the
saved evaluating stage; calibration and repeated-image trials are not pooled
into TEST denominators. A blocked task is drawn as a gate failure, never a score.
"""
from __future__ import annotations

import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import textwrap

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


COLORS=("#2563eb","#f97316","#16a34a","#a855f7")
INK,MUTED,RULE="#172033","#526176","#cbd5e1"
TIE,NONE="#475569","#cbd5e1"
FOOT=("Frozen SNN → full-spiking Wang; no human fit. TEST was inspected in prior Vision work. "
      "Conditions/images reuse random streams; summaries are descriptive. Missing decisions remain in accuracy denominators. "
      "Neural latency is simulated time; rate gaps are uncalibrated.")


def sha256(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):value.update(block)
    return value.hexdigest()


def _style():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titleweight':'semibold',
        'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':INK,'text.color':INK,
        'axes.edgecolor':RULE,'xtick.color':MUTED,'ytick.color':MUTED,'axes.grid':True,
        'grid.color':RULE,'grid.alpha':.26,'axes.axisbelow':True,'legend.frameon':False,
        'figure.facecolor':'white','savefig.facecolor':'white','svg.fonttype':'none'})


def _require(value,message):
    if not value:raise ValueError(message)


def _summaries(job):
    """Reconcile primary saved outcomes with the plotted summary denominators."""
    classes=None;groups=[];k=int(job['n_choices'])
    main=[row for row in job.get('trials',[]) if row['stage']=='evaluating']
    summaries=job.get('evaluation_by_noise',{})
    for noise,summary in sorted(summaries.items(),key=lambda item:float(item[0])):
        level=float(noise)
        rows=[row for row in main if float(row['noise_level'])==level]
        if not rows:
            _require(summary['n']==0,'A plotted noise level has a score without saved TEST trials')
            continue
        if classes is None:classes=list(summary['classes'])
        _require(summary['classes']==classes and len(classes)==k,'Connected class order changed across levels')
        counts=np.zeros((k,k+2),dtype=int)
        for row in rows:
            label,choice=int(row['label']),int(row['choice'])
            _require(0<=label<k and -1<=choice<k,'Saved outcome contains an invalid class index')
            _require(not(row['tie'] and row['timeout']),'Tie and timeout overlap')
            _require((choice>=0)==(not row['tie'] and not row['timeout']),'Outcomes do not partition TEST trials')
            column=choice if choice>=0 else k if row['tie'] else k+1
            counts[label,column]+=1
        _require(summary['n']==len(rows) and np.array_equal(counts,np.asarray(summary['confusion_matrix'])),
                 'TEST confusion or denominator differs from saved evaluating rows')
        _require(np.array_equal(counts.sum(axis=0),summary['response_counts']),'Response frequencies differ from TEST outcomes')
        accuracy=float(np.trace(counts[:,:k])/len(rows))
        _require(np.isclose(accuracy,summary['accuracy'],atol=1e-12,rtol=0),'Accuracy omits outcomes or differs from saved choices')
        means=np.array([row['input_mean_hz'] for row in rows],dtype=float)
        _require(means.shape==(len(rows),k) and np.isfinite(means).all() and np.all(means>=0),'Invalid physical sensory inputs')
        if summary.get('active_window_input_mean_hz_by_pool') is not None:
            _require(np.allclose(means.mean(0),summary['active_window_input_mean_hz_by_pool'],rtol=1e-12,atol=1e-10),
                     'Input-strength summary differs from saved per-trial inputs')
        unique=[row for row in rows if row['choice']>=0]
        for field,key in (('neural_latency_ms','neural_latency_ms_quantiles'),('rate_gap_hz','rate_gap_hz_quantiles')):
            actual=summary.get(key)
            if not unique:_require(actual is None,'Missing decisions have an invented continuous outcome')
            else:
                values=np.asarray([row[field] for row in unique],dtype=float)
                _require(np.isfinite(values).all() and np.all(values>=0),'Invalid recorded neural latency/rate gap')
                _require(np.allclose(np.quantile(values,[.1,.5,.9]),actual,rtol=1e-12,atol=1e-8),
                         'Latency/rate-gap quantiles differ from saved unique decisions')
        groups.append(dict(noise=level,summary=summary,rows=rows,matrix=counts))
    return classes,groups


def _labels(groups,include_n=False):
    return [('Clean' if group['noise']==0 else f"{group['noise']:.2f}")+
             (f"\nn={group['summary']['n']}" if include_n else '') for group in groups]


def _status_note(job):
    return 'COMPLETE verified TEST evaluation' if job['scientific_status']=='complete' else 'PARTIAL verified rows — incomplete TEST coverage'


def _selection_note(job):
    selected=job.get('selected_candidate')
    return (f"TRAIN-selected {selected['method']}, gain ×{selected['gain_multiplier']:g}" if selected else 'Selection unavailable')


def _save(fig,output,name,title,task,comparison_path,**metadata):
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=True)
    paths={fmt:output/(name+'.'+fmt) for fmt in ('png','svg')}
    for fmt,path in paths.items():fig.savefig(path,dpi=220,bbox_inches='tight',format=fmt)
    plt.close(fig)
    return dict(name=name,title=title,task=task,png=str(paths['png']),svg=str(paths['svg']),
        sha256={fmt:sha256(path) for fmt,path in paths.items()},comparison_sha256=sha256(comparison_path),
        plotting_source_sha256=sha256(__file__),**metadata)


def _footer(fig,text,*,y=.014,width=180,size=8.5):
    fig.text(.5,y,textwrap.fill(text,width),ha='center',va='bottom',fontsize=size,color=MUTED)


def _quantiles(ax,groups,key,title,ylabel):
    q=np.asarray([group['summary'].get(key) if group['summary'].get(key) is not None else [np.nan]*3 for group in groups],float)
    valid=np.isfinite(q).all(axis=1);x=np.arange(len(groups))
    if valid.any():
        # NaNs break lines at missing response groups; never interpolate across
        # corruption levels where no neural latency/confidence was observed.
        ax.plot(x,q[:,1],'o-',color=INK,linewidth=1.6,markersize=5)
        ax.errorbar(x[valid],q[valid,1],yerr=np.array([q[valid,1]-q[valid,0],q[valid,2]-q[valid,1]]),
                    fmt='none',color=INK,capsize=4,linewidth=1.4)
        for index in x[~valid]:ax.text(index,.04,'No unique\ndecisions',ha='center',va='bottom',fontsize=8,
                                      transform=ax.get_xaxis_transform(),color=MUTED)
    else:
        ax.set_axis_off();ax.set_title(title,loc='left',fontsize=12)
        ax.text(.5,.5,'No unique decisions; no continuous outcome is observed',transform=ax.transAxes,ha='center',color=MUTED)
        return
    labels=[label+f"\n{sum(row['choice']>=0 for row in group['rows'])}/{len(group['rows'])}"
            for label,group in zip(_labels(groups),groups)]
    ax.set_title(title,loc='left',fontsize=12)
    ax.set(xlabel='Gray-pixel fraction · unique responses / all trials',ylabel=ylabel,xticks=x,xticklabels=labels)
    ax.tick_params(axis='x',labelsize=8)
    ax.set_ylim(bottom=0)


def _performance(job,groups,classes,output,comparison_path):
    x=np.arange(len(groups));fig,axes=plt.subplots(2,2,figsize=(13.6,9.2))
    ax=axes[0,0]
    ax.plot(x,[g['summary']['accuracy'] for g in groups],color=INK,marker='o',linewidth=2.4,label='Overall accuracy')
    for pool,name in enumerate(classes):
        recall=[g['summary']['recall'][pool] if g['summary']['recall'][pool] is not None else np.nan for g in groups]
        ax.plot(x,recall,color=COLORS[pool],marker='.',linewidth=1.1,alpha=.8,label=name+' recall')
    ax.axhline(1/len(classes),color=MUTED,linestyle=':',linewidth=1,label='Uniform-choice reference')
    ax.set(title='A · Image-level decision performance',ylabel='Fraction of all trials',xlabel='Gray-pixel replacement fraction',
           xticks=x,xticklabels=_labels(groups,True),ylim=(0,1.03))
    ax.legend(fontsize=8,ncol=2,loc='best')
    ax=axes[0,1];bottom=np.zeros(len(groups))
    outcomes=classes+['tie','no decision'];colors=list(COLORS[:len(classes)])+[TIE,NONE]
    for i,(name,color) in enumerate(zip(outcomes,colors)):
        values=np.array([g['summary']['response_counts'][i]/g['summary']['n'] for g in groups])
        ax.bar(x,values,bottom=bottom,color=color,width=.7,label=name,edgecolor='white',linewidth=.5)
        bottom+=values
    ax.set(title='B · Every response outcome is retained',ylabel='Response fraction of all trials',xlabel='Gray-pixel replacement fraction',
           xticks=x,xticklabels=_labels(groups),ylim=(0,1))
    ax.legend(fontsize=8,loc='center left',bbox_to_anchor=(1.01,.5))
    _quantiles(axes[1,0],groups,'neural_latency_ms_quantiles','C · Median neural latency, 10–90% range','Simulation latency (ms)\nunique decisions only')
    _quantiles(axes[1,1],groups,'rate_gap_hz_quantiles','D · Median winner–runner-up gap, 10–90% range','Rate gap at decision (Hz)\nuncalibrated confidence proxy')
    noisy=[row for group in groups if group['noise']>0 for row in group['rows']]
    responded=sum(row['choice']>=0 for row in noisy)
    if noisy:
        for ax in axes[1,:]:
            ax.text(.98,.94,f"Only {responded}/{len(noisy)} noisy trials\nproduced a unique response",
                    ha='right',va='top',transform=ax.transAxes,fontsize=9,
                    color='#b91c1c' if responded<len(noisy)/2 else MUTED,
                    bbox=dict(facecolor='white',edgecolor='none',alpha=.85,pad=3))
    fig.suptitle('Three-class frozen Vision → Wang · connected baseline',fontsize=17,y=.99)
    fig.text(.5,.947,_status_note(job)+' · '+str(sum(len(g['rows']) for g in groups))+' TEST outcomes · '+_selection_note(job),ha='center',color=MUTED,fontsize=10)
    _footer(fig,FOOT)
    fig.tight_layout(rect=(0,.045,1,.925),h_pad=2,w_pad=2)
    return _save(fig,output,'connected_3class_performance','Connected decision accuracy, responses, latency and gap','3class',comparison_path,
                 scientific_status=job['scientific_status'],primary_stage='evaluating',neuronal_readout='first strict >25 Hz; 50 ms causal rate window')


def _inputs(job,groups,classes,output,comparison_path):
    fig,axes=plt.subplots(1,3,figsize=(16,5.5));x=np.arange(len(groups))
    for pool,name in enumerate(classes):
        means=[];qs=[]
        for group in groups:
            data=np.asarray([row['input_mean_hz'] for row in group['rows']],float)[:,pool]
            means.append(data.mean());qs.append(np.quantile(data,[.1,.9]))
        qs=np.asarray(qs)
        axes[0].plot(x,means,color=COLORS[pool],marker='o',linewidth=1.8,label=name)
        axes[0].fill_between(x,qs[:,0],qs[:,1],color=COLORS[pool],alpha=.13,linewidth=0)
    axes[0].set(title='A · Physical sensory strength',ylabel='Mean input rate per selective neuron (Hz)\nmean line; 10–90% trial range',
                xlabel='Gray-pixel replacement fraction',xticks=x,xticklabels=_labels(groups))
    axes[0].set_ylim(bottom=0);axes[0].legend(fontsize=9)
    zeros=[np.all(np.asarray([r['input_mean_hz'] for r in g['rows']])==0,axis=1).mean() for g in groups]
    missing=[g['summary']['no_decisions']/g['summary']['n'] for g in groups]
    axes[1].plot(x,zeros,color='#7c3aed',marker='s',label='All sensory pools zero')
    axes[1].plot(x,missing,color=INK,marker='o',label='No neural decision')
    axes[1].set(title='B · Input silence and missing decisions',ylabel='Fraction of all group trials',
                xlabel='Gray-pixel replacement fraction',xticks=x,xticklabels=_labels(groups),ylim=(-.02,1.03))
    axes[1].legend(fontsize=9,loc='best')
    rows=[r for g in groups for r in g['rows'] if r['choice']>=0]
    for pool,name in enumerate(classes):
        subset=[r for r in rows if r['label']==pool]
        axes[2].scatter([sum(r['input_mean_hz']) for r in subset],[r['neural_latency_ms'] for r in subset],
                        s=13,alpha=.45,linewidths=0,color=COLORS[pool],label='True '+name)
    if not rows:axes[2].text(.5,.5,'No unique decisions',transform=axes[2].transAxes,ha='center',color=MUTED)
    axes[2].set(title='C · Strength versus neural latency',xlabel='Sum of per-pool mean sensory rates (Hz)',
                ylabel='Simulation latency (ms)\nunique decisions only')
    axes[2].set_ylim(bottom=0);axes[2].legend(fontsize=8)
    if not rows:axes[2].set_axis_off()
    fig.suptitle('Three-class bridge · what actually reached the decision circuit',fontsize=17,y=1.015)
    fig.text(.5,.94,'Model input: 30 SNN bins → 50–550 ms, not the experiment’s image duration. Added rates exclude ongoing background drive.',
             ha='center',fontsize=10,color=MUTED)
    _footer(fig,'The sum of per-pool mean rates is a descriptive strength index, not total network spike rate. '+FOOT,y=.012,width=210,size=8.4)
    fig.tight_layout(rect=(0,.06,1,.9),w_pad=2)
    return _save(fig,output,'connected_3class_input_strength','Saved physical sensory input strength and silence','3class',comparison_path,
                 scientific_status=job['scientific_status'],input_window_ms=[50,550],primary_stage='evaluating')


def _confusions(job,groups,classes,output,comparison_path):
    columns=3;rows=int(np.ceil(len(groups)/columns));fig,axes=plt.subplots(rows,columns,figsize=(14,4.2*rows),squeeze=False)
    image=None
    for index,group in enumerate(groups):
        ax=axes.flat[index];counts=group['matrix'];totals=counts.sum(1)
        values=np.divide(counts,totals[:,None],out=np.zeros(counts.shape,float),where=totals[:,None]>0)
        image=ax.imshow(values,cmap='Blues',vmin=0,vmax=1,aspect='auto')
        for y in range(len(classes)):
            for x in range(len(classes)+2):
                label='—' if not totals[y] else f"{counts[y,x]}\n{values[y,x]:.0%}"
                ax.text(x,y,label,ha='center',va='center',fontsize=8.5,color='white' if values[y,x]>.55 else INK)
        ax.set_title(('Clean' if group['noise']==0 else f"Gray replacement {group['noise']:.2f}")+f" · n={group['summary']['n']}",fontsize=11,pad=10)
        ax.set(xticks=np.arange(len(classes)+2),xticklabels=classes+['tie','none'],yticks=np.arange(len(classes)),
               yticklabels=[name+f" (n={n})" for name,n in zip(classes,totals)],xlabel='Recorded neural response',ylabel='True image class')
        ax.grid(False);ax.tick_params(axis='x',labelrotation=22)
    for index in range(len(groups),rows*columns):axes.flat[index].set_axis_off()
    fig.subplots_adjust(left=.08,right=.91,bottom=.17,top=.86,hspace=.65,wspace=.45)
    cax=fig.add_axes([.935,.19,.012,.58]);fig.colorbar(image,cax=cax,label='Fraction of each true class (all outcomes)')
    fig.suptitle('Three-class bridge · confusion and missing responses by corruption',fontsize=16,y=.98)
    fig.text(.5,.925,_status_note(job)+' · Counts and row percentages; empty true-class groups remain unscored.',ha='center',color=MUTED,fontsize=10)
    _footer(fig,FOOT,y=.012,size=8.3)
    return _save(fig,output,'connected_3class_confusions','Class/noise confusion including ties and missing decisions','3class',comparison_path,
                 scientific_status=job['scientific_status'],primary_stage='evaluating')


def _blocked(job,output,comparison_path):
    _require(job['scientific_status']=='blocked_empty_population' and job.get('score') is None and not job.get('trials'),
             'A blocked task must not contain an invented neural score or trials')
    classes=job['classes'];cases=job['pooling_audit'];fig,axes=plt.subplots(2,2,figsize=(12.5,8.6))
    for row,(role,role_title) in enumerate((('calibration_fit','Clean TRAIN fit subset'),('all_clean_train','All clean TRAIN'))):
        for column,method in enumerate(('sum','globalmax')):
            record=next(value for value in cases if value['role']==role and value['method']==method)
            counts=record['pool_channel_counts'];ax=axes[row,column];x=np.arange(len(classes))
            _require(len(counts)==len(classes) and any(count==0 for count in counts),'Blocked pooling has no empty population')
            ax.bar(x,counts,color=COLORS[:len(classes)],width=.65,edgecolor='white')
            maximum=max(counts) if max(counts)>0 else 1
            for i,count in enumerate(counts):
                if count==0:ax.axvspan(i-.4,i+.4,color='#ef4444',alpha=.09,zorder=-5)
                ax.text(i,count+maximum*.035,str(count),ha='center',fontweight='bold',color='#b91c1c' if count==0 else INK)
            ax.set(xticks=x,xticklabels=classes,ylabel='Strictly preferred Conv3 channels',ylim=(0,maximum*1.25),
                   title=role_title+' · '+('spatial sum' if method=='sum' else 'spatial global maximum'))
            ax.text(.02,.96,f"Excluded {record['excluded_channels']}/400 channels (zero or tied preference)",
                    transform=ax.transAxes,ha='left',va='top',color=MUTED,fontsize=9)
    fig.suptitle('Four-class bridge · stopped before GPU evaluation',fontsize=18,y=.99,color='#991b1b')
    fig.text(.5,.935,'No cow-preferred channels under either agreed strict pooling rule. No connected four-class accuracy was generated.',
             ha='center',fontsize=10.5,color=INK)
    _footer(fig,'This gate concerns the selected semantic pooling definition; it does not establish that cow is undecodable from all Conv3 features. '
             'No four-choice connected run or human fit is represented here.',y=.012,width=165,size=9)
    fig.tight_layout(rect=(0,.06,1,.9),h_pad=2,w_pad=2)
    return _save(fig,output,'connected_4class_blocked_gate','Four-class strict-pooling gate; no score generated','4class',comparison_path,
                 scientific_status='blocked_empty_population',score=None,reason=job.get('reason'),selection_data='clean TRAIN only')


def repeat_subset_summary(job):
    """Describe five-slot repeat outcomes without claiming independent CI trials."""
    grouped=defaultdict(list)
    for row in job.get('trials',[]):
        if row['stage']=='repeating':grouped[(row['source_id'],row['split'],float(row['noise_level']))].append(row)
    groups=[];paired={}
    for (source,split,noise),rows in sorted(grouped.items()):
        rows=sorted(rows,key=lambda row:row['repeat'])
        _require(len({row['repeat'] for row in rows})==len(rows),'Duplicate repeat index for a saved source/noise group')
        _require(all(isinstance(row['repeat'],int) and row['repeat'] in range(5) for row in rows),'Repeat indices must be among the five prescribed slots')
        def outcome(row):return row['choice_class'] if row['choice']>=0 else 'tie' if row['tie'] else 'no_decision'
        outcomes=[outcome(row) for row in rows];counts=dict(Counter(outcomes));n=len(rows)
        groups.append(dict(source_id=source,split=split,noise_level=noise,class_name=rows[0]['class_name'],
            expected_repetitions=5,repetitions=n,complete_five=n==5,
            outcome_counts=counts,distinct_outcomes=len(counts),modal_outcome_agreement_fraction=max(counts.values())/n,
            correct_fraction=sum(row['choice']==row['label'] for row in rows)/n,
            ties=sum(row['tie'] for row in rows),no_decisions=sum(row['timeout'] for row in rows),
            saved_repeats=[dict(repeat=row['repeat'],batch=row['batch'],slot=row['slot'],outcome=outcome(row)) for row in rows]))
        paired[(source,split)]={row['repeat']:row for row in rows}
    pairs=[]
    for source in sorted({key[0] for key in paired}):
        clean=paired.get((source,'test_clean'),{});noisy=paired.get((source,'test_noisy'),{})
        for repeat in sorted(set(clean)&set(noisy)):
            a,b=clean[repeat],noisy[repeat]
            first=a['choice_class'] if a['choice']>=0 else 'tie' if a['tie'] else 'no_decision'
            second=b['choice_class'] if b['choice']>=0 else 'tie' if b['tie'] else 'no_decision'
            pairs.append(dict(source_id=source,repeat=repeat,noise_level=b['noise_level'],clean_outcome=first,noisy_outcome=second,
                same_outcome=first==second,clean_native_slot=a['slot'],noisy_native_slot=b['slot'],same_native_slot=a['slot']==b['slot']))
    return dict(schema='connected_wang_repeat_subset_v1',task=job['task'],groups=groups,
        source_noise_groups=len(groups),complete_five_repeat_groups=sum(group['complete_five'] for group in groups),
        distinct_sources=len({group['source_id'] for group in groups}),paired_clean_high_noise_repeats=pairs,
        paired_outcome_agreement_fraction=sum(pair['same_outcome'] for pair in pairs)/len(pairs) if pairs else None,
        interpretation='Only five slot repetitions per selected source/noise condition. Clean/noise native slots reuse common random numbers; these are paired descriptive outcomes, not independent Monte Carlo samples or human repeated trials.')


def create_figures(comparison_path,output_dir,*,allow_partial=False):
    path=Path(comparison_path).resolve();comparison=json.loads(path.read_text(encoding='utf-8'))
    _require(comparison.get('schema')=='connected_wang_verified_comparison_v1','Expected a verified connected baseline comparison')
    jobs={job['task']:job for job in comparison['jobs']};_require(set(jobs)=={'3class','4class'},'Both task records are required')
    if not allow_partial:_require(comparison['status']=='complete_with_blocked_task','Final connected comparison is incomplete')
    else:_require(comparison['status'] in ('complete_with_blocked_task','partial','unavailable'),'Cannot visualize an invalid comparison')
    for job in jobs.values():_require(job['verification_status']!='invalid','Cannot plot invalid scientific evidence')
    active=jobs['3class'];blocked=jobs['4class']
    ready=active.get('verification_status')=='verified' and active.get('scientific_status') in ('complete','partial')
    if not allow_partial:_require(ready and active['scientific_status']=='complete','Complete independently verified three-class results are required')
    _require(blocked.get('verification_status')=='verified' and blocked.get('scientific_status')=='blocked_empty_population',
             'Expected an explicitly verified four-class pooling stop')
    _style();records=[]
    if ready:
        classes,groups=_summaries(active)
        if groups:
            records.extend([function(active,groups,classes,output_dir,path) for function in (_performance,_inputs,_confusions)])
    records.append(_blocked(blocked,output_dir,path))
    output=Path(output_dir).resolve();output.mkdir(parents=True,exist_ok=True)
    repeats=repeat_subset_summary(active)
    repeats.update(run_id=comparison['run_id'],comparison_sha256=sha256(path))
    (output/'repeat_subset_summary.json').write_text(json.dumps(repeats,indent=2,allow_nan=False),encoding='utf-8')
    lines=['Connected baseline repeat subset',repeats['interpretation'],'']
    for group in repeats['groups']:
        lines.append(f"{group['source_id']} | {group['split']} noise={group['noise_level']} | n={group['repetitions']}/5 | outcomes={group['outcome_counts']} | modal agreement={group['modal_outcome_agreement_fraction']:.3f} | correct={group['correct_fraction']:.3f}")
    if not repeats['groups']:lines.append('No independently verified repeated-image rows are available yet.')
    (output/'repeat_subset_summary.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    metadata=dict(schema='connected_wang_figures_v1',run_id=comparison['run_id'],comparison_sha256=sha256(path),
        source_comparison=str(path),plotting_source_sha256=sha256(__file__),figures=records,
        primary_stage='evaluating only; calibration and repeated-image trials excluded',interpretation_note=FOOT)
    (output/'figures_manifest.json').write_text(json.dumps(metadata,indent=2,allow_nan=False),encoding='utf-8')
    return records


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--comparison',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--allow-partial',action='store_true')
    args=parser.parse_args(argv)
    records=create_figures(args.comparison,args.output,allow_partial=args.allow_partial)
    print(json.dumps(dict(figures=len(records),output=str(args.output.resolve()))))


if __name__=='__main__':main()
