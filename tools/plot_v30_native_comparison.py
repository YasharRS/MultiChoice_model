"""Show every registered pilot arm; no new fit, ranking, or held evaluation."""
import os
os.environ['MPLBACKEND']='Agg'
from pathlib import Path
import argparse
import json
import sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
import matplotlib.pyplot as plt
from tools.v30_native_behavior_inputs import inputs,read,bind
from behavioral.research.pooled_observation import make_target
from tools.kaggle_parallel_vision import write_json

STYLES={'ON20':('Protected ON20','#64748b','--'),
        'ON_label_free':('Label-free ON','#8b5cf6',':'),
        'a1p5':('Sensory events x1.5','#0d9488','-'),
        'a2p5':('Sensory events x2.5','#d97706','-'),
        'OFF35':('Recurrence OFF35','#c026d3','-.')}


def plot(choices,choice_review,output,observer_review=None):
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every scientific plot export')
    report,proof=read(choices),read(choice_review)
    if proof['status']!='verified' or proof['producer']!=bind(choices):raise ValueError('Independent native choice verification required')
    reg,banks,cells,rows,contexts=inputs(report['registration']['path'],report['bank_root'])
    observers=read(observer_review) if observer_review else None
    if observers and observers['choice_review']!=bind(choice_review):raise ValueError('Observer comparison belongs to another native pilot')
    output.mkdir(parents=True);files=[]
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    for task,context in contexts.items():
        k=int(task[0]);prefix='K'+str(k);classes=read(reg['protocol']['path'])['tasks'][task]['classes']
        target=make_target(context['train'],k,norms=context['fold']['norms'])
        groups=list(target.groups);noises=sorted({float(g[0]) for g in groups});idx={g:i for i,g in enumerate(groups)}
        matrix=np.asarray(report['human_response_matrices'][task]);models={n:np.asarray(v) for n,v in report['response_matrices'].items() if n.startswith(prefix+'_')}
        calibrated={}
        if observers:
            for name,entry in observers['verified_cells'].items():
                if not name.startswith(prefix+'_') or entry['status']!='verified':continue
                spec=entry['result']
                if bind(spec['path'])!=spec:raise ValueError('Verified observer bytes changed')
                fitted=read(spec['path']);curves=fitted['calibrations']['M1']['training']['curves']
                calibrated[name]={(float(c['noise_level']),int(c['label'])):c for c in curves}
        fig,axes=plt.subplots(k,4,figsize=(17,3.05*k),squeeze=False)
        tops={name:[] for name in ('DT','RT')}
        for label in range(k):
            indexes=[idx[float(n),label] for n in noises];x=np.array(noises)*100
            for col,measure in enumerate(('accuracy','DT','RT','C')):
                ax=axes[label,col]
                human=matrix[indexes,label]*100 if measure=='accuracy' else np.asarray(target.means[measure])[indexes]
                ax.plot(x,human,'o-',color='#1e293b',linewidth=2,label='Human TRAIN')
                for suffix,(title,color,style) in STYLES.items():
                    name=prefix+'_'+suffix
                    if not cells[name]['native_controls_eligible']:title+=' (control failed; descriptive)'
                    if measure=='accuracy':values=models[name][indexes,label]*100
                    elif name in calibrated:values=[calibrated[name][float(n),label]['model'][measure] for n in noises]
                    else:continue
                    ax.plot(x,values,marker='s',linestyle=style,color=color,label=title,markersize=4)
                    if measure in tops:tops[measure].extend(v for v in values if v is not None and np.isfinite(v))
                if measure in tops:tops[measure].extend(v for v in human if np.isfinite(v))
                if measure=='accuracy':ax.axhline(100/k,color='#94a3b8',linestyle=':',linewidth=1);ax.set_ylim(0,100)
                elif measure=='C':ax.set_ylim(0,100)
                ax.set_title(classes[label]+' | '+{'accuracy':'Choice accuracy','DT':'Mean decisionTimes','RT':'Mean reactionTimes','C':'Mean confidence'}[measure])
                ax.set_xlabel('Gray-pixel noise (%)');ax.set_xticks(x)
                ax.set_ylabel('Correct (%)' if measure=='accuracy' else 'Confidence (0–100)' if measure=='C' else 'Reported time (s)')
                ax.grid(alpha=.2)
                if measure!='accuracy' and not calibrated:
                    ax.text(.5,.08,'No qualified matched model report',transform=ax.transAxes,ha='center',fontsize=8,color='#64748b')
        for col,measure in [(1,'DT'),(2,'RT')]:
            top=max(tops[measure]+[.01])*1.15
            for ax in axes[:,col]:ax.set_ylim(0,top)
        handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',ncol=3,bbox_to_anchor=(.5,.955),frameon=False)
        fig.suptitle(f'{k}-choice | registered native R3 TRAIN pilot | all {len(context["ids"])} selected noisy images\n20 participants; {len(context["train"]):,} observations; source_0 training support only',y=.997,fontsize=14)
        fig.text(.06,.012,'All registered arms shown; no ranking or incumbent replacement. Ties/omissions remain choice errors.\nTimes/confidence are matched TRAIN-calibrated reports conditional on actual unique decisions; missing/invalid maps are omitted. Not held validation or a final single-identity R10 fit.',fontsize=9,color='#475569')
        fig.tight_layout(rect=(0,.055,1,.91))
        for ext in ('png','pdf','svg'):
            p=output/(task+'_native_pilot_by_class.'+ext);fig.savefig(p,dpi=170);files.append(bind(p))
        plt.close(fig)
        fig,axs=plt.subplots(2,3,figsize=(15,7.8));names=['Human',*[prefix+'_'+s for s in STYLES]]
        for ax,name in zip(axs.flat,names):
            values=matrix if name=='Human' else models[name]
            a=values.reshape(5,k,k+2).mean(axis=0)*100
            handle=ax.imshow(a,vmin=0,vmax=100,cmap='Blues',aspect='auto')
            panel_title='Human TRAIN' if name=='Human' else STYLES[name[len(prefix)+1:]][0]
            if name!='Human' and not cells[name]['native_controls_eligible']:panel_title+=' (40Hz control failed)'
            ax.set(xticks=range(k+2),xticklabels=classes+['tie','no decision'],yticks=range(k),yticklabels=classes,
                title=panel_title,xlabel='Response',ylabel='True class')
            ax.tick_params(axis='x',rotation=30)
            for r in range(k):
                for c in range(k+2):ax.text(c,r,f'{a[r,c]:.1f}',ha='center',va='center',fontsize=8,color='white' if a[r,c]>55 else '#1e293b')
        # An explicit colorbar axis avoids overlapping long response labels
        # when the shared subplot layout is adjusted after plotting.
        colorbar_axis=fig.add_axes((.945,.16,.016,.66))
        fig.colorbar(handle,cax=colorbar_axis,label='Responses (%)')
        fig.suptitle(f'{k}-choice | same-source TRAIN pilot | pooled over five noise levels; R3 native paths\nFrozen evidence; paired seeds/slots. OFF keeps ON sensory schedules, with label-free35Hz; fixed ablation only.',fontsize=12)
        fig.subplots_adjust(left=.07,right=.88,top=.84,bottom=.13,hspace=.65,wspace=.35)
        for ext in ('png','pdf','svg'):
            p=output/(task+'_native_pilot_confusions.'+ext);fig.savefig(p,dpi=170);files.append(bind(p))
        plt.close(fig)
    value=dict(schema='registered_v30_native_pilot_plots',choices=bind(choices),choice_review=bind(choice_review),
        observer_review=bind(observer_review) if observer_review else None,files=files,new_fits=0,new_native_paths=0,
        held_human_outcomes_read=False,human_fit_accepted=False,Wang_added_value_established=False,goal_complete=False)
    write_json(output/'manifest.json',value);return value


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('choices','choice-review','output'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--observer-review',type=Path)
    a=p.parse_args();r=plot(a.choices,a.choice_review,a.output,a.observer_review);print(json.dumps(dict(files=len(r['files']))))
