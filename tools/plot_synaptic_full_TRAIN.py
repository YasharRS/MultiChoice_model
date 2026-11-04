"""Verified full420-image TRAIN confirmation, preserving negative results."""
import os
os.environ['MPLBACKEND']='Agg'
from pathlib import Path
import argparse
import sys
import time
import numpy as np
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.synaptic_fulltrain_api import read,bind
from tools.synaptic_fulltrain_behavior import inputs
from behavioral.research.pooled_observation import make_target
from tools.kaggle_parallel_vision import write_json


def plot(choices,review,output,observers=None):
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every scientific figure export')
    cpu,tick=time.process_time(),time.monotonic();data,proof=read(choices),read(review)
    if proof['status']!='verified' or proof['producer']!=bind(choices):raise ValueError('Independent complete native choice review required')
    policy,protocol,fold,train,rows=inputs(data['policy']['path'],data['bank']['path'])
    target=make_target(train,3,norms=fold['norms']);matrices={n:np.asarray(v) for n,v in data['response_matrices'].items()}
    human=np.asarray(data['human_response_matrix']);classes=protocol['tasks']['3class']['classes'];calibrated={}
    if observers:
        checked=read(observers)
        if checked['choice_review']!=bind(review):raise ValueError('Wrong matched observer review')
        for name in ('reference','candidate'):
            v=checked[name]
            if v['status']!='verified':continue
            spec=v['result']
            if bind(spec['path'])!=spec:raise ValueError('Verified calibration changed')
            result=read(spec['path'])
            calibrated[name]={(float(c['noise_level']),c['label']):c for c in result['calibrations']['M1']['training']['curves']}
    output.mkdir(parents=True);saved=[];colors={'reference':'#64748b','candidate':'#087f8c'}
    labels={'reference':'Sensory events x1 (reference)','candidate':'Sensory events x2.5'}
    def export(fig,name):
        for ext in ('png','pdf','svg'):
            path=output/(name+'.'+ext);fig.savefig(path,dpi=170,bbox_inches='tight');saved.append(bind(path))
        plt.close(fig)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    measures=('accuracy','DT','RT','C') if len(calibrated)==2 else ('accuracy',)
    if len(measures)>1:
        fig,axes=plt.subplots(3,4,figsize=(16,10),squeeze=False)
    else:
        fig,panels=plt.subplots(1,3,figsize=(16,5.1));axes=panels.reshape(3,1)
    groups=list(target.groups);noises=sorted({float(g[0]) for g in groups});idx={g:i for i,g in enumerate(groups)};times={'DT':[],'RT':[]}
    for label in range(3):
        ii=[idx[float(n),label] for n in noises];x=np.array(noises)*100
        for col,measure in enumerate(measures):
            ax=axes[label,col]
            y=human[ii,label]*100 if measure=='accuracy' else np.asarray(target.means[measure])[ii]
            ax.plot(x,y,'o-',color='#1e293b',linewidth=2,label='Human TRAIN')
            for name in ('reference','candidate'):
                y2=matrices[name][ii,label]*100 if measure=='accuracy' else [calibrated[name][float(n),label]['model'][measure] for n in noises]
                ax.plot(x,y2,'s--',color=colors[name],label=labels[name])
                if measure in times:times[measure].extend(y2)
            if measure in times:times[measure].extend(y)
            if measure=='accuracy':ax.axhline(100/3,color='#94a3b8',linestyle=':');ax.set_ylim(0,100)
            if measure=='C':ax.set_ylim(0,100)
            ax.set(title=classes[label]+' | '+dict(accuracy='Choice accuracy',DT='Mean decisionTimes',RT='Mean reactionTimes',C='Mean confidence')[measure],
                xlabel='Gray-pixel noise (%)',xticks=x,ylabel='Correct (%)' if measure=='accuracy' else 'Confidence (0–100)' if measure=='C' else 'Reported time (s)')
            ax.grid(alpha=.2)
    for col,measure in enumerate(measures):
        if measure in times:
            for ax in axes[:,col]:ax.set_ylim(0,max(times[measure]+[.01])*1.15)
    h,l=axes[0,0].get_legend_handles_labels();fig.legend(h,l,loc='upper center',ncol=3,bbox_to_anchor=(.5,.955 if len(measures)>1 else .85),frameon=False)
    fig.suptitle('K3 locked sensory point | full original source_0 TRAIN\n420 images /84sources /20people /8400 observations /actual neural R3',y=.995,fontsize=14)
    note=('TRAIN-calibrated reports conditional on actual unique decisions.' if len(measures)>1 else
          'Class-bias guard failed; no new DT/RT/confidence calibration.')
    fig.text(.05,.015,'450cached +810new native paths. Ties/omissions remain choice errors. '+note+
        '\nOriginal source_0 TRAIN only; no held validation, uncertainty bands, final-R10 identity or accepted human fit.',fontsize=9)
    fig.tight_layout(rect=(0,.065 if len(measures)>1 else .14,1,.91 if len(measures)>1 else .77));export(fig,'K3_full_TRAIN_by_class')
    fig,axes=plt.subplots(1,3,figsize=(14,4.8),sharey=True)
    for ax,name,m in zip(axes,['Human','Reference x1','Sensory x2.5'],[human,matrices['reference'],matrices['candidate']]):
        a=m.reshape(5,3,5).mean(axis=0)*100;im=ax.imshow(a,vmin=0,vmax=100,cmap='Blues',aspect='auto')
        ax.set(title=name,xticks=range(5),xticklabels=classes+['tie','no decision'],yticks=range(3),yticklabels=classes,xlabel='Response')
        ax.tick_params(axis='x',rotation=30)
        for r in range(3):
            for c in range(5):ax.text(c,r,f'{a[r,c]:.1f}',ha='center',va='center',color='white' if a[r,c]>50 else '#1e293b')
    axes[0].set_ylabel('True class');fig.suptitle('Same full ownTRAIN support; 0–100% shared response scale; actual R3')
    fig.subplots_adjust(top=.8,bottom=.25,right=.87,wspace=.17);cax=fig.add_axes([.895,.28,.013,.46]);fig.colorbar(im,cax=cax,label='Response (%)')
    export(fig,'K3_full_TRAIN_confusions')
    result=dict(schema='full_ownTRAIN_sensory_confirmation_figure_manifest_v30',status='exported_visual_QA_pending',choices=bind(choices),choice_review=bind(review),observer_review=bind(observers) if observers else None,files=saved,
        no_new_fits=True,no_new_native_paths=True,best_replaced=False,human_fit_accepted=False,goal_complete=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(output/'manifest.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('choices','review','output'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--observers',type=Path);a=p.parse_args();r=plot(a.choices,a.review,a.output,a.observers)
    print(__import__('json').dumps(dict(status=r['status'],files=len(r['files']))))
