"""Export reviewed TRAIN-only curves/confusions with explicit task/model scope."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tools.nmda_charge_image_api import read,bind


def export(choices,review,fits,output):
    cpu,tick=time.process_time(),time.monotonic();output=Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every reviewed plot export')
    choice=read(choices);proof=read(review);fits=Path(fits)
    if proof['status']!='verified' or proof['choice_review']['path']!=str(Path(choices).with_name('nmda_charge_choice_TRAIN_review_01.json').resolve()):
        raise ValueError('Independent matched TRAIN review required')
    compared=next(c for c in proof['comparisons'] if c['cell']=='K3_H75' and c['status']=='verified')
    plan=read(fits/'plan.json');new=read(fits/'K3_H75/TRAIN_result.json');old=read(plan['cached_K3_H100']['result']['path'])
    if bind(plan['cached_K3_H100']['result']['path'])!=plan['cached_K3_H100']['result']:raise ValueError('Cached unchanged reference changed')
    output.mkdir();artifacts=[]
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white','savefig.facecolor':'white'})
    colors={'human':'#222222','reference':'#7b8794','candidate':'#007e87'}
    names=['Cow','Dog','Horse'];noise=sorted({r['noise_level'] for r in new['calibrations']['M1']['training']['curves']})
    a=new['calibrations']['M1']['training']['curves'];b=old['calibrations']['M1']['training']['curves']
    fig,axes=plt.subplots(3,4,figsize=(13.5,8.8),sharex=True,sharey='col')
    columns=[('accuracy','Accuracy (%)',100.),('DT','Mean reported DT (ms)',1000.),('RT','Mean reported RT (ms)',1000.),('C','Mean confidence (0-100)',1.)]
    for label in range(3):
        na=sorted([r for r in a if r['label']==label],key=lambda r:r['noise_level'])
        ob=sorted([r for r in b if r['label']==label],key=lambda r:r['noise_level'])
        if len(na)!=5 or [r['noise_level'] for r in na]!=[r['noise_level'] for r in ob]:raise ValueError('Class/noise alignment changed')
        for col,(metric,title,scale) in enumerate(columns):
            ax=axes[label,col]
            if metric=='accuracy':
                human=[r['human_accuracy']*scale for r in na];reference=[r['model_accuracy']*scale for r in ob];candidate=[r['model_accuracy']*scale for r in na]
            else:
                human=[r['human'][metric]*scale for r in na];reference=[r['model'][metric]*scale for r in ob];candidate=[r['model'][metric]*scale for r in na]
            ax.plot(noise,human,'o-',c=colors['human'],lw=1.7,ms=4,label='Human')
            ax.plot(noise,reference,'s--',c=colors['reference'],lw=1.3,ms=3,label='Same head / NMDA 100 ms')
            ax.plot(noise,candidate,'^-',c=colors['candidate'],lw=1.6,ms=4,label='Same head / area-matched NMDA 75 ms')
            ax.grid(alpha=.18);ax.set_xticks(noise);ax.tick_params(axis='x',rotation=25)
            if col in (0,3):ax.set_ylim(0,100)
            else:ax.set_ylim(bottom=0)
            if label==0:ax.set_title(title,fontweight='bold')
            if col==0:ax.set_ylabel(names[label],fontweight='bold')
            if label==2:ax.set_xlabel('Recorded noise level')
    # Sharing an axis disables later autoscaling after the first explicit limit.
    # Compute both bounds after all three classes and both models are drawn.
    for column,metric in ((1,'DT'),(2,'RT')):
        largest=max(float(row[who][metric])*1000. for row in a+b for who in ('human','model'))
        axes[0,column].set_ylim(0,largest*1.12)
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.945),ncol=3,frameon=False)
    fig.suptitle('Frozen SNN + fixed human-TRAIN connector: changing only Wang NMDA dynamics\nSource-fold 0 TRAIN pilot | 27 sources, 135 images, 20 people, actual neural R3',fontsize=12,y=.997)
    fig.text(.5,.008,'Means only; uncertainty not shown. DT/RT use the same empirical reporting family. No held evaluation, final-R10 identity or accepted human-fit claim.',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.025,1,.89))
    def save(fig,name):
        for suffix in ('png','pdf','svg'):
            p=output/(name+'.'+suffix);fig.savefig(p,dpi=180,bbox_inches='tight');artifacts.append(bind(p))
        plt.close(fig)
    save(fig,'K3_paired_TRAIN_curves')
    matrices=choice['response_matrices'];human=np.asarray(matrices['K3_H75']['human_response_matrix']).reshape(5,3,5).mean(0)
    ref=np.asarray(matrices['K3_H100']['model_response_matrix']).reshape(5,3,5).mean(0)
    cand=np.asarray(matrices['K3_H75']['model_response_matrix']).reshape(5,3,5).mean(0)
    fig,axes=plt.subplots(1,3,figsize=(12.3,3.4),sharey=True)
    for ax,m,title in zip(axes,(human,ref,cand),('Human','Same head / NMDA 100 ms','Same head / area-matched NMDA 75 ms')):
        im=ax.imshow(m*100,vmin=0,vmax=100,cmap='Blues',aspect='auto')
        for y in range(3):
            for x in range(5):ax.text(x,y,f'{m[y,x]*100:.1f}',ha='center',va='center',color='white' if m[y,x]>.55 else '#172c43',fontsize=9)
        ax.set_xticks(range(5),names+['Tie','No decision'],rotation=30,ha='right');ax.set_yticks(range(3),names);ax.set_title(title,fontsize=10);ax.set_xlabel('Response')
    axes[0].set_ylabel('True class');fig.subplots_adjust(left=.065,right=.9,bottom=.28,top=.79,wspace=.2)
    bar=fig.add_axes([.92,.28,.014,.51]);fig.colorbar(im,cax=bar,label='Response (%)')
    fig.suptitle('Same TRAIN sources / noise levels: response matrices include missing decisions',fontsize=11)
    save(fig,'K3_paired_TRAIN_confusions')
    fig,axes=plt.subplots(1,3,figsize=(12,3.6));metrics=['choice_jsd','accuracy_mae','max_response_bias'];titles=['Response JSD (lower is better)','Accuracy error (percentage points)','Largest response bias (percentage points)']
    cells=['K3_W100','K3_W75','K3_H100','K3_H75'];labels=['Visual / 100','Visual / 75','Human head / 100','Human head / 75']
    for ax,key,title in zip(axes,metrics,titles):
        values=[choice['all_cells'][c][key]*(1 if key=='choice_jsd' else 100.) for c in cells]
        ax.bar(range(4),values,color=['#a6a6a6','#cf9e54','#7b8794','#007e87']);ax.set_xticks(range(4),labels,rotation=30,ha='right');ax.set_title(title,fontsize=10);ax.set_ylim(bottom=0);ax.grid(axis='y',alpha=.15)
        for i,v in enumerate(values):ax.text(i,v,f'{v:.3f}' if key=='choice_jsd' else f'{v:.2f}',ha='center',va='bottom',fontsize=8)
        ax.set_ylim(top=max(values)*1.23)
    fig.suptitle('K3 four-cell diagnostic: identical gain 16, contrast 0.25, evidence window 1000 ms\nActual paired R3; all head/parameter cells retained; no recurrence-necessity claim',fontsize=11)
    fig.tight_layout(rect=(0,0,1,.88));save(fig,'K3_four_cell_choice_comparison')
    response_frequencies=dict(human=human.mean(0).tolist(),reference=ref.mean(0).tolist(),candidate=cand.mean(0).tolist())
    summary=dict(schema='reviewed_NMDA_TRAIN_result_plot_manifest_v29',scope='source0 TRAIN pilot only; no full-model or final-R10 promotion',
        choices=bind(choices),observer_review=bind(review),fits_plan=bind(fits/'plan.json'),generator=bind(__file__),
        metrics=compared,relative_joint_improvement=1-compared['candidate']['components']['total']/compared['reference']['components']['total'],
        response_frequencies=response_frequencies,artifacts=artifacts,axes='Accuracy/confidence0-100; DT/RTzero-based(sharedbycolumn);confusion0-100 including tie/timeout.',
        empirical_times_not_raw_neural_latency=True,actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
        human_fit_accepted=False,Wang_added_value_established=False,goal_complete=False)
    (output/'manifest.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('choices','review','fits','output'):parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args();r=export(args.choices,args.review,args.fits,args.output)
    print(json.dumps(dict(status='exported',artifacts=len(r['artifacts']),joint_improvement_fraction=r['relative_joint_improvement'],response_frequencies=r['response_frequencies'])))
