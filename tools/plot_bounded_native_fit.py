"""Reviewed source_0 TRAIN means and confusion; never a full-cohort/R10 claim."""
import os
os.environ['MPLBACKEND']='Agg'
from pathlib import Path
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
import matplotlib.pyplot as plt
from behavioral.pilot.common import read,sha
from tools.screen_native_aware_choices_repair01 import bind,bound
from tools.kaggle_parallel_vision import write_json


def plot(fits,review,output):
    cpu,tick=time.process_time(),time.monotonic();fits,review,output=map(lambda p:Path(p).resolve(),(fits,review,output))
    if output.exists():raise FileExistsError('Preserve reviewed figures')
    proof=read(review)
    if proof['status']!='verified' or proof['ledger']!=bind(fits/'outer_ledger.json'):raise ValueError('Independent matched TRAIN review first')
    records={arm:read(fits/arm/'TRAIN_result.json') for arm in ('reference','candidate')}
    curves={a:records[a]['calibrations']['M1']['training']['curves'] for a in records}
    for a in curves:
        if len(curves[a])!=15:raise ValueError('All class/noise mean groups required')
    output.mkdir(parents=True);files=[];classes=['cow','dog','horse']
    def save(fig,name):
        for suffix in ('png','svg'):
            p=output/(name+'.'+suffix);fig.savefig(p,dpi=180,facecolor='white');files.append(bind(p))
        plt.close(fig)
    fig,axes=plt.subplots(4,3,figsize=(12,11),sharex=True,sharey='row')
    for label,name in enumerate(classes):
        original=[c for c in curves['reference'] if c['label']==label]
        candidate=[c for c in curves['candidate'] if c['label']==label]
        x=[c['noise_level'] for c in original]
        if x!=[c['noise_level'] for c in candidate] or any(a['human']!=b['human'] for a,b in zip(original,candidate)):
            raise ValueError('Reference/candidate human targets are not aligned')
        for row,key in enumerate(('accuracy','DT','RT','C')):
            ax=axes[row,label]
            h=[100*c['human_accuracy'] if key=='accuracy' else c['human'][key] for c in original]
            ax.plot(x,h,'o-',color='black',lw=1.6,ms=4,label='Human TRAIN means')
            for a,data,color,style,title in [('reference',original,'#3476b3','--','Protected H / full Wang'),
                                              ('candidate',candidate,'#dd7930','-','Positive coupling / full Wang')]:
                y=[100*c['model_accuracy'] if key=='accuracy' else c['model'][key] for c in data]
                ax.plot(x,y,linestyle=style,marker='s' if a=='reference' else '^',ms=4,lw=1.4,color=color,label=title)
            ax.set_ylim(bottom=0);ax.grid(alpha=.18)
            if key in ('accuracy','C'):ax.set_ylim(0,100)
            if row==0:ax.set_title(name)
            if label==0:ax.set_ylabel(dict(accuracy='Accuracy (%)',DT='Mean DT (s)',RT='Mean RT (s)',C='Mean confidence')[key])
            if row==3:ax.set_xlabel('Pixel-noise level');ax.set_xticks(x)
    for row,key in ((1,'DT'),(2,'RT')):
        values=[c[who][key] for data in curves.values() for c in data for who in ('human','model')]
        axes[row,0].set_ylim(0,1.12*max(values))
    axes[0,0].legend(fontsize=7,loc='lower left')
    fig.suptitle('K3 / source_0 TRAIN pilot: 135 images, 20 subjects, actual R3\nMatched time and preselected M1 confidence; no held evaluation or final-model promotion',fontsize=12)
    fig.tight_layout(rect=(0,0,1,.94));save(fig,'behavioral_means')
    fig,axes=plt.subplots(1,3,figsize=(12,4.5));matrices={}
    base=records['reference']['calibrations']['M1']['training']
    matrices['Human TRAIN']=np.asarray(base['human_response_matrix']).reshape(5,3,5).mean(0)*100
    for arm,title in [('reference','Protected H / full Wang'),('candidate','Positive coupling / full Wang')]:
        matrices[title]=np.asarray(records[arm]['calibrations']['M1']['training']['native_response_matrix']).reshape(5,3,5).mean(0)*100
    for ax,(title,m) in zip(axes,matrices.items()):
        image=ax.imshow(m,vmin=0,vmax=100,cmap='Blues',aspect='auto')
        ax.set_title(title,fontsize=10);ax.set_xticks(range(5),classes+['tie','timeout'],rotation=35,ha='right');ax.set_yticks(range(3),classes)
        ax.set_xlabel('Response');ax.set_ylabel('Image class')
        for i in range(3):
            for j in range(5):ax.text(j,i,f'{m[i,j]:.1f}',ha='center',va='center',fontsize=9,color='white' if m[i,j]>55 else 'black')
    fig.suptitle('Same TRAIN pilot / response percentages averaged equally across five noise levels',fontsize=12)
    fig.tight_layout(rect=(0,0,.94,.9));fig.colorbar(image,ax=axes.ravel().tolist(),fraction=.025,pad=.02,label='Response (%)')
    save(fig,'confusion')
    result=dict(schema='reviewed_bounded_native_pilot_figures_v29',review=bind(review),files=files,plot_source_sha256=sha(__file__),
                actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
                held_evaluation_performed=False,whole_pipeline_or_final_R10_promotion=False,human_fit_accepted=False,goal_complete=False)
    write_json(output/'manifest.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--fits',type=Path,required=True);p.add_argument('--review',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();v=plot(a.fits,a.review,a.output);print(json.dumps(dict(figures=len(v['files']))))
