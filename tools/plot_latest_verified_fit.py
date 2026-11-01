"""Plot two reviewed human pilots without mixing their protocols or native R.

The plotted values are source-held-out means from independent review reports.
They are not outputs from currently running notebooks or population-level
acceptance evidence. Original review reports/figures remain unchanged.
"""
import argparse,json,hashlib
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
CLASSES={'3class':['Cow','Dog','Horse'],'4class':['Car','Cow','Cup','Pear']}
NOISES=(.68,.74,.8,.86,.92)


def plot(output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root=ROOT.parent/'work/iterative_human_fit/20261031t201300z'
    sources={'3class':root/'kernel_human_comparison/review_3class_02/comparison.json',
             '4class':root/'kernel_R10/gated_human_review/comparison.json'}
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('Keep every figure snapshot')
    output.mkdir(parents=True);data={};proofs={}
    for task,path in sources.items():
        d=json.loads(path.read_text())
        if d['status']!='verified' or d['task']!=task or d['full_human_fit_acceptance_met']:
            raise ValueError('Expected independently reviewed, incomplete-human-fit pilot')
        if d['native_repeats_per_image']!=({'3class':1,'4class':10}[task]):raise ValueError('Unexpected sampling protocol')
        data[task]=d;proofs[task]={'source':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'svg.fonttype':'none',
                         'axes.spines.top':False,'axes.spines.right':False})
    styles={'human':dict(color='#216a96',marker='o',ls='-',label='Human'),
            'reference':dict(color='#c38136',marker='s',ls='--',label='Reference'),
            'selected':dict(color='#159477',marker='^',ls='--',label='Selected by inner validation')}
    x=np.array(NOISES)*100
    fig,axes=plt.subplots(2,4,figsize=(14,7.8),layout='constrained')
    titles=['Psychometric','DT chronometric','RT chronometric','Confidence']
    for row,(task,d) in enumerate(data.items()):
        for col,key in enumerate(('accuracy','DT','RT','C')):
            ax=axes[row,col];values=[]
            for model in ('human','reference','selected'):
                curve=d['curves']['selected' if model=='human' else model]
                y=np.array([next(r for r in curve if r['noise_level']==n and r['correct'] is None)['human' if model=='human' else 'model'][key] for n in NOISES])
                if key=='accuracy':y*=100
                values.extend(y.tolist());ax.plot(x,y,lw=2,ms=5,**styles[model])
            ax.set(xticks=x,xlabel='Gray-pixel noise (%)',title=titles[col])
            ax.set_ylabel({'accuracy':'Accuracy (%)','DT':'Reported / predicted DT (s)',
                           'RT':'Reported / predicted RT (s)','C':'Confidence (0-100)'}[key])
            ax.set_ylim(0,100 if key in ('accuracy','C') else max(values)*1.18)
            ax.grid(alpha=.18)
            if col==0:
                ax.text(0,1.15,task.replace('class',' choices')+' | '+str(d['coverage']['noisy_images'])+' images | R='+str(d['native_repeats_per_image']),
                        transform=ax.transAxes,fontsize=11,fontweight='bold')
    handles,labels=axes[0,0].get_legend_handles_labels()
    axes[0,0].legend(handles,labels,loc='lower left',fontsize=8,frameon=False)
    fig.suptitle('Latest reviewed human fits | frozen SNN + full Wang',fontsize=15)
    fig.supxlabel('20 people/task; source-held-out predictions from internal nested CV. Rows use different pilot protocols (R1 vs R10).\nMeans only; no uncertainty bands. DT/RT/C condition on unique model responses; ties/timeouts remain errors in accuracy.\nThese are completed earlier pilots, not the five running SNN-case/Wang screens. No acceptable full human fit established.',fontsize=9)
    for suffix in ('png','svg'):fig.savefig(output/('human_fit_curves.'+suffix),dpi=175)
    plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(13,8.2),layout='constrained')
    for row,(task,d) in enumerate(data.items()):
        k=int(task[0]);labels=CLASSES[task]+['Tie','No choice']
        for col,name in enumerate(('human','reference','selected')):
            ax=axes[row,col];matrix=np.array(d['confusion_counts'][name]);pct=100*matrix/matrix.sum(axis=1,keepdims=True)
            if matrix.shape!=(k,k+2):raise ValueError('Confusion dimensions changed')
            accuracy=100*np.trace(matrix[:,:k])/matrix.sum()
            im=ax.imshow(pct,cmap='Blues',vmin=0,vmax=100,aspect='equal')
            for i in range(k):
                for j in range(k+2):ax.text(j,i,f'{pct[i,j]:.1f}',ha='center',va='center',fontsize=8,color='white' if pct[i,j]>50 else '#19334a')
            ax.set(xticks=range(k+2),xticklabels=labels,yticks=range(k),yticklabels=CLASSES[task],
                   xlabel='Response',ylabel=task.replace('class',' choices')+' | True class',
                   title=styles[name]['label']+f'\nAccuracy {accuracy:.1f}%')
        fig.colorbar(im,ax=list(axes[row]),label='Within true class (%)',shrink=.8)
    fig.suptitle('Response confusion | same noisy subset within each row',fontsize=15)
    fig.supxlabel('Every row of each matrix sums to 100%, including ties/no choice. Selected models vary by outer fold.\n3-choice:150 images x R1; 4-choice:200 images x R10; 20 humans/task. Different pilot protocols; no fresh final test.',fontsize=9)
    for suffix in ('png','svg'):fig.savefig(output/('human_fit_confusion.'+suffix),dpi=175)
    plt.close(fig)
    metadata={'schema':'latest_reviewed_human_fit_figures_v1','sources':proofs,
              'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'new_neural_trials':0,'human_fit_accepted':False,'currently_running_jobs_included':False,
              'figures':{p.name:{'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'bytes':p.stat().st_size} for p in output.iterdir()}}
    (output/'manifest.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    print(json.dumps({'output':str(output),'figures':list(metadata['figures'])}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    plot(parser.parse_args().output)
