"""Plot reviewed conditional TRAIN population-mixture choices, not final fits."""
from pathlib import Path
import argparse
import json
import sys
import textwrap
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tools.population_gain_api import read,bind,sha
from tools.kaggle_parallel_vision import write_json


def plot(review_path,output):
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every plotted result')
    proof=read(review_path)
    if proof['status']!='verified' or bind(proof['producer']['path'])!=proof['producer']:
        raise ValueError('Independent complete choice review required')
    data=read(proof['producer']['path']);output.mkdir(parents=True)
    fig,axes=plt.subplots(2,3,figsize=(16,10.5))
    fig.subplots_adjust(left=.06,right=.985,top=.9,bottom=.23,hspace=.48,wspace=.32)
    colors={'Human':'#24364a','Reference':'#8e99a8','moderate':'#008d97','wide':'#bf6b25'}
    labels={'3class':['Cow','Dog','Horse'],'4class':['Car','Cow','Cup','Pear']}
    noise=np.array([68,74,80,86,92]);notes=[]
    for row,task in enumerate(('3class','4class')):
        result=data['tasks'][task];k=int(task[0]);folds=result['folds']
        matrices={'Human':np.mean([f['human_validation_matrix'] for f in folds],axis=0),
                  'Reference':np.mean([f['reference_matrix'] for f in folds],axis=0)}
        for family in ('moderate','wide'):
            r=result['family_summaries'][family]
            if r['status']=='complete_conditional_innerCV':matrices[family]=np.array(r['OOF_matrix'])
        ax=axes[row,0]
        for name,m in matrices.items():
            cube=m.reshape(5,k,k+2);accuracy=np.mean([cube[:,c,c] for c in range(k)],axis=0)*100
            ax.plot(noise,accuracy,'o-' if name=='Human' else 's--',color=colors[name],label=name,lw=2)
        ax.axhline(100/k,color='#b3bac2',ls=':',label='Chance')
        ax.set(ylim=(0,100),xticks=noise,xlabel='Gray-pixel noise (%)',ylabel='Accuracy (%)',title=f'{k}-choice | conditional inner-source validation')
        ax.grid(alpha=.18);ax.legend(fontsize=8)
        ax=axes[row,1];names=list(matrices);width=.8/len(names);x=np.arange(k+2)
        for n,name in enumerate(names):
            ax.bar(x+(n-(len(names)-1)/2)*width,100*matrices[name].mean(0),width,color=colors[name],label=name)
        ax.set(ylim=(0,100),xticks=x,xticklabels=labels[task]+['Tie','No choice'],ylabel='Response frequency (%)',title=f'{k}-choice | bias and omissions retained')
        ax.tick_params(axis='x',rotation=20);ax.grid(axis='y',alpha=.18)
        ax=axes[row,2];scorenames=['Reference','Noise-only']
        scores=[np.mean([f['reference_loss'] for f in folds]),np.mean([f['noimage_loss'] for f in folds])]
        for family in ('moderate','wide'):
            s=result['family_summaries'][family]
            if s['status']=='complete_conditional_innerCV':scorenames.append(family);scores.append(s['validation_loss'])
        ax.bar(scorenames,scores,color=[colors.get(n,'#dad9c5') for n in scorenames])
        ax.set(ylim=(0,max(scores)*1.25 if max(scores)>0 else 1),ylabel='Original normalized choice loss (lower is better)',title=f'{k}-choice | fixed original human-human scales')
        ax.grid(axis='y',alpha=.18)
        for i,value in enumerate(scores):ax.text(i,value+max(scores)*.02,f'{value:.3f}',ha='center',fontsize=9)
        eligible=[name for name,r in proof['tasks'][task]['families'].items() if r['eligible_for_native_confirmation_with_locked_weight']]
        notes.append(f'K{k}: '+('eligible only for full ownTRAIN confirmation: '+', '.join(eligible) if eligible else 'no candidate qualifies for confirmation; reference retained'))
    fig.suptitle('Persistent common-gain population hypothesis | reviewed native-component pilot',fontsize=16)
    footer=('All 20 participants/task; source0 TRAIN pilot: 150/200 noisy images. Conditional inner-source calibration on frozen heads.\n'
            'R3 per gain component versus cached R3 reference: Monte Carlo precision differs; off-diagonal sensitivity is auxiliary.\n'
            'Population weights are not extra neural trials. Persistence versus per-trial variability is not identified.\n'
            'No new DT/RT/confidence fit, original outer-held test, final R10 identity or full human-fit acceptance.\n'+'\n'.join(notes))
    fig.text(.5,.025,footer,ha='center',va='bottom',fontsize=9)
    files={}
    for ext in ('png','pdf','svg'):
        path=output/('population_choice_comparison.'+ext);fig.savefig(path,dpi=160,bbox_inches='tight');files[ext]=bind(path)
    plt.close(fig)
    result=dict(status='reviewed_conditional_choice_plots_exported',review=bind(review_path),producer=proof['producer'],files=files,
                axes='Accuracy/frequencies0--100; choice-losszero based. No uncertainty interval fabricated from R3.',
                new_fits=0,new_native_paths=0,human_fit_accepted=False,goal_complete=False)
    write_json(output/'manifest.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--review',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=plot(a.review,a.output);print(json.dumps(dict(status=r['status'])))
