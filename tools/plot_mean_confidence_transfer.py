"""Export confidence mean/noise/residual figures from the frozen held report."""
from pathlib import Path
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read
from tools.fit_human_bridge_native import binding
from tools.confidence_transfer_common import require
from tools.kaggle_parallel_vision import write_json


def curve(oof,side):
    noises=sorted({r['noise_level'] for r in oof['curves']});values=[]
    for noise in noises:
        points=[r for r in oof['curves'] if r['noise_level']==noise and r[side]['C'] is not None]
        values.append(float(np.average([r[side]['C'] for r in points],weights=[r['validation_rows'] for r in points])) if points else np.nan)
    return np.array(noises)*100,values


def plot(comparison,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    comparison,output=Path(comparison).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Keep earlier figure exports')
    c=read(comparison)
    if c['status']!='complete' or c['schema']!='current_mean_confidence_transfer_held_comparison_v1':raise ValueError('Complete frozen held report required')
    require(c['TRAIN_review']);proof=read(c['TRAIN_review']['path'])
    if proof['status']!='verified' or not c['selected_family_locked_before_held']:raise ValueError('No held-selected confidence curves')
    output.mkdir();fig,axes=plt.subplots(2,3,figsize=(16,9));fig.subplots_adjust(left=.065,right=.96,top=.83,bottom=.14,hspace=.45,wspace=.4)
    colors=dict(old_gap='#a76632',geometry='#4266a1',selected='#078b83',reference='#766b99',noimage='#999999')
    residual=[]
    for task in ('3class','4class'):
        cells=c['results'][task]['source']['pipeline']['selected']['oof']['curves']
        residual.extend([r['model']['C']-r['human']['C'] for r in cells if r['model']['C'] is not None])
    limit=max(1.,max(abs(np.array(residual))))
    for row,task in enumerate(('3class','4class')):
        q=c['results'][task]['source'];base=q['pipeline']['old_gap']['oof'];ax=axes[row,0]
        ax.plot(*curve(base,'human'),'ko-',lw=2,label='Human20')
        for family,style,label in [('old_gap','d--','Old gap'),('geometry','^--','M0 geometry'),('selected','s-','TRAIN-selected M0/M1')]:
            ax.plot(*curve(q['pipeline'][family]['oof'],'model'),style,color=colors[family],label=label)
        ax.plot(*curve(q['reference']['selected']['oof'],'model'),':',color=colors['reference'],lw=2,label='Matched reference: same freedom')
        ax.plot(*curve(q['noimage']['oof'],'model'),':',color=colors['noimage'],label='No-image control')
        ax.set(xlabel='Gray-pixel noise (%)',ylabel='Mean confidence (0–100)',ylim=(0,100),title=f'{task}: held-source confidence');ax.grid(alpha=.2)
        noises=sorted({r['noise_level'] for r in base['curves']});classes=['cow','dog','horse'] if task=='3class' else ['car','cow','cup','pear']
        cells=q['pipeline']['selected']['oof']['curves'];matrix=np.full((len(classes),len(noises)),np.nan)
        for point in cells:
            if point['model']['C'] is not None:matrix[point['label'],noises.index(point['noise_level'])]=point['model']['C']-point['human']['C']
        ax=axes[row,1];im=ax.imshow(matrix,cmap='RdBu_r',vmin=-limit,vmax=limit,aspect='auto')
        for i in range(len(classes)):
            for j in range(len(noises)):
                if np.isfinite(matrix[i,j]):ax.text(j,i,f'{matrix[i,j]:+.1f}',ha='center',va='center',fontsize=9,color='white' if abs(matrix[i,j])>limit*.6 else '#182b39')
        ax.set(xticks=range(len(noises)),xticklabels=[f'{n*100:g}' for n in noises],yticks=range(len(classes)),yticklabels=classes,
            xlabel='Gray-pixel noise (%)',title='Selected − human confidence (points)')
        fig.colorbar(im,ax=ax,fraction=.045,pad=.03)
        values=[q['pipeline'][f]['ratios_to_train_bootstrap']['weighted']['C_mean_mae'] for f in ('old_gap','geometry','selected')]
        values.extend([q['reference']['selected']['ratios_to_train_bootstrap']['weighted']['C_mean_mae'],q['noimage']['ratios_to_train_bootstrap']['weighted']['C_mean_mae']])
        ax=axes[row,2];bars=ax.bar(range(5),values,color=[colors[x] for x in ('old_gap','geometry','selected','reference','noimage')])
        ax.axhline(1,color='#a32323',ls='--',lw=1.2,label='Original human–human margin')
        for bar,value in zip(bars,values):ax.text(bar.get_x()+bar.get_width()/2,value,f'{value:.2f}',ha='center',va='bottom',fontsize=9)
        ax.set(xticks=range(5),xticklabels=['Old gap','M0','Selected','Reference','No image'],ylabel='C-MAE / original TRAIN margin',
            title='Confidence endpoint only',ylim=(0,max(1.2,max(values)*1.18)));ax.tick_params(axis='x',rotation=25);ax.yaxis.set_major_locator(MaxNLocator(nbins=5));ax.grid(axis='y',alpha=.18)
    fig.suptitle('Frozen SNN + full Wang R1 | current confidence calibration control',fontsize=15,y=.97)
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,ncol=3,loc='upper center',bbox_to_anchor=(.5,.93),frameon=False,fontsize=9)
    fig.text(.065,.08,'Families selected on own TRAIN before held scoring; source-grouped adaptive internal validation on the same20subjects/task.',fontsize=9)
    fig.text(.065,.06,'Curves/residuals pool out-of-fold means. Bars average fold errors before pooling, so cancellation across folds does not reduce the reported error.',fontsize=9)
    fig.text(.065,.035,'Native choices and old DT/RT predictions unchanged. One native path/image/head;64report integration points are not neural repeats. Overall human fit remains unaccepted.',fontsize=9)
    p=output/'mean_confidence_transfer.png';fig.savefig(p,dpi=180);fig.savefig(p.with_suffix('.svg'));plt.close(fig)
    write_json(output/'manifest.json',dict(comparison=binding(comparison),TRAIN_review=c['TRAIN_review'],files=[binding(p),binding(p.with_suffix('.svg'))],new_fits=0,new_native_paths=0))
    return p


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--comparison',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();print(plot(a.comparison,a.output))
