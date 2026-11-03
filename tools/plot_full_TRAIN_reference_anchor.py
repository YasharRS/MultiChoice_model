"""Primary mean curves for a verified reference-only TRAIN calibration."""
import os
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[_name]='1'
from pathlib import Path
import argparse,json,time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tools.seal_nmda_charge_image_review import read,meta,write_new


def plot(review_path,output):
    cpu,tick=time.process_time(),time.monotonic();proof=read(review_path)
    if proof['status']!='verified_reference_objective' or proof['rejected_candidates_refit']:
        raise ValueError('Verified reference-only objective required')
    item=proof['reference']['result']
    if meta(item['path'])!=item:raise ValueError('Fitted reference changed')
    result=read(item['path']);curves=result['calibrations']['M1']['training']['curves']
    if result['native_paths']!=1260 or result['human_TRAIN_rows']!=8400 or len(curves)!=15:
        raise ValueError('Original full source0 TRAIN/R3 support required')
    output=Path(output)
    if output.exists():raise FileExistsError('Preserve every figure export')
    output.mkdir(parents=True)
    fig,axes=plt.subplots(3,4,figsize=(12.8,8.7),sharex=True,sharey='col')
    columns=[('accuracy','Accuracy (%)'),('DT','Mean decisionTimes (s)'),
             ('RT','Mean reactionTimes (s)'),('C','Mean confidence / 100')]
    for label,name in enumerate(('Cow','Dog','Horse')):
        group=sorted((c for c in curves if c['label']==label),key=lambda c:c['noise_level'])
        x=[c['noise_level'] for c in group]
        if len(group)!=5:raise ValueError('Every class/noise condition required')
        for col,(key,title) in enumerate(columns):
            ax=axes[label,col]
            for owner,color,marker,style in [('human','#555b66','o','-'),('model','#007f8b','s','--')]:
                y=[100*c[owner+'_accuracy'] if key=='accuracy' else c[owner][key] for c in group]
                if not np.isfinite(y).all():raise ValueError('No fabricated curves for missing endpoints')
                ax.plot(x,y,color=color,marker=marker,ls=style,lw=1.5,ms=4,label=owner.capitalize())
            if label==0:ax.set_title(title,fontsize=11)
            if col==0:ax.set_ylabel(name,fontsize=12)
            ax.grid(alpha=.2);ax.spines[['top','right']].set_visible(False)
            if label==2:ax.set_xlabel('Recorded noise level')
            if key in ('accuracy','C'):ax.set_ylim(0,100)
            else:
                upper=max(c[owner][key] for c in curves for owner in ('human','model'))*1.12
                ax.set_ylim(0,upper)
    axes[0,0].legend(loc='lower left',frameon=False,fontsize=9)
    fig.suptitle('Frozen K3 head / Wang reference: full source-fold 0 TRAIN only\n420 noisy images · 20 people · actual neural R3 · empirical time/confidence calibration',fontsize=13)
    fig.text(.5,.02,'Reference only: no candidate improvement, held validation, final R10 or accepted human-fit claim. Neural-stream uncertainty is not shown.',ha='center',fontsize=8.7)
    fig.subplots_adjust(top=.87,bottom=.10,left=.065,right=.99,hspace=.22,wspace=.19)
    artifacts=[]
    for suffix in ('png','pdf','svg'):
        path=output/('K3_full_TRAIN_reference_behaviour.'+suffix)
        fig.savefig(path,dpi=180,bbox_inches='tight');artifacts.append(meta(path))
    plt.close(fig)
    record=dict(status='exported_visual_review_pending',review=meta(review_path),artifacts=artifacts,
        same_source0_TRAIN_support=True,not_a_best_fit_replacement=True,
        held_evaluation=False,new_neural_paths=0,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_new(output/'manifest.json',record);return record


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--review',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=plot(a.review,a.output);print(json.dumps(dict(status=r['status'])))
