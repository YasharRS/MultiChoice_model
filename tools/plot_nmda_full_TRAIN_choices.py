"""Plot only verified full-TRAIN choices; no borrowed time/confidence scores."""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_n]='1'
from pathlib import Path
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tools.nmda_train_confirmation_api import read,bind
from tools.kaggle_parallel_vision import write_json


def plot(report,review,observer_review,output):
    cpu,tick=time.process_time(),time.monotonic()
    data=read(report);proof=read(review);observer=read(observer_review)
    if (proof['status']!='verified' or proof['producer_report']!=bind(report)
            or observer['status']!='verified' or observer['choice_review']!=bind(review)):
        raise ValueError('Independent full-TRAIN choice and no-fit decision required')
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every plot export')
    output.mkdir(parents=True);colors=['#7d8b9b','#087f8c'];names=['NMDA 100 ms','NMDA 75 ms']
    reference=proof['all_cells']['K3_H100'];candidate=proof['all_cells']['K3_H75']
    margins=data['cases'][0]['original_human_human_margins']
    fig,axes=plt.subplots(1,4,figsize=(16.6,4.7))
    settings=[('choice_jsd','Choice distribution error (JSD)',1.,.04,margins['choice_jsd']),
        ('accuracy_mae','Accuracy error vs human (pp)',100.,15.,margins['accuracy']),
        ('max_response_bias','Largest class bias (pp)',100.,6.,reference['max_response_bias']),
        ('timeout_fraction','No decision (%)',100.,1.,None)]
    for ax,(key,title,scale,upper,limit) in zip(axes,settings):
        values=[reference[key]*scale,candidate[key]*scale]
        barcolors=colors if key!='max_response_bias' else [colors[0],'#b65045']
        bars=ax.bar(names,values,color=barcolors,width=.6)
        for bar,v in zip(bars,values):
            ax.text(bar.get_x()+bar.get_width()/2,v+upper*.025,f'{v:.4f}' if scale==1 else f'{v:.2f}',ha='center',fontsize=11)
        if limit is not None:
            ax.axhline(limit*scale,color='#333333',linestyle='--',linewidth=1,
                label='Original human–human margin' if key!='max_response_bias' else 'Registered nonworse limit')
            ax.legend(loc='upper right',fontsize=7,frameon=False)
        ax.set(ylim=(0,upper),title=title);ax.grid(axis='y',alpha=.17)
        ax.spines[['top','right']].set_visible(False)
    fig.suptitle('K3 fixed head / paired full source-fold 0 TRAIN confirmation\n84 sources · 420 noisy images · 20 people · actual neural R3',fontsize=15,y=.98)
    fig.text(.5,.02,'Choices/accuracy/omissions improved; the fixed class-bias guard failed. No new DT/RT/confidence fit or joint score; no held evaluation or final-R10 acceptance.',ha='center',fontsize=9)
    fig.subplots_adjust(top=.74,bottom=.17,left=.045,right=.99,wspace=.3)
    saved=[]
    for suffix in ('png','pdf','svg'):
        p=output/('K3_full_TRAIN_choice_errors.'+suffix);fig.savefig(p,dpi=180,bbox_inches='tight');saved.append(bind(p))
    plt.close(fig)
    matrices=data['response_matrices'];h=np.asarray(matrices['K3_H100']['human_response_matrix'])
    sources=[h,np.asarray(matrices['K3_H100']['model_response_matrix']),np.asarray(matrices['K3_H75']['model_response_matrix'])]
    fig,axes=plt.subplots(1,3,figsize=(13.8,4.7),sharey=True)
    for ax,title,m in zip(axes,['Human',*names],sources):
        # Original condition order is five noise levels, then three true classes.
        matrix=m.reshape(5,3,5).mean(axis=0)*100
        im=ax.imshow(matrix,cmap='Blues',vmin=0,vmax=100,aspect='auto')
        ax.set(title=title,xticks=range(5),xticklabels=['Cow','Dog','Horse','Tie','No decision'])
        ax.set_yticks(range(3),['Cow','Dog','Horse']);ax.tick_params(axis='x',rotation=30)
        for i in range(3):
            for j in range(5):ax.text(j,i,f'{matrix[i,j]:.1f}',ha='center',va='center',color='white' if matrix[i,j]>50 else '#21354a')
        ax.set_xlabel('Response')
    axes[0].set_ylabel('True class')
    fig.suptitle('Same full TRAIN support; omissions retained; neural R3 is not precise per-image choice probability',fontsize=12)
    fig.subplots_adjust(top=.78,bottom=.21,left=.06,right=.86,wspace=.17)
    # Reserve a fixed strip outside the three matrices; a later subplot layout
    # must not move the colorbar onto the final response columns.
    cax=fig.add_axes([.885,.25,.013,.49])
    fig.colorbar(im,cax=cax,label='Response (%)')
    for suffix in ('png','pdf','svg'):
        p=output/('K3_full_TRAIN_confusions.'+suffix);fig.savefig(p,dpi=180,bbox_inches='tight');saved.append(bind(p))
    plt.close(fig)
    result=dict(schema='verified_full_TRAIN_NMDA_choice_only_plot_manifest_v29',status='exported_visual_review_pending',
        choices=bind(report),choice_review=bind(review),observer_review=bind(observer_review),artifacts=saved,
        reference=reference,candidate=candidate,primary_joint_score_computed=False,new_DT_RT_confidence_scores=False,
        scope='Source0 ownTRAIN only, not held cross-validation or one final R10 model',
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
        best_replaced=False,human_fit_accepted=False,goal_complete=False)
    write_json(output/'manifest.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('report','review','observer-review','output'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();r=plot(a.report,a.review,a.observer_review,a.output);print(json.dumps(dict(status=r['status'],artifacts=len(r['artifacts']))))
