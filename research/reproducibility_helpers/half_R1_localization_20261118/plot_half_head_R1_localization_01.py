"""Plot independently reviewed R1 raw choices/locked DT; no fits or promotion."""
import csv,hashlib,importlib.util,json,math,os,statistics,sys,time
from datetime import datetime,timezone
from pathlib import Path
BASE=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
REPO=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
OUT=BASE/'output/filtered_wang_fit_20261118_01';IND=Path(__file__).resolve().parent
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
sys.path.insert(0,str(REPO))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from tools.monitor_intrinsic_filtered_wang import numerical_slot
from tools.kaggle_parallel_vision import state_lock
from tools.plot_filtered_intrinsic_r3 import human_cells
def pin(path):
    path=Path(path).resolve();b=path.read_bytes();return dict(path=str(path),sha256=hashlib.sha256(b).hexdigest(),bytes=len(b))
def read(path):return json.loads(Path(path).read_bytes())
def checked(receipt):
    assert pin(receipt['path'])['sha256']==receipt['sha256'];return read(receipt['path'])
def sem(values):return statistics.stdev(values)/math.sqrt(len(values))
def main():
    destination=OUT/'K3_half_R1_localization_figures_01';assert not destination.exists()
    review=IND/'actual_shared_K3_half_rank_one_R1_review_02.json';assert pin(review)['sha256']=='b03ca23476f49dbb4b137fc3e40fc60d2bc053b6a255d528b2328a2551f8cd1f'
    fullreview=IND/'actual_shared_K3_rank_one_R1_review_01.json';assert read(fullreview)['status']=='passed'
    b=checked(read(review)['verified_bank']);full=checked(read(fullreview)['verified_bank']);target=checked(b['target'])
    assert b['accepted'] is False and full['accepted'] is False and target['observations']==10785
    records=[b['records'][0],full['records'][1],b['records'][1]];scores=[checked(r['score']) for r in records]
    rows=[checked(r['endpoints']) for r in records]
    assert checked(b['records'][0]['endpoints'])==checked(full['records'][0]['endpoints'])
    assert all(len(r)==540 and {(x['index'],x['repeat']) for x in r}=={(i,0) for i in range(540)} for r in rows)
    streams=[{x['index']:(x['native_seed'],x['slot']) for x in r} for r in rows];assert streams[0]==streams[1]==streams[2]
    start,cpu=time.monotonic(),time.process_time()
    with numerical_slot(state_lock,REPO.parent/'work/native_intrinsic_observer_coordination'):
        sources={};human,delta=human_cells(target,sources)
        for part,score in zip(rows,scores):
            assert score['repeats']==[0] and score['complete_coverage'] and score['actual_native_objective']
            for c in score['conditions']:
                selected=[r for r in part if r['label']==c['label'] and r['noise_level']==c['noise_level']]
                assert len(selected)==36
                acc=sum(r['choice']==r['label'] for r in selected)/36
                dt=statistics.fmean(r['L_s']+.59814051609296 for r in selected if r['choice']>=0)
                assert abs(acc-c['model_accuracy'])<1e-12 and abs(dt-c['model']['DT'])<1e-12
        destination.mkdir()
        data=dict(target=b['target'],independent_reviews=[pin(review),pin(fullreview)],human=human,scores=scores,source=pin(__file__),native_repeats=1,neural_SEM_available=False,no_fit=True,accepted=False)
        (destination/'plot_data_private.json').write_text(json.dumps(data,indent=2)+'\n',encoding='utf8')
        styles=[('Reference theta0','#8a95a4','s','--'),('Full update: failed choice guards','#bf6a3a','^',':'),('Half update: R3 pending','#008f9a','s','-')]
        noises=np.array(target['noise_levels'])*100;classes=target['classes']
        for pooled in (True,False):
            fig,axes=plt.subplots(1 if pooled else 3,2,figsize=(12,4.8) if pooled else (12,10.2),squeeze=False)
            for row,label in enumerate([None] if pooled else range(3)):
                for col,endpoint in enumerate(('accuracy','DT')):
                    ax=axes[row,col];means=[];errors=[]
                    for noise in target['noise_levels']:
                        selected=[c for c in human if c['noise_level']==noise and (label is None or c['label']==label)]
                        draws=[statistics.fmean(v) for v in zip(*(c[endpoint]['person_means'] for c in selected),strict=True)]
                        means.append(statistics.fmean(c[endpoint]['mean'] for c in selected));errors.append(sem(draws))
                    factor=100 if endpoint=='accuracy' else 1
                    ax.errorbar(noises,np.array(means)*factor,yerr=np.array(errors)*factor,color='#1c2b3b',marker='o',lw=2,capsize=3,label='Human mean +/- SEM (20 people)')
                    for score,(name,color,marker,ls) in zip(scores,styles):
                        y=[]
                        for noise in target['noise_levels']:
                            chosen=[c for c in score['conditions'] if c['noise_level']==noise and (label is None or c['label']==label)]
                            y.append(statistics.fmean(c['model_accuracy'] if endpoint=='accuracy' else c['model']['DT'] for c in chosen)*factor)
                        ax.plot(noises,y,label=name,color=color,marker=marker,ls=ls,lw=1.8,ms=5)
                    if endpoint=='accuracy':ax.axhline(100/3,color='#abb3bf',ls=':',lw=1);ax.set_ylim(0,100);ax.set_ylabel('Correct responses (%)')
                    else:ax.set_ylim(0,1.0);ax.set_ylabel('Mean DT (s)')
                    ax.set_title(('Equal-class pooled' if label is None else classes[label].title())+' | '+('Choice accuracy' if endpoint=='accuracy' else 'Decision time'))
                    ax.set_xticks(noises);ax.set_xlabel('Gray-pixel noise (%)');ax.grid(alpha=.2);ax.spines[['top','right']].set_visible(False)
            handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.51,.94),ncol=2,frameon=False,fontsize=9)
            fig.suptitle('3-choice task | measured raw Wang R1 screening',fontsize=17,weight='bold',y=.995)
            fig.text(.08,.025,'540 images per setting; same seed/slots. Human bars: between-person SEM. Native R1 has no repeat SEM.\nFixed DT = neural latency + 598.14 ms. Ties/timeouts remain accuracy errors; DT uses unique decisions.\nFull update is not qualified despite lower J. Half update needs paired R3; no final fit is accepted.',fontsize=9,color='#53606d')
            fig.subplots_adjust(top=.79 if pooled else .85,bottom=.24 if pooled else .13,hspace=.43,wspace=.25)
            name='pooled' if pooled else 'by_class';fig.savefig(destination/f'K3_half_R1_{name}.png',dpi=170,facecolor='white');plt.close(fig)
        conditions=[]
        for c,r in zip(scores[2]['conditions'],scores[0]['conditions'],strict=True):
            assert (c['label'],c['noise_level'])==(r['label'],r['noise_level'])
            err=c['model_accuracy']-c['human_accuracy'];before=r['model_accuracy']-r['human_accuracy']
            conditions.append(dict(true_class=classes[c['label']],noise=c['noise_level'],human_accuracy=c['human_accuracy'],reference_accuracy=r['model_accuracy'],half_accuracy=c['model_accuracy'],half_signed_error=err,half_absolute_error=abs(err),MAE_contribution=abs(err)/15,MAE_gain=(abs(before)-abs(err))/15))
        error=scores[2]['metrics']['accuracy_mae'];lowhorse=[c for c in conditions if c['true_class']=='horse' and c['noise']<=.8]
        summary=dict(schema='half_head_R1_localized_remaining_error_v1',recorded_at=datetime.now(timezone.utc).isoformat(),independent_half_review=pin(review),source=pin(__file__),conditions=conditions,largest_remaining_cells=sorted(conditions,key=lambda c:c['half_absolute_error'],reverse=True)[:5],three_low_noise_horse_cells_fraction_of_total_accuracy_MAE=sum(c['MAE_contribution'] for c in lowhorse)/error,accuracy_MAE=error,HH_accuracy_limit=target['margins']['accuracy'],DT_MAE_s=scores[2]['metrics']['DT_mean_mae_s'],HH_DT_limit_s=target['margins']['DT'],objective_J=scores[2]['objective']['J'],guard_acceptance_unchanged=True,interpretation='In this one paired native stream, low-noise horse accuracy is too low while high-noise horse accuracy is too high. This motivates checking evidence timing/competition if the pattern survives the frozen R3 confirmation; no uniform horse boost or model change follows from this R1 diagnostic.',R1_only=True,model_selected=False,parameter_changes=0,new_fits=0,new_native_runs=0,accepted=False,files=[pin(p) for p in destination.glob('*.png')],replayed_human_mean_max_error=delta,cost=dict(process_CPU_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-start,threads=1))
        (destination/'localization.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf8')
    print(json.dumps(dict(output=str(destination),horse_low_noise_share=summary['three_low_noise_horse_cells_fraction_of_total_accuracy_MAE'],new_fits=0,accepted=False)))
if __name__=='__main__':main()
