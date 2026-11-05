"""Visualize sealed actual Ax measurements and one ownTRAIN incumbent.

Read saved aggregates only: no new model, selection, human fitting, held scoring
or native run. R1 uncertainty is unresolved; these are not final-fit figures.
"""
from pathlib import Path
import argparse,json,os,sys,time
os.environ['MPLBACKEND']='Agg'
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.research.goal32_native_objective import read,bind,bound
from tools.kaggle_parallel_vision import write_json
from vision.config import TASKS


def plot(review,output,task='3class',trial=11):
    import matplotlib.pyplot as plt
    cpu,tick=time.process_time(),time.monotonic();sealed=read(review)
    if sealed['schema']!='sealed_goal33_native_constrained_wave_review_v1':raise ValueError('Independent sealed wave review required')
    proof=bound(sealed['independent_ownTRAIN_score_review'])
    if proof['status']!='verified' or proof['held_human_outcomes_read']:raise ValueError('Verified ownTRAIN-only source required')
    selected=[r for r in proof['records'] if r['task']==task and r['trial_index']==trial]
    if len(selected)!=1 or selected[0]['status']!='valid':raise ValueError('Display only the explicitly named technically/choice-qualified point')
    score=bound(selected[0]['result']);arms={};inputs=[bind(review),sealed['independent_ownTRAIN_score_review'],selected[0]['result']]
    for arm in ('reference','candidate'):
        spec=score[arm+'_calibration'];cal=bound(spec);inputs.append(spec)
        arms[arm]=cal['calibrations']['M1' if task=='3class' else 'parametric']['training']
    a,b=arms['reference'],arms['candidate'];k=int(task[0]);classes=list(TASKS[task].classes)
    if (a['condition_groups']!=b['condition_groups'] or len(a['curves'])!=5*k
            or any((x['noise_level'],x['label'],x['human'],x['human_accuracy'])!=
                   (y['noise_level'],y['label'],y['human'],y['human_accuracy']) for x,y in zip(a['curves'],b['curves']))):
        raise ValueError('All original class/noise targets must remain aligned')
    output=Path(output)
    if output.exists():raise FileExistsError('Preserve each reviewed figure delivery')
    output.mkdir(parents=True);files=[]
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':160})
    def save(fig,name):
        for suffix in ('png','svg'):
            path=output/(name+'.'+suffix);fig.savefig(path,dpi=160,facecolor='white');files.append(bind(path))
        plt.close(fig)
    fig,axes=plt.subplots(k,4,figsize=(15,3*k+1),sharex=True,sharey='col')
    endpoints=[('accuracy','Choice accuracy (%)'),('DT','Mean decisionTimes (s)'),('RT','Mean reactionTimes (s)'),('C','Mean confidence (0-100)')]
    for label,name in enumerate(classes):
        curves={arm:sorted([r for r in d['curves'] if r['label']==label],key=lambda r:r['noise_level']) for arm,d in arms.items()}
        x=[r['noise_level']*100 for r in curves['reference']]
        for col,(key,title) in enumerate(endpoints):
            ax=axes[label,col];ref=curves['reference']
            human=[r['human_accuracy']*100 if key=='accuracy' else r['human'][key] for r in ref]
            ax.plot(x,human,'o-',color='#253449',label='Human ownTRAIN',lw=1.8,ms=4)
            for arm,color,marker,title_arm in [('reference','#8e98a6','^','Fixed circuit reference'),('candidate','#00888b','s',f'Ax trial {trial}')]:
                y=[r['model_accuracy']*100 if key=='accuracy' else r['model'][key] for r in curves[arm]]
                ax.plot(x,y,marker=marker,linestyle='--',color=color,label=title_arm,lw=1.6,ms=4)
            if key=='accuracy':ax.axhline(100/k,color='#bbc0c8',ls=':',lw=1)
            ax.grid(alpha=.17);ax.set_ylim(bottom=0)
            if key in ('accuracy','C'):ax.set_ylim(0,100)
            ax.set_title(f'{name.title()} | {title}',fontsize=10)
            ax.set_xticks(x)
            if label==k-1:ax.set_xlabel('Gray-pixel noise (%)')
    for col,key in ((1,'DT'),(2,'RT')):
        upper=max(r[side][key] for d in arms.values() for r in d['curves'] for side in ('human','model'))
        axes[0,col].set_ylim(0,upper*1.12)
    axes[0,0].legend(fontsize=8,loc='lower left')
    fig.suptitle(f'{k}-choice | source_0 ownTRAIN | {score["human_TRAIN_rows"]:,} human observations | actual native R1\n'
        'Same frozen SNN/connector; six intrinsic Wang parameters varied; matched TRAIN-only reporting maps',fontsize=13)
    fig.text(.02,.015,'Adaptive internal TRAIN comparison only. No held evaluation, R10, uncertainty bands or final-model acceptance. DT/RT/confidence conditional on unique native decisions; omissions remain choice errors.',fontsize=8)
    fig.tight_layout(rect=(0,.04,1,.92));save(fig,f'K{k}_trial{trial}_ownTRAIN_by_class')
    # Keep ties/timeouts in the response matrix, with equal class/noise weights.
    matrices={};groups=a['condition_groups']
    for title,values in [('Human ownTRAIN',a['human_response_matrix']),('Fixed circuit reference',a['native_response_matrix']),(f'Ax trial {trial}',b['native_response_matrix'])]:
        values=np.asarray(values,float)
        if values.shape!=(5*k,k+2):raise ValueError('Response matrix must include every group and omissions')
        matrices[title]=np.stack([values[[int(g[1])==label for g in groups]].mean(0) for label in range(k)])*100
    fig,axs=plt.subplots(1,3,figsize=(12,4.2))
    for ax,(title,matrix) in zip(axs,matrices.items()):
        im=ax.imshow(matrix,cmap='Blues',vmin=0,vmax=100,aspect='auto')
        ax.set(title=title,yticks=range(k),yticklabels=classes,xticks=range(k+2),xticklabels=classes+['tie','timeout'],xlabel='Response',ylabel='True image class')
        ax.tick_params(axis='x',rotation=30)
        for i in range(k):
            for j in range(k+2):ax.text(j,i,f'{matrix[i,j]:.1f}',ha='center',va='center',fontsize=9,color='white' if matrix[i,j]>55 else 'black')
    fig.suptitle('Same ownTRAIN support | response percentages averaged equally over five noise levels',fontsize=12)
    fig.tight_layout(rect=(0,.06,.93,.9));fig.colorbar(im,ax=axs.ravel().tolist(),fraction=.025,pad=.02,label='Response (%)')
    fig.text(.02,.02,'Actual R1; no held comparison or new fit. Human/model ties and omissions are retained.',fontsize=8);save(fig,'ownTRAIN_confusion')
    feedback=bound(sealed['actual_Ax_feedback']);history_data={}
    fig,axs=plt.subplots(1,2,figsize=(12,4.8))
    for ax,(task_name,item) in zip(axs,feedback['tasks'].items()):
        state=bound(item['state']);inputs.append(item['state']);rows=state['records'];history_data[task_name]=rows
        for i,row in enumerate(rows):
            if row['objective'] is None:
                ax.annotate('no J',(i,.93),xycoords=('data','axes fraction'),ha='center',fontsize=8,color='#777777',
                    bbox=dict(facecolor='white',edgecolor='#cccccc',boxstyle='round,pad=.2'))
            else:ax.scatter(i,row['objective'],color='#00888b' if row['status']=='valid' else '#b64b43',marker='o' if row['status']=='valid' else 'x',s=55)
        center=next(r for r in rows if r['unit_point']==[.5]*6);ax.axhline(center['objective'],ls='--',color='#8e98a6',label='Actual reference J')
        ax.set(xticks=range(len(rows)),xticklabels=[r['trial_index'] for r in rows],xlabel='Actual Ax trial index',ylabel='TRAIN joint discrepancy J (lower is better)',title=f'{task_name}: {len(rows)} actual tested points',ylim=(0,max(r['objective'] or 0 for r in rows)*1.25))
        ax.scatter([],[],color='#00888b',label='All five choice guards pass');ax.scatter([],[],color='#b64b43',marker='x',label='Measured J, choice guard fails');ax.legend(fontsize=8);ax.grid(alpha=.15)
    fig.suptitle('Actual native measurements returned to Ax | failed native controls have no invented J',fontsize=12)
    fig.tight_layout(rect=(0,.07,1,.92));fig.text(.02,.02,'Source_0 ownTRAIN only. Missing trials 6-8 were never submitted. Unknown R1 uncertainty is not zero; no statistical significance or final acceptance claimed.',fontsize=8)
    save(fig,'actual_search_progress')
    # J<1 must not hide choice endpoints above their individual HH margins or
    # a simpler no-image control with better time/confidence errors.
    metrics=[('choice_jsd','choice_jsd','Choice JSD'),('accuracy_mae','accuracy','Accuracy error'),
        ('DT_mean_mae_s','DT','Mean DT error'),('RT_mean_mae_s','RT','Mean RT error'),('C_mean_mae','C','Mean confidence error')]
    raw={'Fixed circuit reference':score['matched_reference_objective']['raw'],
         f'Ax trial {trial}':score['objective_details']['raw'],'TRAIN noise-only control':score['noimage']['raw']}
    fig,ax=plt.subplots(figsize=(11,5));x=np.arange(len(metrics));width=.24
    for index,(title,values) in enumerate(raw.items()):
        ratios=[values[name]/score['original_TRAIN_margins'][margin] for name,margin,_ in metrics]
        bars=ax.bar(x+(index-1)*width,ratios,width,label=title,color=['#8e98a6','#00888b','#bc945a'][index])
        ax.bar_label(bars,fmt='%.2f',fontsize=8,padding=3)
    ax.axhline(1,color='#a74540',ls='--',label='Original TRAIN human-human margin')
    ax.set(xticks=x,xticklabels=[label for _,_,label in metrics],ylabel='Error / original human-human margin',ylim=(0,3.8))
    ax.grid(axis='y',alpha=.15);ax.legend(fontsize=8);ax.set_axisbelow(True)
    ax.set_title('Remaining fit problems: joint J improvement does not establish all-endpoint acceptance')
    fig.text(.02,.025,'OwnTRAIN only; ratio <1 is necessary, not sufficient. No-image time/confidence control remains stronger. Actual native R1; no final-model promotion.',fontsize=8)
    fig.tight_layout(rect=(0,.07,1,1));save(fig,'remaining_endpoint_errors')
    aggregate=output/'aggregates.json';write_json(aggregate,dict(curves=arms,matrices={n:v.tolist() for n,v in matrices.items()},
        search=[dict(task=t,points=[{n:r.get(n) for n in ('trial_index','status','objective','constraints')} for r in rows]) for t,rows in history_data.items()],
        raw_endpoint_errors=raw,original_TRAIN_human_human_margins=score['original_TRAIN_margins']))
    files.append(bind(aggregate))
    result=dict(schema='sealed_actual_goal33_ownTRAIN_progress_figures_v1',inputs=inputs,files=files,
        source=bind(__file__),new_fits=0,new_native_paths=0,held_human_outcomes_read=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
        protected_best_replaced=False,human_fit_accepted=False,goal_complete=False)
    write_json(output/'manifest.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--review',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--task',choices=('3class','4class'),default='3class')
    p.add_argument('--trial',type=int,default=11);a=p.parse_args();v=plot(a.review,a.output,a.task,a.trial)
    print(json.dumps(dict(figures=len(v['files']),new_fits=0)))
