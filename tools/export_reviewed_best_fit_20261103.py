"""Retrospective display of comparable reviewed fits, never model selection."""
from pathlib import Path
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from tools.export_current_best_human_fit import read,digest,arm,joint,points


def export(root,output):
    root,output=Path(root).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve previous displays')
    oldnames=['current_full_comparison_01','current_reference_R10_comparison_01',
        'shared_variability_adaptive_comparison_01','input_compression_comparison_01','lower_readout_comparison_01']
    reports={n:read(root/n/'comparison.json') for n in oldnames};reference=reports[oldnames[1]]
    seal=read(ROOT/'research/MEAN_CONFIDENCE_TRANSFER_HUMAN_REVIEW_20261102.json')
    if digest(Path(seal['comparison']['path']))!=seal['comparison']['sha256'] or seal['status']!='verified_partial_confidence_gain_not_accepted_human_fit':
        raise ValueError('Reviewed current confidence comparison required')
    latest=read(Path(seal['comparison']['path']));bank={t:{} for t in ('3class','4class')};ranking=[]
    for task in bank:
        candidates={n:arm(r,task) for n,r in reports.items()}
        candidates.update({f'current_confidence_{a}':latest['results'][task]['source'][a]['selected'] for a in ('reference','pipeline')})
        baseline=arm(reference,task)
        for name,result in candidates.items():
            if not result['all_required_folds_valid'] or not result['all_observed_groups_predicted'] or len(result['folds'])!=5:
                raise ValueError('All original valid source folds and endpoint conditions required')
            for endpoint in ('accuracy','DT','RT','C'):
                np.testing.assert_allclose(points(result,'human',endpoint)[1],points(baseline,'human',endpoint)[1],rtol=0,atol=1e-12)
            for f,b in zip(result['folds'],baseline['folds']):
                if (f['fold'],f['validation_rows'])!=(b['fold'],b['validation_rows']):raise ValueError('Original held-source coverage differs')
                for key in ('choice_jsd','accuracy_mae','DT_mean_mae_s','RT_mean_mae_s','C_mean_mae'):
                    if not np.isclose(f['metrics'][key]/f['ratios'][key],b['metrics'][key]/b['ratios'][key],rtol=1e-10,atol=1e-12):
                        raise ValueError('Original TRAIN human-human margin changed')
            bank[task][name]=result;ranking.append(dict(task=task,pipeline=name,descriptive_original_normalized_joint_error=joint(result)))
    selections={t:min([r for r in ranking if r['task']==t],key=lambda r:r['descriptive_original_normalized_joint_error'])['pipeline'] for t in bank}
    output.mkdir();import matplotlib
    matplotlib.use('Agg');import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
    human,model,grey='#202b3b','#087f8c','#a5aab4';fig,axes=plt.subplots(2,4,figsize=(15.5,7.4))
    fig.subplots_adjust(left=.07,right=.985,top=.81,bottom=.22,wspace=.30,hspace=.49)
    keys=('accuracy','DT','RT','C');titles=('Psychometric: choice accuracy','Mean decisionTimes','Mean reactionTimes','Mean confidence')
    labels=('Correct responses (%)','Reported time (s)','Reported time (s)','Confidence (0–100)')
    maximum={k:max(float(np.max(points(bank[t][selections[t]],side,k)[1])) for t in bank for side in ('human','model')) for k in ('DT','RT')}
    selected={}
    for row,task in enumerate(bank):
        result=bank[task][selections[task]];base=arm(reference,task)
        for col,key in enumerate(keys):
            ax=axes[row,col];x,h=points(result,'human',key);_,m=points(result,'model',key);scale=100 if key=='accuracy' else 1
            ax.plot(x,h*scale,'o-',color=human,lw=2,ms=5);ax.plot(x,m*scale,'s-',color=model,lw=1.8,ms=5)
            if selections[task]!='current_reference_R10_comparison_01':
                ax.plot(x,points(base,'model',key)[1]*scale,'^--',color=grey,lw=1.1,ms=4,zorder=0)
            limit=(0,100) if key in ('accuracy','C') else (0,np.ceil(maximum[key]*1.13*10)/10)
            ax.set(title=titles[col],xlabel='Gray-pixel noise (%)',ylabel=labels[col],xticks=x,ylim=limit);ax.grid(alpha=.16)
            if key=='accuracy':ax.axhline(100/int(task[0]),color=grey,ls=':',lw=1)
        axes[row,0].text(-.26,.5,task[0]+' CHOICES',rotation=90,va='center',ha='center',weight='bold',transform=axes[row,0].transAxes,color=model,fontsize=12)
        selected[task]=dict(pipeline=selections[task],metrics=result['metrics']['weighted'],acceptance=result['separate_acceptance'],
            descriptive_original_normalized_joint_error=joint(result),
            human_pooled_accuracy=float(np.trace(np.asarray(result['oof']['human_confusion'])[:,:int(task[0])])/int(task[0])),
            model_pooled_accuracy=float(np.trace(np.asarray(result['oof']['model_confusion'])[:,:int(task[0])])/int(task[0])))
    fig.suptitle('Closest reviewed fits so far | human vs full SNN → Wang',fontsize=17,y=.97)
    fig.text(.5,.922,'20 participants/task · all 540 / 720 noisy stimuli · five original source-held folds',ha='center',fontsize=11)
    fig.legend([Line2D([],[],color=human,marker='o'),Line2D([],[],color=model,marker='s'),Line2D([],[],color=grey,marker='^',ls='--')],
        ['Human','Lowest existing joint error (display only)','Earlier fixed R10 reference'],loc='upper center',bbox_to_anchor=(.5,.898),ncol=3,frameon=False)
    notes=['K3: human-TRAIN connector + TRAIN-selected contrast + matched confidence/time observer; fold-specific heads, native R1.',
        'K4: earlier frozen connected reference with actual native R10; stronger overall choice fit despite worse confidence error.',
        'Times/confidence are TRAIN-calibrated reports conditional on actual unique choices; omissions retained in choice errors.',
        'Same-cohort adaptive internal comparison; no independent population test or uncertainty bands. Neither task passes all endpoints.',
        'Retrospective display ranking among seven comparable reviewed pipelines/task; no new fit, parameter choice or final-model selection.']
    for i,line in enumerate(notes):fig.text(.07,.115-i*.023,line,fontsize=8.5,color='#485563')
    for ext in ('png','svg'):fig.savefig(output/('closest_reviewed_fit.'+ext),dpi=180,facecolor='white')
    plt.close(fig);fig,axes=plt.subplots(2,2,figsize=(11.6,8.2));fig.subplots_adjust(left=.10,right=.86,top=.87,bottom=.23,hspace=.70,wspace=.32)
    for row,task in enumerate(bank):
        result=bank[task][selections[task]];k=int(task[0]);classes=reference['tasks'][task]['classes'];names=classes+['Tie','No choice']
        for col,side in enumerate(('human','model')):
            ax=axes[row,col];matrix=np.asarray(result['oof'][side+'_confusion'])*100
            np.testing.assert_allclose(matrix.sum(axis=1),100,rtol=0,atol=1e-8)
            im=ax.imshow(matrix,vmin=0,vmax=100,cmap='Blues',aspect='auto')
            for y in range(k):
                for x in range(k+2):ax.text(x,y,f'{matrix[y,x]:.1f}',ha='center',va='center',color='white' if matrix[y,x]>55 else human,fontsize=10)
            ax.set(title=f'{k} choices · '+('Human' if side=='human' else 'Displayed connected model'),xticks=range(k+2),xticklabels=names,
                yticks=range(k),yticklabels=classes,xlabel='Response',ylabel='True class');ax.tick_params(axis='x',rotation=30)
    fig.colorbar(im,cax=fig.add_axes([.89,.25,.02,.49]),label='Row percentage (%)')
    fig.suptitle('Class response patterns | same source-held predictions',fontsize=16,y=.965)
    fig.text(.1,.08,'K3: current confidence pipeline / R1. K4: fixed connected reference / R10. Ties and omissions are not filled.',fontsize=9)
    fig.text(.1,.043,'Descriptive comparison of existing internal results; not a newly selected final identity or an accepted joint human fit.',fontsize=9)
    for ext in ('png','svg'):fig.savefig(output/('closest_reviewed_confusion.'+ext),dpi=180,facecolor='white')
    plt.close(fig)
    record=dict(schema='reviewed_retrospective_best_fit_display_v1',selected=selected,ranking=ranking,
        inputs={n:dict(path=str(root/n/'comparison.json'),sha256=digest(root/n/'comparison.json')) for n in oldnames},
        latest_confidence_seal=dict(path=str(ROOT/'research/MEAN_CONFIDENCE_TRANSFER_HUMAN_REVIEW_20261102.json'),sha256=digest(ROOT/'research/MEAN_CONFIDENCE_TRANSFER_HUMAN_REVIEW_20261102.json')),
        common_original_human_targets_folds_margins_verified=True,retrospective_display_only=True,new_model_selection=False,new_fits=0,new_native_paths=0,
        human_fit_accepted=False,goal_complete=False,source_sha256=digest(Path(__file__)),
        files={p.name:dict(bytes=p.stat().st_size,sha256=digest(p)) for p in output.iterdir()})
    (output/'manifest.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');return record


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    r=export(a.root,a.output);print(json.dumps(r['selected']))
