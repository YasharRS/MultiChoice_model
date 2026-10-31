"""Independently reconstruct nested readout interaction on fixed R10 activity."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,write,sha,fingerprint,NOISES
from behavioral.pilot.observation import make_target,make_native
from behavioral.research import fast_observation
from tools.fit_subset_sustained_humans import load_bank
from tools.fit_sustained_readout_humans import partition
from tools.fit_coupling_humans import mean_scores,METRICS
from tools.review_coupling_humans import require,same_scores,check_calibration,check_selection,source_predictions,curves,pattern_report
from tools.plot_current_human_fit import CLASSES


def figures(summary,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    colors=dict(human='#1976a3',reference='#c35735',selected='#329071');x=np.array(NOISES)*100
    fig,axes=plt.subplots(2,2,figsize=(11,7.5),layout='constrained')
    for ax,key in zip(axes.flat,('accuracy','DT','RT','C')):
        for name in ('human','reference','selected'):
            entries=summary['curves']['selected' if name=='human' else name]
            y=[next(r for r in entries if r['noise_level']==n and r['correct'] is None)['human' if name=='human' else 'model'][key] for n in NOISES]
            ax.plot(x,y,'o-' if name=='human' else 's--',color=colors[name],lw=2,label={'human':'Human','reference':'Same connector: legacy gate','selected':'Same connector: sustained'}[name])
        ax.set(title=key,xticks=x,xlabel='Gray-pixel noise (%)',ylabel={'accuracy':'Accuracy (fraction)','DT':'Reported / predicted DT (s)','RT':'Reported / predicted RT (s)','C':'Confidence (0-100)'}[key])
        ax.set_ylim(0,1 if key=='accuracy' else 100 if key=='C' else None);ax.grid(alpha=.16)
    axes[0,0].legend(fontsize=8);fig.suptitle('3 choices | same frozen connector + full Wang paths | R10 readout comparison',fontsize=13)
    fig.supxlabel('Same150noisy images,20humans,10actual neural repetitions/image. Nested source-held-out observer predictions.\n'
        'Rule/confidence family may vary by outer fold. Previously developed images; no independent final test. Uncertainty not shown.',fontsize=8)
    for ext in ('png','svg'):fig.savefig(output/('human_comparison.'+ext),dpi=180)
    plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,4.3),layout='constrained');labels=list(CLASSES['3class'])+['Tie','None']
    for ax,name in zip(axes,('human','reference','selected')):
        matrix=np.array(summary['confusion_counts'][name]);p=100*matrix/matrix.sum(1,keepdims=True)
        im=ax.imshow(p,cmap='Blues',vmin=0,vmax=100)
        for i in range(3):
            for j in range(5):ax.text(j,i,f'{p[i,j]:.1f}',ha='center',va='center',color='white' if p[i,j]>50 else '#17354a',fontsize=9)
        ax.set(xticks=range(5),xticklabels=labels,yticks=range(3),yticklabels=CLASSES['3class'],xlabel='Response',ylabel='True class',title={'human':'Human','reference':'Legacy gate','selected':'Sustained'}[name])
    fig.colorbar(im,ax=axes,label='Row percentage (%)',shrink=.7);fig.suptitle('Same R10 neural paths; ties/timeouts stay in denominators')
    for ext in ('png','svg'):fig.savefig(output/('confusion.'+ext),dpi=180)
    plt.close(fig)


def review(fit,output):
    fit,output=map(lambda p:Path(p).resolve(),(fit,output))
    if output.exists():raise FileExistsError('Keep every independent readout review')
    result=read(fit/'result.json');b=result['binding'];human_root=Path(b['human_root'])
    require(result['schema']=='nested_subset_R10_dwell_fit_v1' and result['status']=='complete','Complete nested repeated readout fit required')
    for key,path in [('code_sha256',ROOT/'tools/fit_subset_sustained_humans.py'),('bank_sha256',b['bank']),
        ('baseline_review_sha256',b['baseline_review']),('selection_sha256',ROOT/'tools/fit_coupling_humans.py'),
        ('loader_sha256',ROOT/'tools/build_subset_sustained_bank.py'),('observation_sha256',ROOT/'behavioral/pilot/observation.py'),
        ('scoring_sha256',ROOT/'behavioral/research/fast_observation.py'),('calibration_sha256',ROOT/'behavioral/research/calibration.py'),
        ('cohort_sha256',human_root/'cohort.json'),('trials_sha256',human_root/'trials.csv')]:
        require(b[key]==sha(path),'Bound source changed: '+key)
    m,views,human,native,controls,baseline,coverage=load_bank(b['bank'],b['baseline_review'],human_root);k=3
    eligible=[r['index'] for r in controls if r['dwell_ms']>0 and r['controls_eligible']]
    require(eligible==b['eligible_views'] and controls[0]['controls_eligible'],'Technical eligibility changed')
    require(coverage==b['coverage'],'Sampling scope changed')
    require(len(result['folds'])==10 and {(r['grouping'],r['fold']) for r in result['folds']}=={(g,f) for g in ('source','subject') for f in range(5)},'Ten unique outer folds required')
    predictions={name:[] for name in ('reference','selected')};scores={name:[] for name in predictions};checks=0;selections=[]
    for record in result['folds']:
        grouping,fold=record['grouping'],record['fold'];groups=b['folds'][grouping];folder=fit/f'{grouping}_{fold}'
        train,_=partition(human,[],grouping,groups,fold,False);held,_=partition(human,[],grouping,groups,fold,True)
        require(record['training_rows_sha256']==fingerprint(train) and record['heldout_rows_sha256']==fingerprint(held),'Outer observations changed')
        require(sha(folder/'selection.json')==record['selection_sha256'],'Inner selection changed')
        selection=read(folder/'selection.json');training={v:partition(human,native[v],grouping,groups,fold,False)[1] for v in eligible}
        checks+=check_selection(folder,selection,train,training,views,grouping,k)
        v=selection['selected_view'];kind=selection['selected_confidence']
        require((v,kind)==(record['selected_view'],record['selected_confidence']),'Outer rule differs from inner selection')
        prior=next(r for r in baseline['folds'] if r['grouping']==grouping and r['fold']==fold)['models']['candidate']
        require(prior==record['reference'],'Preserved baseline comparator changed')
        target=make_target(train,k);validation=make_target(held,k,target.norms)
        for name,index,calibration,confidence,cached in [('reference',0,prior['calibration'],prior['confidence'],prior['validation']),
                ('selected',v,record['calibration'],kind,record['validation'])]:
            _,nf=partition(human,native[index],grouping,groups,fold,False);_,nv=partition(human,native[index],grouping,groups,fold,True)
            check_calibration(target,make_native(nf,k),calibration,confidence)
            score=fast_observation.score(validation,make_native(nv,k),calibration);same_scores(score,cached);scores[name].append(score)
            if grouping=='source':predictions[name].extend(source_predictions(nv,k,calibration,fold,views[index]))
        selections.append(dict(grouping=grouping,fold=fold,id=selection['selected_id']))
    for name,rows in predictions.items():
        require(len(rows)==1500 and len({(r['source_id'],r['noise_level'],r['repeat']) for r in rows})==1500,'Repeated source-held-out prediction coverage differs')
    aggregate={name:mean_scores(values) for name,values in scores.items()}
    for name in aggregate:same_scores(aggregate[name],result['aggregate'][name])
    patterns,matrices=pattern_report(human,predictions,k);output.mkdir(parents=True)
    for name,rows in predictions.items():write(output/(name+'_heldout_predictions.json'),rows)
    summary=dict(schema='verified_subset_R10_dwell_human_review_v1',status='verified',task=m['task'],coverage=coverage,
        aggregate=aggregate,selected_minus_reference=result['selected_minus_reference'],heldout_patterns=patterns,
        confusion_counts=matrices,curves=curves(human,predictions),selections=selections,
        fit=str(fit),fit_sha256=sha(fit/'result.json'),inner_scores_reconstructed=checks,outer_scores_reconstructed=20,
        baseline_calibrations_replayed=True,new_neural_trials=0,new_optimized_calibrations=0,
        full_human_fit_acceptance=False,goal_complete=False,formal_human_fit_acceptance=False,
        interpretation='Same frozen physical pipeline and R10 paths; nested readout/observer validation on previously developed images, not independent final validation.',
        review_code_sha256=sha(__file__))
    figures(summary,output);summary['figures']={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in output.iterdir() if p.suffix in ('.png','.svg')}
    write(output/'comparison.json',summary);return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('fit','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    from tools.cpu_fit_slots import reserve
    with reserve(ROOT.parent/'work/cpu_fit_slots',timeout=600):r=review(a.fit,a.output)
    print(json.dumps({key:r[key] for key in ('status','task','aggregate','heldout_patterns')}))
