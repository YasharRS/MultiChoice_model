"""Reconstruct every confidence selection/score without optimizer reruns."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,write,sha,fingerprint,NOISES
from behavioral.pilot.observation import make_target,make_native,moments
from behavioral.research import fast_observation,timed_confidence
from behavioral.research.calibration import fit_histogram
from behavioral.research.study import folds
from tools.fit_timed_confidence_humans import load_parent,pick
from tools.fit_sustained_readout_humans import partition
from tools.fit_coupling_humans import mean_scores,METRICS
from tools.review_coupling_humans import require,same_scores,source_predictions,curves,pattern_report


def check_calibration(target,native,calibration,kind,base):
    require(calibration['status'] in timed_confidence.VALID,'Failed confidence calibration has no valid score')
    require(calibration['confidence']['kind']==kind,'Confidence family identity changed')
    theta=np.asarray(calibration['theta'])
    require(np.array_equal(theta[:4],np.asarray(base)[:4]),'Confidence calibration changed report-time parameters')
    require(calibration['identifiability']==timed_confidence.identifiability(native),'Native feature rank changed')
    if kind=='histogram':
        require(calibration['status']=='valid_deterministic_mapping' and calibration['confidence']==fit_histogram(target,native),
            'Histogram mapping differs from TRAIN only')
    else:
        if kind=='gap_time':require(calibration['identifiability']['eligible'],'An unidentifiable time coefficient was accepted')
        accepted=[a for a in calibration['attempts'] if a['accepted']]
        require(bool(accepted),'No converged confidence attempt')
        require(all(a['status']=='converged' and a['diagnostic_objective']<=a['start_objective']+1e-10 for a in accepted),'A regressing/nonconverged confidence fit was accepted')
        best=min(accepted,key=lambda a:a['diagnostic_objective'])
        require(best['theta']==calibration['theta'],'Confidence parameters differ from the best accepted fit')
        measured=timed_confidence.score(target,native,calibration)
        require(abs(measured['confidence_quantile']-best['diagnostic_objective'])<1e-9,'Optimizer confidence objective changed')
        initial=dict(theta=np.r_[base,0.].tolist(),confidence=calibration['confidence'])
        parent=timed_confidence.score(target,native,initial)['confidence_quantile']
        require(abs(parent-calibration['parent_confidence_objective'])<1e-9 and measured['confidence_quantile']<=parent+1e-10,'Confidence fit regresses from its TRAIN initialization')
    measured=timed_confidence.score(target,native,calibration);same_scores(measured,calibration['training'])


def check_selection(selection,training,native,k,grouping):
    require(selection['training_rows_sha256']==fingerprint(training) and selection['native_training_sha256']==fingerprint(native),'Inner TRAIN identities changed')
    mapping=folds(training,grouping,n=3);require(mapping==selection['inner_folds'],'Inner fold mapping changed')
    require(len(selection['candidates'])==3 and {r['kind'] for r in selection['candidates']}==set(timed_confidence.KINDS),'Confidence candidate family omitted or duplicated')
    checks=0
    for candidate in selection['candidates']:
        scores=[];kind=candidate['kind']
        require(len(candidate['folds'])==3 and {r['fold'] for r in candidate['folds']}=={0,1,2},'Three inner folds required')
        for part in candidate['folds']:
            f=part['fold'];train,nf=partition(training,native,grouping,mapping,f,False);held,nv=partition(training,native,grouping,mapping,f,True)
            target=make_target(train,k);validation=make_target(held,k,target.norms);n=make_native(nf,k);base=moments(target,n)
            if part['status'] not in timed_confidence.VALID:
                require('validation' not in part,'Invalid confidence fit retained a validation score')
                if part['status']=='ineligible_nonidentifiable_time':require(kind=='gap_time' and not timed_confidence.identifiability(n)['eligible'],'Incorrect constant-time exclusion')
                continue
            check_calibration(target,n,part['calibration'],kind,base)
            score=timed_confidence.score(validation,make_native(nv,k),part['calibration']);same_scores(score,part['validation']);scores.append(score);checks+=1
        if candidate['status']=='valid':require(len(scores)==3,'A selected confidence family has incomplete folds');same_scores(mean_scores(scores),candidate['aggregate'])
        else:require('aggregate' not in candidate,'Failed confidence family has a valid aggregate')
    require(pick(selection['candidates'],timed_confidence.KINDS)['kind']==selection['selected_kind'],'Extended family selection changed')
    require(pick(selection['candidates'],('parametric','histogram'))['kind']==selection['gap_refit_kind'],'Gap-only family selection changed')
    return checks


def predictions(rows,k,calibration,fold,view):
    n=make_native(rows,k);values=timed_confidence.predict(calibration['theta'],n,calibration['confidence'])
    values['DT']=np.exp(values['DT']);values['RT']=np.exp(values['RT']);lookup={int(i):j for j,i in enumerate(n.valid_indices)};result=[]
    require(np.all(values['RT']>=values['DT']) and np.all(values['DT']>0) and np.all((values['C']>=0)&(values['C']<=100)),'Invalid report time/confidence')
    for i,r in enumerate(rows):
        j=lookup.get(i);result.append(dict(source_id=r['source_id'],noise_level=r['noise_level'],label=r['label'],choice=r['choice'],
            correct=r['choice']==r['label'],tie=r['tie'],timeout=r['timeout'],fold=fold,repeat=r['repeat'],slot=r['slot'],
            physical_native_path=r['physical_native_path'],view=view['id'],physical_candidate=view['physical_candidate'],
            **{key:None if j is None else float(value[j].mean()) for key,value in values.items()}))
    return result


def figures(summary,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors=dict(reference='#c35735',gap_refit='#8b69ae',selected='#258c74');x=np.array(NOISES)*100
    fig,axes=plt.subplots(1,2,figsize=(11,4.4),layout='constrained')
    human=[next(r for r in summary['curves']['selected'] if r['noise_level']==n and r['correct'] is None)['human']['C'] for n in NOISES]
    axes[0].plot(x,human,'o-',color='#1976a3',label='Human')
    for name in colors:
        y=[next(r for r in summary['curves'][name] if r['noise_level']==n and r['correct'] is None)['model']['C'] for n in NOISES]
        axes[0].plot(x,y,'s--',color=colors[name],label={'reference':'Saved gap model','gap_refit':'Gap-only refit','selected':'TRAIN-selected gap / gap+time'}[name])
        a=summary['aggregate'][name];axes[1].bar(list(colors).index(name),a['confidence_quantile'],color=colors[name])
    axes[0].set(xlabel='Gray-pixel noise (%)',ylabel='Mean confidence (0-100)',xticks=x,ylim=(0,100),title='Source-held-out confidence');axes[0].legend(fontsize=8);axes[0].grid(alpha=.15)
    axes[1].set(xticks=range(3),xticklabels=['Saved gap','Gap refit','TRAIN-selected'],ylabel='Confidence quantile error',title='All10 source/subject outer folds');axes[1].grid(axis='y',alpha=.15)
    fig.suptitle(summary['task']+' | confidence calibration only; neural choices and report times fixed',fontsize=13)
    fig.supxlabel('Same20humans on a previously developed subset. H1 uses neural latency, not a human trial\'s RT/DT.\nFamily selection uses outer TRAIN only. Parent readout may vary by fold; no independent final validation or uncertainty band.',fontsize=8)
    for ext in ('png','svg'):fig.savefig(output/('confidence_comparison.'+ext),dpi=180)
    plt.close(fig)


def review(fit,output):
    fit,output=map(lambda p:Path(p).resolve(),(fit,output))
    if output.exists():raise FileExistsError('Preserve every confidence review')
    result=read(fit/'result.json');b=result['binding']
    require(result['schema']=='nested_fixed_neural_timed_confidence_fit_v1' and result['status']=='complete','Complete nested confidence fit required')
    for key,path in [('parent_fit_sha256',Path(b['parent_fit'])/'result.json'),('parent_review_sha256',b['parent_review']),
        ('extension_protocol_sha256',b['extension_protocol']),('cohort_sha256',Path(b['human_root'])/'cohort.json'),('trials_sha256',Path(b['human_root'])/'trials.csv'),
        ('code_sha256',ROOT/'tools/fit_timed_confidence_humans.py'),('confidence_module_sha256',ROOT/'behavioral/research/timed_confidence.py'),
        ('scoring_sha256',ROOT/'behavioral/research/fast_observation.py'),('observation_sha256',ROOT/'behavioral/pilot/observation.py'),('histogram_sha256',ROOT/'behavioral/research/calibration.py')]:
        require(sha(path)==b[key],'Bound confidence source changed: '+key)
    m,views,human,native,parents,coverage=load_parent(b['parent_fit'],b['parent_review'],b['human_root']);k=int(m['task'][0])
    require(b['coverage']==coverage and b['folds']=={g:folds(human,g) for g in ('source','subject')},'Coverage or outer groups changed')
    require(len(result['folds'])==10 and {(r['grouping'],r['fold']) for r in result['folds']}=={(g,f) for g in ('source','subject') for f in range(5)},'Ten unique outer folds required')
    predicted={name:[] for name in ('reference','gap_refit','selected')};scores={name:[] for name in predicted};checks=0;selections=[]
    for r in result['folds']:
        grouping,fold,v=r['grouping'],r['fold'],r['view'];parent=next(p for p in parents if p['grouping']==grouping and p['fold']==fold)
        require(parent==r['parent'] and parent['view']==v and r['view_spec']==views[v],'Locked parent physical/readout changed')
        groups=b['folds'][grouping];train,nf=partition(human,native[v],grouping,groups,fold,False);held,nv=partition(human,native[v],grouping,groups,fold,True)
        require(fingerprint(train)==r['training_rows_sha256'] and fingerprint(held)==r['heldout_rows_sha256'],'Outer human identities changed')
        folder=fit/f'{grouping}_{fold}';require(sha(folder/'selection.json')==r['selection_sha256'],'Confidence selection changed')
        selection=read(folder/'selection.json');checks+=check_selection(selection,train,nf,k,grouping)
        target=make_target(train,k);validation=make_target(held,k,target.norms);n=make_native(nf,k);test=make_native(nv,k)
        original=fast_observation.score(validation,test,parent['calibration']);same_scores(original,parent['validation']);scores['reference'].append(original)
        if grouping=='source':predicted['reference'].extend(source_predictions(nv,k,parent['calibration'],fold,views[v]))
        for name,key in [('gap_refit','gap_refit_kind'),('selected','selected_kind')]:
            part=r['models'][name];kind=selection[key];require(part['confidence']==kind,'Outer confidence model differs from TRAIN selection')
            check_calibration(target,n,part['calibration'],kind,parent['calibration']['theta'])
            score=timed_confidence.score(validation,test,part['calibration']);same_scores(score,part['validation']);scores[name].append(score)
            require(all(abs(score[q]-original[q])<1e-9 for q in ('choice_jsd','DT_quantile','RT_quantile','time_quantile')),'Confidence fitting changed choice or time scores')
            if grouping=='source':predicted[name].extend(predictions(nv,k,part['calibration'],fold,views[v]))
        selections.append(dict(grouping=grouping,fold=fold,selected=selection['selected_kind'],gap_refit=selection['gap_refit_kind']))
    aggregate={name:mean_scores(s) for name,s in scores.items()}
    for name in aggregate:same_scores(aggregate[name],result['aggregate'][name])
    for name,rows in predicted.items():
        require(len(rows)==len(native[0]),'Source-held-out native coverage differs')
        for reference,row in zip(predicted['reference'],rows):
            require(all(reference[key]==row[key] for key in ('source_id','noise_level','label','choice','tie','timeout','physical_native_path')),'Confidence refit changed a neural path or response')
            for key in ('DT','RT'):
                require((reference[key] is None and row[key] is None) or reference[key] is not None and row[key] is not None and abs(reference[key]-row[key])<1e-12,'Confidence refit changed an individual report time')
    patterns,matrices=pattern_report(human,predicted,k);output.mkdir(parents=True)
    for name,rows in predicted.items():write(output/(name+'_heldout_predictions.json'),rows)
    summary=dict(schema='verified_nested_timed_confidence_review_v1',status='verified',task=m['task'],coverage=coverage,
        aggregate=aggregate,heldout_patterns=patterns,confusion_counts=matrices,curves=curves(human,predicted),selections=selections,
        inner_scores_reconstructed=checks,outer_scores_reconstructed=30,fit=str(fit),fit_sha256=sha(fit/'result.json'),
        choices_and_time_reports_unchanged=True,new_neural_trials=0,new_optimizer_fits=0,formal_human_fit_acceptance=False,
        interpretation='Confidence-only nested comparison conditional on the previous outer-TRAIN parent input/readout. Not an independent end-to-end test.',goal_complete=False,
        review_code_sha256=sha(__file__))
    figures(summary,output);write(output/'comparison.json',summary);return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('fit','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    from tools.cpu_fit_slots import reserve
    with reserve(ROOT.parent/'work/cpu_fit_slots',timeout=600):r=review(a.fit,a.output)
    print(json.dumps({key:r[key] for key in ('status','task','aggregate')}))
