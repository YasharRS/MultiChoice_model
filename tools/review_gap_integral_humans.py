"""Independently replay the extended causal gap-integral nested comparison.

The unchanged historical reference, all original496 policies and all384 new
policies are regenerated from verified native spikes. No optimization or
neural simulation occurs here. The seven-parameter report model is unchanged.
Conditional R1 pilot scores do not establish full human-fit acceptance.
Preserved parent review_frozen_case_humans.py SHA256
5db7c298ecf2f09cc86b9e74c7cd114bda57cce3533707ef89e47a4f281475f1.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,write,sha,fingerprint,NOISES
from behavioral.pilot.observation import make_target,make_native,BOUNDS
from behavioral.pilot.comparison import fit_null,null_loss
from behavioral.research import fast_observation
from behavioral.research.calibration import fit_histogram
from behavioral.research.study import folds
from behavioral.research.selected_report import prediction_arrays,rank_relation
from tools.fit_sustained_readout_humans import partition
from tools.fit_gap_integral_humans import load_bank,slim,mean_scores,physical_shortlist,best_record,METRICS,CONFIDENCE
from tools.plot_current_human_fit import confusion,image_values,CLASSES
from tools.background_constraints import eligible_views


def require(condition,message):
    if not condition:raise ValueError(message)


def same_scores(a,b):
    require(all(abs(a[key]-b[key])<=1e-9 for key in METRICS),'Saved observation summaries do not reproduce')


def check_calibration(target,native,calibration,kind):
    require(calibration['status']=='converged','Nonconverged calibrations have no valid score')
    accepted=[a for a in calibration['attempts'] if a.get('accepted')]
    require(bool(accepted),'No accepted calibration attempt')
    for a in accepted:
        require(a['status']=='converged' and a['diagnostic_objective']<=a['start_objective']+1e-10,'A regressing/nonconverged fit was accepted')
        theta=np.asarray(a['theta'],dtype=float)
        require(theta.shape==(len(BOUNDS),) and np.isfinite(theta).all() and
                np.all(theta>=BOUNDS[:,0]-1e-12) and np.all(theta<=BOUNDS[:,1]+1e-12),
                'Accepted observation parameters violate the registered bounds')
    best=min(accepted,key=lambda a:a['diagnostic_objective'])
    require(best['theta']==calibration['theta'],'Selected calibration is not the best accepted attempt')
    require(calibration['confidence']==(fit_histogram(target,native) if kind=='histogram' else dict(kind='parametric')),
        'Confidence calibration differs from TRAIN-only fitting')
    score=fast_observation.score(target,native,calibration);same_scores(score,calibration['training'])
    require(abs(score['total']-best['diagnostic_objective'])<=1e-9,'Training objective changed')


def check_selection(folder,selection,training,native,views,grouping,k):
    require(selection['training_rows_sha256']==fingerprint(training),'Selection TRAIN observations differ')
    mapping=folds(training,grouping,n=3);require(mapping==selection['inner_folds'],'Inner split mapping changed')
    moment=read(folder/'moment_screen.json');rebuilt=[];checks=0
    # A technically responsive physical model can nevertheless give no unique
    # responses on a training partition. Such a report layer cannot be fitted;
    # independently reproduce the producer's exclusion rather than invent data.
    feasible={v for v,rows in native.items() if all(
        len(make_native(partition(training,rows,grouping,mapping,f,False)[1],k).valid_indices)>0
        for f in range(3))}
    require(len(moment['candidates'])==len(feasible)*len(CONFIDENCE) and
        {(r['view'],r['confidence']) for r in moment['candidates']}=={(v,kind) for v in feasible for kind in CONFIDENCE},
        'The moment screen omitted, duplicated or fabricated a feasible candidate family')
    for record in moment['candidates']:
        v=record['view'];kind=record['confidence']
        require(record['view_spec']==views[v] and kind in CONFIDENCE,'Screen candidate identity differs')
        scores=[]
        for f in range(3):
            train,nf=partition(training,native[v],grouping,mapping,f,False)
            held,nv=partition(training,native[v],grouping,mapping,f,True)
            target=make_target(train,k);validation=make_target(held,k,target.norms)
            # Recompute deterministic moments only. No Powell/model search.
            cal=fast_observation.fit(target,make_native(nf,k),kind,refine=False)
            score=slim(fast_observation.score(validation,make_native(nv,k),cal));scores.append(score)
            same_scores(score,record['folds'][f]);checks+=1
        rebuilt.append(dict(record,aggregate=mean_scores(scores)));same_scores(record['aggregate'],rebuilt[-1]['aggregate'])
    ids=[r['id'] for r in physical_shortlist(rebuilt)]
    require(ids==moment['nominees']==selection['moment_nominees'],'TRAIN-only physical shortlist differs')
    require([r['id'] for r in selection['refined']]==ids,'Refined candidates differ from screen nominees')
    for record in selection['refined']:
        require(record['view_spec']==views[record['view']],'Refined view identity differs')
        require(len(record['folds'])==3 and {r['fold'] for r in record['folds']}=={0,1,2},'Refinement did not retain three inner folds')
        scores=[]
        for part in record['folds']:
            if part['status']!='converged':
                require('validation' not in part,'A nonconverged inner fit has a valid validation score');continue
            f=part['fold'];train,nf=partition(training,native[record['view']],grouping,mapping,f,False)
            held,nv=partition(training,native[record['view']],grouping,mapping,f,True)
            target=make_target(train,k);validation=make_target(held,k,target.norms)
            check_calibration(target,make_native(nf,k),part['calibration'],record['confidence'])
            score=slim(fast_observation.score(validation,make_native(nv,k),part['calibration']));scores.append(score)
            same_scores(score,part['validation']);checks+=1
        if record['status']=='converged':
            require(len(scores)==3,'A refined candidate lacks three converged folds')
            same_scores(mean_scores(scores),record['aggregate'])
        else:require('aggregate' not in record,'A failed nominee retained a valid aggregate')
    best=best_record(selection['refined'])
    require((best['view'],best['confidence'],best['id'])==(selection['selected_view'],selection['selected_confidence'],selection['selected_id']),
        'Selected candidate differs from refined inner validation')
    return checks


def source_predictions(rows,k,calibration,fold,view):
    native=make_native(rows,k);values=prediction_arrays(native,calibration);lookup={int(i):j for j,i in enumerate(native.valid_indices)};result=[]
    for i,r in enumerate(rows):
        j=lookup.get(i)
        result.append(dict(source_id=r['source_id'],noise_level=r['noise_level'],label=r['label'],choice=r['choice'],
            correct=r['choice']==r['label'],tie=r['tie'],timeout=r['timeout'],fold=fold,repeat=r['repeat'],slot=r['slot'],
            physical_native_path=r['physical_native_path'],view=view['id'],physical_candidate=view['physical_candidate'],
            snn_case=view.get('snn_case'),mapping_sha256=view['setting'].get('mapping_sha256'),
            neural_latency_s=r['L_s'] if j is not None else None,
            **{key:None if j is None else float(a[j].mean()) for key,a in values.items()}))
    return result


def curves(human,models):
    result={}
    for name,rows in models.items():
        entries=[]
        for noise in NOISES:
            for correct in (None,False,True):
                h=[r for r in human if r['noise_level']==noise and (correct is None or r['correct']==correct)]
                rs=[r for r in rows if r['noise_level']==noise and (correct is None or r['correct']==correct)]
                valid=[r for r in rs if r['choice']>=0]
                entries.append(dict(noise_level=noise,correct=correct,human_n=len(h),native_n=len(rs),unique_n=len(valid),
                    human=dict(accuracy=float(np.mean([r['correct'] for r in h])) if h else None,
                        **{key:float(np.mean([r[field] for r in h])) if h else None for key,field in [('DT','decision_time_s'),('RT','reaction_time_s'),('C','confidence_0_100')]}),
                    model=dict(accuracy=float(np.mean([r['correct'] for r in rs])) if rs else None,
                        **{key:float(np.mean([r[key] for r in valid])) if valid else None for key in ('DT','RT','C')})))
        result[name]=entries
    return result


def pattern_report(human,models,k):
    patterns={};matrices={'human':confusion(human,k,True)[0].tolist()}
    for name,rows in models.items():
        matrix=confusion(rows,k)[0];matrices[name]=matrix.tolist();images=image_values(human,rows)
        valid=[r for r in images if r['model']['C'] is not None]
        relations={key:rank_relation([r['human'][key] for r in valid],[r['model'][key] for r in valid]) for key in ('accuracy','DT','RT','C')}
        residual={side:[] for side in ('human','model')}
        for group in sorted({(r['label'],r['noise_level']) for r in valid}):
            selected=[r for r in valid if (r['label'],r['noise_level'])==group]
            for side in residual:
                a=np.array([r[side]['C'] for r in selected]);residual[side].extend((a-a.mean()).tolist())
        relations['C_within_class_noise']=rank_relation(residual['human'],residual['model'])
        relations['confidence_time']={side:{key:rank_relation([r[side]['C'] for r in valid],[r[side][key] for r in valid]) for key in ('DT','RT')} for side in ('human','model')}
        patterns[name]=dict(accuracy=float(np.mean([r['correct'] for r in rows])),
            unique_fraction=float(np.mean([r['choice']>=0 for r in rows])),recall=(np.diag(matrix[:,:k])/matrix.sum(axis=1)).tolist(),
            response_frequencies=(matrix.sum(axis=0)/matrix.sum()).tolist(),image_relationships=relations)
    return patterns,matrices


def replay_readout_bank(manifest,output):
    """Reproduce all archived policy outcomes from immutable native spikes.

    This intentionally shares the numerically validated readout algorithms,
    but never trusts hashes alone as evidence that derived arrays are correct.
    It adds no neuronal paths, observation fits or model-selection attempts.
    """
    from tools.build_gap_integral_human_bank import derive
    replay=Path(output).with_name(Path(output).name+'_raw_replay')
    if replay.exists():
        raise FileExistsError('Inspect existing immutable raw replay; do not overwrite or silently reuse it')
    # The separate extension builder first reconstructs and compares every
    # original496 view, including the historically reviewed view0. It then
    # rereads all16 models' actual native spikes for the new24 policies each.
    rebuilt=derive(manifest['base_bank'],manifest['hypothesis'],replay,seconds=900)
    fields=('schema','status','task','models','views','components','rows_per_model','cohort_sha256',
            'base_bank_sha256','base_view_count','added_view_count','added_views_per_model',
            'readout_code_sha256','hypothesis_sha256','native_readout_sha256','base_loader_sha256',
            'code_sha256','neural_repeats_per_image','new_neural_trials','human_outcomes_used',
            'views_are_not_neural_repetitions')
    require(all(rebuilt[field]==manifest[field] for field in fields),
            'Replayed native model, setting, policy or source metadata differs')
    require(read(rebuilt['physical_rows'])==read(manifest['physical_rows']),
            'Replayed physical image/noise/slot/native rows differ')
    require(len(rebuilt['models'])==16 and len(rebuilt['views'])==880 and
            rebuilt['base_view_count']==496 and rebuilt['added_view_count']==384 and
            rebuilt['added_views_per_model']==24,'Full historical and gap-area policy family required')
    base_replay=rebuilt['base_replay']
    require(base_replay['original_models_replayed']==16 and
            base_replay['original_policy_views_replayed']==496 and
            base_replay['physical_rows_exact'] is True and
            base_replay['new_neural_trials']==base_replay['new_optimized_calibrations']==0,
            'The complete original policy family did not independently replay')
    require(all(base_replay[key]==manifest['base_replay'][key] for key in
            ('original_models_replayed','original_policy_views_replayed','physical_rows_exact',
             'max_absolute_errors','new_neural_trials','new_optimized_calibrations')),
            'Original496 replay evidence differs from the extended bank')
    errors={}
    with np.load(manifest['outcomes'],allow_pickle=False) as stored,np.load(rebuilt['outcomes'],allow_pickle=False) as actual:
        require(set(stored.files)==set(actual.files),'Replayed policy output fields differ')
        for field in stored.files:
            left,right=stored[field],actual[field]
            require(left.shape==right.shape and left.dtype==right.dtype,'Replayed policy output shape/dtype differs')
            if left.dtype.kind in 'biu':
                require(np.array_equal(left,right),'Replayed discrete decision/tie/timeout differs: '+field)
                errors[field]=0.
            else:
                require(np.allclose(left,right,rtol=1e-10,atol=1e-10,equal_nan=True),
                        'Replayed numerical policy outcomes differ: '+field)
                finite=np.isfinite(left)&np.isfinite(right)
                errors[field]=float(np.max(np.abs(left[finite]-right[finite]))) if np.any(finite) else 0.
    replay_manifest=replay/'manifest.json'
    return dict(manifest=str(replay_manifest.resolve()),manifest_sha256=sha(replay_manifest),
        physical_models_replayed=len(manifest['models']),policy_views_replayed=len(manifest['views']),
        original_policy_views_replayed=496,gap_integral_policy_views_replayed=384,base_replay=base_replay,
        rows_per_model=manifest['rows_per_model'],physical_rows_exact=True,max_absolute_errors=errors,
        new_neural_trials=0,new_optimized_calibrations=0,wall_seconds=rebuilt['wall_seconds'])


def review(fit,output):
    fit,output=map(Path,(fit,output))
    if output.exists():raise FileExistsError('Keep each independent review immutable')
    result=read(fit/'result.json');binding=result['binding'];bank_path=Path(binding['bank'])
    human_root=ROOT.parent/'work/kaggle_human_pilot/20261029t205943z/human'
    require(result['schema']=='nested_gap_integral_matched_human_fit_v1' and result['status']=='complete','Complete nested fit required')
    pipeline=binding.get('pipeline_tool')
    require(pipeline == 'tools/fit_gap_integral_humans.py','Unknown nested fit producer')
    for key,path in [('bank_sha256',bank_path),('cohort_sha256',human_root/'cohort.json'),('trials_sha256',human_root/'trials.csv'),
        ('code_sha256',ROOT/pipeline),('observation_sha256',ROOT/'behavioral/pilot/observation.py'),
        ('calibration_sha256',ROOT/'behavioral/research/calibration.py'),('exact_quantile_backend_sha256',ROOT/'behavioral/research/fast_observation.py'),
        ('readout_loader_sha256',ROOT/'tools/gap_integral_human_bank_data.py'),
        ('gap_integral_readout_sha256',ROOT/'behavioral/research/gap_integral_readout.py')]:
        require(binding[key]==sha(path),'Bound source changed: '+key)
    m,human,native,controls,coverage=load_bank(bank_path,human_root);k=int(m['task'][0]);task=m['task']
    require(binding['base_bank_sha256']==m['base_bank_sha256'] and
            binding['readout_hypothesis_sha256']==m['hypothesis_sha256'] and
            binding['gap_integral_readout_sha256']==m['readout_code_sha256'],
            'Registered gap-area hypothesis or frozen physical parent changed')
    require(binding['eligible_views']==eligible_views(m,controls,binding.get('background_constraint')),'Technical control eligibility changed')
    baseline=m['views'][binding['reference_view']]
    require(binding['reference_view']==0 and baseline['physical_candidate']=='reference' and baseline.get('baseline_component')=='reference' and baseline['readout_id']=='legacy-gate075' and binding['reference_confidence']=='parametric',
        'The paired original baseline was replaced')
    require(coverage['native_repeats_per_image']==result['native_repeats_per_image']==1 and
            result.get('full_human_fit_acceptance_met') is False and result.get('goal_achieved') is False,
            'An R1 internal screen cannot establish final human-fit acceptance')
    raw_replay=replay_readout_bank(m,output)
    groups={kind:folds(human,kind) for kind in ('source','subject')}
    require(groups==binding['folds'] and coverage==binding['coverage'],'Outer split or sampling scope differs')
    require(len(result['folds'])==10 and {(r['grouping'],r['fold']) for r in result['folds']}=={(g,f) for g in groups for f in range(5)},'Ten distinct outer folds required')
    predictions={name:[] for name in ('reference','selected')};scores={name:[] for name in predictions};nulls=[];checks=0;selections=[]
    for record in result['folds']:
        require(record['status']=='converged' and set(record['models'])=={'reference','selected'},'Both outer models must converge')
        grouping,fold=record['grouping'],record['fold'];mapping=groups[grouping];folder=fit/f'{grouping}_{fold}'
        train,_=partition(human,[],grouping,mapping,fold,False);held,_=partition(human,[],grouping,mapping,fold,True)
        require(fingerprint(train)==record['training_rows_sha256'] and fingerprint(held)==record['heldout_rows_sha256'],'Outer sample identity differs')
        require(sha(folder/'selection.json')==record['selection_sha256'],'Saved selection changed')
        selection=read(folder/'selection.json');training={v:partition(human,native[v],grouping,mapping,fold,False)[1] for v in binding['eligible_views']}
        checks+=check_selection(folder,selection,train,training,m['views'],grouping,k)
        chosen=m['views'][selection['selected_view']]
        selections.append(dict(grouping=grouping,fold=fold,id=selection['selected_id'],
            snn_case=chosen.get('snn_case'),physical_candidate=chosen['physical_candidate'],
            setting=chosen['setting'],confidence=selection['selected_confidence'],
            readout={key:chosen[key] for key in ('rule','threshold_hz','margin_hz','dwell_ms','gate_fraction','area_hz_s') if key in chosen}))
        target=make_target(train,k);validation=make_target(held,k,target.norms)
        for name,model in record['models'].items():
            v=model['view'];expected=binding['reference_view'] if name=='reference' else selection['selected_view']
            kind='parametric' if name=='reference' else selection['selected_confidence']
            require(v==expected and model['view_spec']==m['views'][v] and model['confidence']==kind,'Outer model differs from locked selection')
            _,nf=partition(human,native[v],grouping,mapping,fold,False);_,nv=partition(human,native[v],grouping,mapping,fold,True)
            check_calibration(target,make_native(nf,k),model['calibration'],kind)
            score=fast_observation.score(validation,make_native(nv,k),model['calibration']);same_scores(score,model['validation']);scores[name].append(score)
            if grouping=='source':predictions[name].extend(source_predictions(nv,k,model['calibration'],fold,m['views'][v]))
        null=null_loss(validation,fit_null(train));null['time_quantile']=(null['DT_quantile']+null['RT_quantile'])/2
        same_scores(null,record['noise_only_null']);nulls.append(null)
    aggregate={name:mean_scores(values) for name,values in scores.items()}
    for name in aggregate:same_scores(aggregate[name],result['aggregate'][name])
    same_scores(mean_scores(nulls),result['noise_only_null'])
    require(sha(binding['benchmark'])==binding['benchmark_sha256'],'Registered human benchmark changed')
    require(result['registered_human_bounds']==read(binding['benchmark'])['thresholds_95'],'Acceptance bounds changed')
    bounds=result['registered_human_bounds']
    within={key:aggregate['selected'][key]<=bounds[key] for key in ('choice_jsd','time_quantile','confidence_quantile')}
    delta={key:aggregate['selected'][key]-aggregate['reference'][key] for key in METRICS}
    require(result['within_human_bounds']==within,'Human-human acceptance diagnostics do not reproduce')
    require(all(abs(delta[key]-result['selected_minus_reference'][key])<=1e-9 for key in METRICS),
            'Selected-minus-reference losses do not reproduce')
    for name,rows in predictions.items():
        require(len(rows)==coverage['noisy_images']*coverage['native_repeats_per_image'] and len({(r['source_id'],r['noise_level']) for r in rows})==coverage['noisy_images'],'Held-out image/native-repeat coverage differs')
        paths=[tuple(r['physical_native_path'][key] for key in ('ref','version','batch','slot','seed')) for r in rows]
        require(len(set(paths))==len(paths),'A native trajectory was duplicated as another image or repeat')
        for row in rows:
            values=[row[key] for key in ('DT','RT','C')]
            if row['choice']<0:
                require(all(v is None for v in values),'A tie/timeout received a fabricated behavioral prediction')
            else:
                require(all(v is not None and np.isfinite(v) for v in values) and
                        row['DT']>0 and row['RT']>=row['DT'] and 0<=row['C']<=100,
                        'Reported time/confidence predictions are outside their valid domain')
    patterns,matrices=pattern_report(human,predictions,k)
    output.mkdir(parents=True)
    for name,rows in predictions.items():write(output/(name+'_heldout_predictions.json'),rows)
    summary=dict(schema='verified_nested_gap_integral_matched_human_review_v1',status='verified',task=task,coverage=coverage,
        aggregate=aggregate,noise_only_null=mean_scores(nulls),within_human_bounds=within,
        registered_human_bounds=result['registered_human_bounds'],selected_minus_reference=delta,
        heldout_patterns=patterns,confusion_counts=matrices,curves=curves(human,predictions),selections=selections,
        native_repeats_per_image=coverage['native_repeats_per_image'],goal_complete=False,full_human_fit_acceptance_met=False,
        interpretation='Conditional nested R1 internal screen, all20 subjects on matched noisy stimuli; unchanged16physical models and original496policies plus384registered causal gap-integral views against fixed historical reference view0. The new output rule changes no SNN or Wang neuron. SNN/mapping nomination used visual TRAIN. Timing hypothesis motivated by earlier diagnostics. Selected SNN/input/circuit/readout/confidence models can vary by outer fold. Same seven observer parameters and losses. One native path/image and subset coverage cannot establish full human-fit acceptance. Neural time is not human DT/RT.',
        proof=dict(fit_result_sha256=sha(fit/'result.json'),bank_sha256=sha(bank_path),code_sha256=sha(__file__),
            moment_and_refined_inner_scores_reconstructed=checks,outer_scores_reconstructed=20,outer_selections_checked=10,
            raw_readout_bank_replay=raw_replay,new_neural_trials=0,new_optimized_calibrations=0))
    write(output/'comparison.json',summary);figures(summary,output)
    summary['figures']={p.name:dict(sha256=sha(p),bytes=p.stat().st_size) for p in output.iterdir() if p.suffix in ('.png','.svg')}
    write(output/'comparison.json',summary);return summary


def figures(summary,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'svg.fonttype':'none'})
    task=summary['task'];k=int(task[0]);x=np.array(NOISES)*100;colors=dict(human='#1976a3',reference='#c35735',selected='#329071')
    fig,axes=plt.subplots(2,2,figsize=(11,7.5),layout='constrained')
    for ax,key in zip(axes.flat,('accuracy','DT','RT','C')):
        for name in ('human','reference','selected'):
            curves=summary['curves']['selected' if name=='human' else name]
            values=[next(r for r in curves if r['noise_level']==noise and r['correct'] is None)['human' if name=='human' else 'model'][key] for noise in NOISES]
            ax.plot(x,values,'o-' if name=='human' else 's--',color=colors[name],lw=2,label=name)
        ax.set(xticks=x,xlabel='Gray-pixel noise (%)',ylabel={'accuracy':'Accuracy (fraction)','DT':'Reported / predicted DT (s)','RT':'Reported / predicted RT (s)','C':'Confidence (0-100)'}[key],title=key)
        ax.grid(alpha=.18);ax.set_ylim(0,1 if key=='accuracy' else 100 if key=='C' else None)
    axes[0,0].legend();fig.suptitle(task+' | frozen full Wang + causal gap-area readout | R1 screen',fontsize=15)
    fig.supxlabel('Nested source-held-out predictions on 10 sources/class; 20 humans. Selected models vary by fold.\nOne native path/image; screening only; no neural uncertainty bands shown. DT/RT/C condition on unique responses. No independent final test.',fontsize=9)
    for suffix in ('png','svg'):fig.savefig(output/('human_comparison.'+suffix),dpi=175)
    plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(13,4.3),layout='constrained');labels=list(CLASSES[task])+['Tie','None']
    for ax,name in zip(axes,('human','reference','selected')):
        matrix=np.array(summary['confusion_counts'][name]);pct=100*matrix/matrix.sum(axis=1,keepdims=True)
        im=ax.imshow(pct,cmap='Blues',vmin=0,vmax=100,aspect='equal')
        for row in range(k):
            for col in range(k+2):ax.text(col,row,f'{pct[row,col]:.1f}',ha='center',va='center',fontsize=8,color='white' if pct[row,col]>50 else '#19334a')
        ax.set(xticks=range(k+2),xticklabels=labels,yticks=range(k),yticklabels=CLASSES[task],title=name,xlabel='Response',ylabel='True class')
    fig.colorbar(im,ax=axes,label='Row percentage (%)',shrink=.75);fig.suptitle(task+' | matched noisy subset; ties/no choice remain in denominators',fontsize=13)
    for suffix in ('png','svg'):fig.savefig(output/('confusion.'+suffix),dpi=175)
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('fit','output'):parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args();r=review(args.fit,args.output)
    print(json.dumps(dict(task=r['task'],status=r['status'],aggregate=r['aggregate'],patterns=r['heldout_patterns'])))
