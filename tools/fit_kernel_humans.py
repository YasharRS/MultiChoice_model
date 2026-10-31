"""Separate kernel comparison adapter; original producer stays immutable.
Copied fit_coupling_humans.py SHA256 d4c1acde34602b2df950038f06ccf7e48baa5f65c78df89eed191fab96b0ed08.
Uses the same neuronal readout and human observation/scoring equations.
"""
"""Nested human comparison of matched physical connector/input candidates.

Each physical model has one native path per noisy image. Readout views and
observation quadrature are not extra neural repetitions. No outer-held-out
human responses enter inner selection or observation calibration.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,write,sha,fingerprint
from behavioral.pilot.cohort import load_rows
from behavioral.pilot.observation import make_target,make_native
from behavioral.pilot.comparison import fit_null,null_loss
from behavioral.research import fast_observation
from behavioral.research.study import folds
from tools.fit_sustained_readout_humans import derived_rows,control_report,partition
from tools.fit_repeated_wang_humans import METRICS
from tools.build_coupling_readout_bank import assert_matched

CONFIDENCE=('parametric','histogram')
TIE_TOLERANCE=.001


def slim(score):return {key:float(score[key]) for key in METRICS}


def mean_scores(scores):
    return {key:float(np.mean([s[key] for s in scores])) for key in METRICS}


def complexity(record):
    v=record['view_spec'];s=v['setting'];case=s['evidence_case']
    # Causal calibration is frozen by visual TRAIN before this human study.
    # The suffix does not introduce an extra human-fitted parameter. Keep the
    # original feature-weight complexity ordering, including global/shared.
    base=case.split('__',1)[0]
    parameters={'reference-global-temporal':12000,'global-shared':400,
                'regional-shared':3600,'regional-temporal':108000,'causal-kernel':256}[base]
    # All choices are specified before any outer-fold score is read.
    return (s['gain'],s['window_ms'],parameters,v['dwell_ms'],v['margin_hz'] or 0.,
            v['threshold_hz'],CONFIDENCE.index(record['confidence']),record['id'])


def best_record(records):
    valid=[r for r in records if r.get('status') in ('moment_screen_only','converged')]
    if not valid:raise ValueError('No valid training-only comparison candidate')
    low=min(r['aggregate']['total'] for r in valid)
    return min((r for r in valid if r['aggregate']['total']<=low+TIE_TOLERANCE),key=complexity)


def physical_shortlist(records,count=2):
    remaining=list(records);result=[]
    while remaining and len(result)<count:
        chosen=best_record(remaining);result.append(chosen)
        physical=chosen['view_spec']['physical_candidate']
        remaining=[r for r in remaining if r['view_spec']['physical_candidate']!=physical]
    return result


def load_bank(bank_path,human_root):
    bank_path,human_root=map(Path,(bank_path,human_root));m=read(bank_path)
    producer=m.get('producer_tool','tools/build_coupling_readout_bank.py')
    if producer not in ('tools/build_coupling_readout_bank.py','tools/build_intrinsic_readout_bank.py','tools/build_kernel_readout_bank.py'):
        raise ValueError('Unknown native readout-bank producer')
    if (m['schema']!='verified_matched_coupling_views_v1' or m['status']!='derived'
            or m['cohort_sha256']!=sha(human_root/'cohort.json') or m['new_neural_trials']!=0
            or m['neural_repeats_per_noisy_image']!=1 or sha(m['source_proof'])!=m['source_proof_sha256']
            or sha(m['physical_rows'])!=m['physical_rows_sha256'] or sha(m['outcomes'])!=m['outcomes_sha256']
            or m['code_sha256']!=sha(ROOT/producer)
            or m['sustained_algorithm_sha256']!=sha(ROOT/'behavioral/research/sustained_readout.py')):
        raise ValueError('Unchanged independently verified matched native bank required')
    rows=read(m['physical_rows']);assert_matched(rows)
    first=rows[m['models'][0]];k=int(m['task'][0]);views=m['views']
    if len({v['id'] for v in views})!=len(views):raise ValueError('Physical/readout view IDs must be unique')
    with np.load(m['outcomes'],allow_pickle=False) as archive:arrays={key:archive[key].copy() for key in archive.files}
    if any(a.shape!=(len(views),len(first)) for a in arrays.values()):raise ValueError('Views and native identities misaligned')
    controls=control_report(first,arrays,views,k)
    ids=[i for i,r in enumerate(first) if r['noise_level']>0];subset=[first[i] for i in ids]
    expected={(r['source_id'],r['noise_level']) for r in subset}
    if len(expected)!=len(subset):raise ValueError('R1 pilot may not duplicate image/noise paths')
    human_all=load_rows(human_root,m['task']);human=[r for r in human_all if (r['source_id'],r['noise_level']) in expected]
    sources={r['source_id'] for r in human};labels={r['source_id']:r['true_label_vision'] for r in human}
    if (len({r['subject_id'] for r in human})!=20 or len(human)!=20*len(expected)
            or any(labels[r['source_id']]!=r['label'] for r in subset)
            or {sum(r['label']==c for r in subset) for c in range(k)}!={50}):
        raise ValueError('Matched20-subject, ten-source/class, five-noise coverage required')
    small={key:value[:,ids] for key,value in arrays.items()}
    native={v:derived_rows([rows[view['physical_candidate']][i] for i in ids],small,v) for v,view in enumerate(views)}
    for v,rs in native.items():
        for row in rs:row.update(readout_id=views[v]['readout_id'],threshold_hz=views[v]['threshold_hz'],
            readout_gate_fraction=views[v]['gate_fraction'],readout_dwell_ms=views[v]['dwell_ms'],readout_margin_hz=views[v]['margin_hz'])
    coverage=dict(subjects=20,covered_human_trials=len(human),full_human_trials=len(human_all),
        sources=len(sources),sources_per_class=10,noisy_images=len(expected),native_repeats_per_image=1,
        physical_candidates=len(m['models']),readout_views=len(views),noisy_paths_per_candidate=len(subset),
        full_stimulus_evaluation=False,views_are_not_neural_repetitions=True,
        note='Conditional internal pilot on previously used stimuli; not an independent new-population or final image test.')
    return m,human,native,controls,coverage


def inner_splits(human,grouping,k,mapping):
    result=[]
    for fold in range(3):
        train,_=partition(human,[],grouping,mapping,fold,False)
        held,_=partition(human,[],grouping,mapping,fold,True)
        target=make_target(train,k);validation=make_target(held,k,target.norms)
        result.append((target,validation))
    return result


def choose_inner(human,natives,grouping,views,eligible,k,deadline,stamp,save):
    """Input is restricted to outer TRAIN before this function is invoked."""
    mapping=folds(human,grouping,n=3);targets=inner_splits(human,grouping,k,mapping);records=[]
    for v in eligible:
        prepared=[]
        for fold,(target,validation) in enumerate(targets):
            _,nf=partition(human,natives[v],grouping,mapping,fold,False)
            _,nv=partition(human,natives[v],grouping,mapping,fold,True)
            prepared.append((target,validation,make_native(nf,k),make_native(nv,k)))
        for kind in CONFIDENCE:
            scores=[]
            for target,validation,nf,nv in prepared:
                if time.monotonic()>=deadline:raise TimeoutError('Nested selection CPU budget')
                if not len(nf.valid_indices):break
                calibration=fast_observation.fit(target,nf,kind,refine=False)
                scores.append(slim(fast_observation.score(validation,nv,calibration)))
            if len(scores)==3:records.append(dict(id=views[v]['id']+'::'+kind,view=v,
                view_spec=views[v],confidence=kind,status='moment_screen_only',aggregate=mean_scores(scores),folds=scores))
        stamp('inner_moment_screen',view=v,inner_candidates_done=len(records))
    nominees=physical_shortlist(records);save('moment_screen.json',dict(candidates=records,nominees=[r['id'] for r in nominees]))
    refined=[]
    for nominee in nominees:
        v=nominee['view'];kind=nominee['confidence'];record=dict(nominee,status='converged',folds=[])
        for fold,(target,validation) in enumerate(targets):
            if time.monotonic()>=deadline:raise TimeoutError('Nested confirmation CPU budget')
            _,nf=partition(human,natives[v],grouping,mapping,fold,False)
            _,nv=partition(human,natives[v],grouping,mapping,fold,True)
            stamp('inner_refined_confirmation',candidate=nominee['id'],inner_fold=fold)
            calibration=fast_observation.fit(target,make_native(nf,k),kind,refine=True,deadline=deadline,
                progress=lambda detail:stamp('inner_refined_confirmation',candidate=nominee['id'],inner_fold=fold,**detail))
            part=dict(fold=fold,status=calibration['status'],calibration=calibration)
            if calibration['status']=='converged':part['validation']=slim(fast_observation.score(validation,make_native(nv,k),calibration))
            else:record['status']='incomplete_or_nonconverged'
            record['folds'].append(part);save('confirmation_'+str(v)+'_'+kind+'.json',record)
        if record['status']=='converged':record['aggregate']=mean_scores([f['validation'] for f in record['folds']])
        else:record.pop('aggregate',None)
        refined.append(record)
    best=best_record(refined)
    return dict(selected_view=best['view'],selected_confidence=best['confidence'],selected_id=best['id'],
        moment_nominees=[r['id'] for r in nominees],refined=refined,inner_folds=mapping,
        training_rows_sha256=fingerprint(human),selection='Threefold outer-TRAIN moment screen; two distinct physical candidates confirmed with converged inner fits',
        tie_tolerance=TIE_TOLERANCE,tie_order='lower gain, shorter window, fewer connector parameters, shorter dwell, lower margin/activity, confidence family, stable id')


def run(bank_path,human_root,benchmark,output,*,seconds=2700):
    bank_path,human_root,benchmark,output=(Path(p).resolve() for p in (bank_path,human_root,benchmark,output))
    if output.exists():raise FileExistsError('Preserve every coupling fit attempt')
    if not 0<seconds<=2700:raise ValueError('At most45 minutes per task in this local stage')
    started=time.monotonic();deadline=started+seconds
    m,human,native,controls,coverage=load_bank(bank_path,human_root);k=int(m['task'][0]);task=m['task']
    output.mkdir(parents=True);write(output/'controls.json',dict(task=task,views=controls))
    reference=next(i for i,v in enumerate(m['views']) if v['physical_candidate']=='coupling-0' and v['readout_id']=='legacy-gate075')
    eligible=[r['index'] for r in controls if r['controls_eligible']]
    if reference not in eligible:raise ValueError('The original reference fails background/preferred technical controls')
    groups={kind:folds(human,kind) for kind in ('source','subject')}
    binding=dict(pipeline_tool='tools/fit_kernel_humans.py',bank=str(bank_path),bank_sha256=sha(bank_path),cohort_sha256=sha(human_root/'cohort.json'),
        trials_sha256=sha(human_root/'trials.csv'),benchmark=str(benchmark),benchmark_sha256=sha(benchmark),
        folds=groups,coverage=coverage,reference_view=reference,reference_confidence='parametric',eligible_views=eligible,
        candidate_confidence=list(CONFIDENCE),code_sha256=sha(__file__),sensory_family='TRAIN-locked causal kernel versus linear reference',
        observation_sha256=sha(ROOT/'behavioral/pilot/observation.py'),calibration_sha256=sha(ROOT/'behavioral/research/calibration.py'),
        exact_quantile_backend_sha256=sha(ROOT/'behavioral/research/fast_observation.py'),
        protocol='Five outer source folds + five outer subject folds; threefold inner screening/refinement; paired R1 native paths',
        independent_final_test=False,all20_refit=False,new_neural_trials=0)
    write(output/'protocol.json',binding);records=[]
    def stamp(phase,**details):
        p=dict(status='running',task=task,phase=phase,elapsed_seconds=time.monotonic()-started,
            remaining_seconds=max(0,deadline-time.monotonic()),**details)
        write(output/'progress.json',p);print('COUPLING_FIT '+json.dumps(p),flush=True)
    for grouping,mapping in groups.items():
        for fold in range(5):
            if time.monotonic()>=deadline:raise TimeoutError('Finished coupling folds retained; stage incomplete')
            folder=output/f'{grouping}_{fold}';folder.mkdir()
            train,_=partition(human,[],grouping,mapping,fold,False)
            held,_=partition(human,[],grouping,mapping,fold,True)
            training={v:partition(human,native[v],grouping,mapping,fold,False)[1] for v in eligible}
            emit=lambda phase,**details:stamp(phase,grouping=grouping,fold=fold,**details)
            selection=choose_inner(train,training,grouping,m['views'],eligible,k,deadline,emit,lambda name,value:write(folder/name,value))
            # Lock selection before accessing outer-held-out targets or scores.
            write(folder/'selection.json',selection)
            record=dict(grouping=grouping,fold=fold,status='converged',selection_sha256=sha(folder/'selection.json'),
                training_rows_sha256=fingerprint(train),heldout_rows_sha256=fingerprint(held),models={})
            target=make_target(train,k);validation=make_target(held,k,target.norms)
            same=selection['selected_view']==reference and selection['selected_confidence']=='parametric'
            for name,v,kind in [('reference',reference,'parametric'),('selected',selection['selected_view'],selection['selected_confidence'])]:
                emit('outer_training_calibration',model=name,selected=m['views'][v]['id'],confidence=kind)
                _,nf=partition(human,native[v],grouping,mapping,fold,False)
                _,nv=partition(human,native[v],grouping,mapping,fold,True)
                cal=record['models']['reference']['calibration'] if name=='selected' and same else fast_observation.fit(target,make_native(nf,k),kind,
                    refine=True,deadline=deadline,progress=lambda detail:emit('outer_training_calibration',model=name,**detail))
                model=dict(view=v,view_spec=m['views'][v],confidence=kind,status=cal['status'],calibration=cal)
                if cal['status']=='converged':model['validation']=fast_observation.score(validation,make_native(nv,k),cal)
                else:record['status']='incomplete_or_nonconverged'
                record['models'][name]=model;write(folder/'result_partial.json',record)
            null=null_loss(validation,fit_null(train));null['time_quantile']=(null['DT_quantile']+null['RT_quantile'])/2
            record['noise_only_null']=null;records.append(record);write(folder/'result.json',record)
            write(output/'partial.json',dict(status='partial',binding=binding,folds=records))
    complete=len(records)==10 and all(r['status']=='converged' for r in records)
    result=dict(schema='nested_matched_coupling_human_fit_v1',task=task,status='complete' if complete else 'incomplete_or_nonconverged',
        binding=binding,folds=records,goal_achieved=False,all20_refit=False,full_stimulus_evaluation=False,
        native_repeats_per_image=1,selection_is_nested=True,wall_seconds=time.monotonic()-started)
    if complete:
        result['aggregate']={name:mean_scores([r['models'][name]['validation'] for r in records]) for name in ('reference','selected')}
        result['noise_only_null']=mean_scores([r['noise_only_null'] for r in records])
        limits=read(benchmark)['thresholds_95'];result['registered_human_bounds']=limits
        result['within_human_bounds']={key:result['aggregate']['selected'][key]<=limits[key] for key in ('choice_jsd','time_quantile','confidence_quantile')}
        result['selected_minus_reference']={key:result['aggregate']['selected'][key]-result['aggregate']['reference'][key] for key in METRICS}
    write(output/'result.json',result);stamp('complete' if complete else 'needs_review')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('bank-path','human-root','benchmark','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--seconds',type=float,default=2700);a=p.parse_args()
    from tools.cpu_fit_slots import reserve
    try:
        with reserve(ROOT.parent/'work/cpu_fit_slots',timeout=a.seconds):r=run(a.bank_path,a.human_root,a.benchmark,a.output,seconds=a.seconds)
    except Exception as exc:
        if not isinstance(exc,FileExistsError) and a.output.exists():
            write(a.output/'progress.json',dict(status='failed_or_incomplete',error=type(exc).__name__+': '+str(exc)))
        raise
    print(json.dumps(dict(status=r['status'],task=r['task'],goal_achieved=False)))
