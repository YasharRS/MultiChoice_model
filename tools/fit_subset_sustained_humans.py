"""Nested dwell/readout comparison on the new connector's fixed R10 paths.

The comparator reuses its independently reviewed, nested R10 observer fits.
Only outer TRAIN can choose a sustained rule/confidence family. Physical input,
SNN and Wang equations remain identical between readouts.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,write,sha,fingerprint
from behavioral.pilot.fitting import read_endpoints
from behavioral.pilot.observation import make_target,make_native
from behavioral.research.study import folds
from behavioral.research import fast_observation
from tools.compare_frozen_subset_sampling import load
from tools.fit_paired_wang_subset import checked_subset
from tools.fit_sustained_readout_humans import derived_rows,control_report,partition
from tools.fit_coupling_humans import choose_inner,mean_scores,METRICS


def load_bank(bank_path,baseline_review,human_root):
    bank_path,baseline_review,human_root=map(Path,(bank_path,baseline_review,human_root))
    m=read(bank_path);review=read(baseline_review)
    if (m['schema']!='verified_subset_R10_sustained_views_v1' or m['status']!='derived'
            or sha(m['source_bank'])!=m['source_bank_sha256'] or sha(m['native_rows'])!=m['native_rows_sha256']
            or sha(m['outcomes'])!=m['outcomes_sha256'] or m['new_neural_trials']!=0
            or m['code_sha256']!=sha(ROOT/'tools/build_subset_sustained_bank.py')
            or m['sustained_sha256']!=sha(ROOT/'behavioral/research/sustained_readout.py')
            or m['gate_sha256']!=sha(ROOT/'behavioral/research/gated_readout.py')
            or m['rates_sha256']!=sha(ROOT/'decision/readout.py')):
        raise ValueError('Complete unchanged repeated native derivation required')
    if (review['schema']!='reviewed_fixed_r10_pipeline_observers_v1' or review['status']!='verified'
            or sha(Path(review['fit'])/'result.json')!=review['fit_sha256']
            or review['review_code_sha256']!=sha(ROOT/'tools/review_fixed_r10_observers.py')):
        raise ValueError('Independently reviewed R10 legacy observers required')
    baseline=read(Path(review['fit'])/'result.json');b=baseline['binding']
    if baseline['status']!='complete' or b['code_sha256']!=sha(ROOT/'tools/fit_frozen_subset_humans.py'):
        raise ValueError('Nested baseline fitting source changed')
    _,human,models,_=load(b['reference'],b['candidate'],human_root)
    alternative=read(b['candidate'])
    if (Path(alternative['inputs']['bank']).resolve()!=Path(m['source_bank']).resolve()
            or alternative['physical_model']!=m['setting'] or alternative['readout']!=m['legacy_policy']
            or fingerprint(human)!=b['human_rows_sha256']):
        raise ValueError('Baseline connector, physical model, readout or covered humans differ')
    _,entry,canonical=checked_subset(m['source_bank'],m['task']);rows=read_endpoints(m['native_rows']);k=int(m['task'][0])
    ids=[i for i,r in enumerate(rows) if r['noise_level']>0]
    if [rows[i] for i in ids]!=canonical or canonical!=models['candidate']['rows']:
        raise ValueError('Readout views do not retain the same actual R10 paths')
    with np.load(m['outcomes'],allow_pickle=False) as a:arrays={key:a[key].copy() for key in a.files}
    if any(a.shape!=(len(m['views']),len(rows)) for a in arrays.values()):raise ValueError('Readout array identity/coverage differs')
    views=[dict(v,id=m['setting']['id']+'__'+v['id'],readout_id=v['id'],
                physical_candidate=m['setting']['id'],setting=m['setting']) for v in m['views']]
    controls=control_report(rows,arrays,views,k);small={key:value[:,ids] for key,value in arrays.items()}
    native={i:derived_rows(canonical,small,i) for i in range(len(views))}
    for left,right in zip(canonical,native[0]):
        if (left['choice'],left['tie'],left['timeout'])!=(right['choice'],right['tie'],right['timeout']):
            raise ValueError('Legacy decisions changed during derivation')
        for field in ('L_s','gap_hz'):
            if (left[field] is None)!=(right[field] is None) or left[field] is not None and not np.isclose(left[field],right[field],rtol=1e-10,atol=1e-12):
                raise ValueError('Legacy latency/gap changed during derivation')
    if len(human)!=3000 or len(canonical)!=1500 or k!=3:
        raise ValueError('This locked follow-up is the registered K3 150-image R10 subset')
    coverage=dict(subjects=20,human_trials=len(human),noisy_images=150,native_paths_per_readout=1500,
        repetitions_per_image=10,unique_background_controls=20,source_ids=entry['subset_repeated_coverage']['source_ids'],
        physical_models=1,full_stimulus_evaluation=False,readout_views_are_not_neural_repetitions=True)
    return m,views,human,native,controls,baseline,coverage


def run(bank_path,baseline_review,human_root,output,*,seconds=2700):
    bank_path,baseline_review,human_root,output=map(lambda p:Path(p).resolve(),(bank_path,baseline_review,human_root,output))
    if output.exists():raise FileExistsError('Keep each nested dwell comparison separately')
    if not 0<seconds<=2700:raise ValueError('At most45minutes per local stage')
    start=time.monotonic();deadline=start+seconds
    m,views,human,native,controls,baseline,coverage=load_bank(bank_path,baseline_review,human_root);k=int(m['task'][0])
    output.mkdir(parents=True);write(output/'controls.json',dict(task=m['task'],views=controls))
    eligible=[r['index'] for r in controls if r['dwell_ms']>0 and r['controls_eligible']]
    if not controls[0]['controls_eligible']:raise ValueError('The locked legacy comparator fails technical controls')
    if not eligible:
        result=dict(status='no_eligible_sustained_rule',task=m['task'],goal_complete=False)
        write(output/'result.json',result);return result
    groups={g:folds(human,g) for g in ('source','subject')}
    if groups!=baseline['binding']['folds']:raise ValueError('Baseline and sustained outer groups differ')
    binding=dict(bank=str(bank_path),bank_sha256=sha(bank_path),baseline_review=str(baseline_review),baseline_review_sha256=sha(baseline_review),
        human_root=str(human_root),cohort_sha256=sha(human_root/'cohort.json'),trials_sha256=sha(human_root/'trials.csv'),
        folds=groups,eligible_views=eligible,code_sha256=sha(__file__),selection_sha256=sha(ROOT/'tools/fit_coupling_humans.py'),
        loader_sha256=sha(ROOT/'tools/build_subset_sustained_bank.py'),observation_sha256=sha(ROOT/'behavioral/pilot/observation.py'),
        scoring_sha256=sha(ROOT/'behavioral/research/fast_observation.py'),calibration_sha256=sha(ROOT/'behavioral/research/calibration.py'),
        coverage=coverage,physical_models_fixed=True,confidence_families=['parametric','histogram'])
    write(output/'protocol.json',binding);records=[]
    def stamp(phase,**detail):
        value=dict(status='running',task=m['task'],phase=phase,remaining_seconds=max(0,deadline-time.monotonic()),elapsed_seconds=time.monotonic()-start,**detail)
        write(output/'progress.json',value);print('SUBSET_DWELL_FIT '+json.dumps(value),flush=True)
    for grouping,mapping in groups.items():
        for fold in range(5):
            folder=output/f'{grouping}_{fold}'
            train,_=partition(human,[],grouping,mapping,fold,False);held,_=partition(human,[],grouping,mapping,fold,True)
            training={v:partition(human,native[v],grouping,mapping,fold,False)[1] for v in eligible}
            emit=lambda phase,**details:stamp(phase,grouping=grouping,fold=fold,**details)
            selection=choose_inner(train,training,grouping,views,eligible,k,deadline,emit,lambda name,value:write(folder/name,value))
            write(folder/'selection.json',selection)
            target=make_target(train,k);validation=make_target(held,k,target.norms)
            prior=next(r for r in baseline['folds'] if r['grouping']==grouping and r['fold']==fold)['models']['candidate']
            _,nv=partition(human,native[0],grouping,mapping,fold,True)
            replay=fast_observation.score(validation,make_native(nv,k),prior['calibration'])
            if prior['status']!='converged' or any(abs(replay[q]-prior['validation'][q])>1e-9 for q in METRICS):
                raise ValueError('The existing R10 nested comparator no longer reproduces')
            v=selection['selected_view'];kind=selection['selected_confidence']
            cal=fast_observation.fit(target,make_native(training[v],k),kind,refine=True,deadline=deadline,
                progress=lambda detail:emit('outer_training_calibration',selected=views[v]['id'],**detail))
            record=dict(grouping=grouping,fold=fold,selection_sha256=sha(folder/'selection.json'),
                training_rows_sha256=fingerprint(train),heldout_rows_sha256=fingerprint(held),
                status=cal['status'],reference=prior,selected_view=v,selected_confidence=kind,calibration=cal)
            if cal['status']=='converged':
                _,nv=partition(human,native[v],grouping,mapping,fold,True)
                record['validation']=fast_observation.score(validation,make_native(nv,k),cal)
            records.append(record);write(folder/'result.json',record)
            write(output/'partial.json',dict(status='partial',binding=binding,folds=records))
    complete=len(records)==10 and all(r['status']=='converged' for r in records)
    result=dict(schema='nested_subset_R10_dwell_fit_v1',status='complete' if complete else 'incomplete_or_nonconverged',
        task=m['task'],binding=binding,folds=records,goal_complete=False,full_stimulus_evaluation=False,
        interpretation='Readout interaction on previously developed fixed connector; source/subject nested observer validation, not independent end-to-end validation',
        new_neural_trials=0,physical_models_changed=False,wall_seconds=time.monotonic()-start)
    if complete:
        result['aggregate']={'reference':mean_scores([r['reference']['validation'] for r in records]),'selected':mean_scores([r['validation'] for r in records])}
        result['selected_minus_reference']={q:result['aggregate']['selected'][q]-result['aggregate']['reference'][q] for q in METRICS}
    write(output/'result.json',result);stamp('complete' if complete else 'incomplete_or_nonconverged');return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('bank-path','baseline-review','human-root','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--seconds',type=float,default=2700);a=p.parse_args()
    from tools.cpu_fit_slots import reserve
    try:
        with reserve(ROOT.parent/'work/cpu_fit_slots',timeout=a.seconds):r=run(a.bank_path,a.baseline_review,a.human_root,a.output,seconds=a.seconds)
    except Exception as exc:
        if not isinstance(exc,FileExistsError) and a.output.exists():write(a.output/'progress.json',dict(status='failed_or_incomplete',error=type(exc).__name__+': '+str(exc)))
        raise
    print(json.dumps({key:r.get(key) for key in ('status','task','aggregate')}))
