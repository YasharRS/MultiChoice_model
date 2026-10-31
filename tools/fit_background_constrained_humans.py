"""Nested internal human comparison after a separately verified control failure.

Only the original comparator and prespecified readouts of the failed physical
circuit that pass the added development controls are allowed. Image-path R10
outcomes never enter this search. Fresh neural/control confirmation still follows.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import argparse
import json
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write,sha,fingerprint
from behavioral.pilot.observation import make_target,make_native
from behavioral.pilot.comparison import fit_null,null_loss
from behavioral.research import fast_observation
from behavioral.research.study import folds
from tools.fit_coupling_humans import load_bank,choose_inner,mean_scores,CONFIDENCE,METRICS
from tools.fit_sustained_readout_humans import partition
from tools.background_constraints import eligible_views


def run(bank_path,human_root,benchmark,constraint,output,seconds=2700):
    bank_path,human_root,benchmark,constraint,output=map(lambda p:Path(p).resolve(),(bank_path,human_root,benchmark,constraint,output))
    if output.exists():raise FileExistsError('Preserve every constrained comparison')
    if not 0<seconds<=2700:raise ValueError('At most45minutes in one local task stage')
    started=time.monotonic();deadline=started+seconds
    m,human,native,controls,coverage=load_bank(bank_path,human_root);k=int(m['task'][0])
    restriction=dict(path=str(constraint),sha256=sha(constraint))
    eligible=eligible_views(m,controls,restriction)
    reference=next(i for i,v in enumerate(m['views']) if v==read(constraint)['reference_view'])
    groups={kind:folds(human,kind) for kind in ('source','subject')}
    binding=dict(bank=str(bank_path),bank_sha256=sha(bank_path),cohort_sha256=sha(human_root/'cohort.json'),
        trials_sha256=sha(human_root/'trials.csv'),benchmark=str(benchmark),benchmark_sha256=sha(benchmark),
        folds=groups,coverage=coverage,reference_view=reference,reference_confidence='parametric',eligible_views=eligible,
        candidate_confidence=list(CONFIDENCE),code_sha256=sha(__file__),pipeline_tool='tools/fit_background_constrained_humans.py',
        selection_code_sha256=sha(ROOT/'tools/fit_coupling_humans.py'),background_constraint=restriction,
        observation_sha256=sha(ROOT/'behavioral/pilot/observation.py'),calibration_sha256=sha(ROOT/'behavioral/research/calibration.py'),
        exact_quantile_backend_sha256=sha(ROOT/'behavioral/research/fast_observation.py'),
        protocol='Five outer source folds + five outer subject folds; threefold inner selection; R1 stimulus paths; separate no-stimulus development restriction',
        independent_final_test=False,all20_refit=False,new_neural_trials=0)
    output.mkdir(parents=True);write(output/'protocol.json',binding);records=[]
    def stamp(phase,**details):
        p=dict(status='running',task=m['task'],phase=phase,elapsed_seconds=time.monotonic()-started,
               remaining_seconds=max(0,deadline-time.monotonic()),**details)
        write(output/'progress.json',p);print('BACKGROUND_FIT '+json.dumps(p),flush=True)
    for grouping,mapping in groups.items():
        for fold in range(5):
            if time.monotonic()>=deadline:raise TimeoutError('Constrained fit budget; completed folds retained')
            folder=output/f'{grouping}_{fold}';folder.mkdir()
            train,_=partition(human,[],grouping,mapping,fold,False);held,_=partition(human,[],grouping,mapping,fold,True)
            training={v:partition(human,native[v],grouping,mapping,fold,False)[1] for v in eligible}
            emit=lambda phase,**details:stamp(phase,grouping=grouping,fold=fold,**details)
            selection=choose_inner(train,training,grouping,m['views'],eligible,k,deadline,emit,lambda name,value:write(folder/name,value))
            write(folder/'selection.json',selection)
            record=dict(grouping=grouping,fold=fold,status='converged',selection_sha256=sha(folder/'selection.json'),
                        training_rows_sha256=fingerprint(train),heldout_rows_sha256=fingerprint(held),models={})
            target=make_target(train,k);validation=make_target(held,k,target.norms)
            same=selection['selected_view']==reference and selection['selected_confidence']=='parametric'
            for name,v,kind in [('reference',reference,'parametric'),('selected',selection['selected_view'],selection['selected_confidence'])]:
                _,nf=partition(human,native[v],grouping,mapping,fold,False);_,nv=partition(human,native[v],grouping,mapping,fold,True)
                emit('outer_training_calibration',model=name,selected=m['views'][v]['id'],confidence=kind)
                cal=(record['models']['reference']['calibration'] if name=='selected' and same else
                     fast_observation.fit(target,make_native(nf,k),kind,refine=True,deadline=deadline,
                                          progress=lambda detail:emit('outer_training_calibration',model=name,**detail)))
                model=dict(view=v,view_spec=m['views'][v],confidence=kind,status=cal['status'],calibration=cal)
                if cal['status']=='converged':model['validation']=fast_observation.score(validation,make_native(nv,k),cal)
                else:record['status']='incomplete_or_nonconverged'
                record['models'][name]=model;write(folder/'result_partial.json',record)
            null=null_loss(validation,fit_null(train));null['time_quantile']=(null['DT_quantile']+null['RT_quantile'])/2
            record['noise_only_null']=null;records.append(record);write(folder/'result.json',record)
            write(output/'partial.json',dict(status='partial',binding=binding,folds=records))
    complete=len(records)==10 and all(r['status']=='converged' for r in records)
    result=dict(schema='nested_matched_coupling_human_fit_v1',task=m['task'],status='complete' if complete else 'incomplete_or_nonconverged',
        binding=binding,folds=records,goal_achieved=False,all20_refit=False,full_stimulus_evaluation=False,
        native_repeats_per_image=1,selection_is_nested=True,wall_seconds=time.monotonic()-started,
        technical_controls_are_development=True,fresh_control_confirmation_required=True)
    if complete:
        result['aggregate']={name:mean_scores([r['models'][name]['validation'] for r in records]) for name in ('reference','selected')}
        result['noise_only_null']=mean_scores([r['noise_only_null'] for r in records]);limits=read(benchmark)['thresholds_95']
        result['registered_human_bounds']=limits
        result['within_human_bounds']={key:result['aggregate']['selected'][key]<=limits[key] for key in ('choice_jsd','time_quantile','confidence_quantile')}
        result['selected_minus_reference']={key:result['aggregate']['selected'][key]-result['aggregate']['reference'][key] for key in METRICS}
    if sha(constraint)!=restriction['sha256']:raise ValueError('Technical restriction changed during fitting')
    write(output/'result.json',result);stamp('complete' if complete else 'needs_review');return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('bank-path','human-root','benchmark','constraint','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--seconds',type=float,default=2700);a=p.parse_args()
    from tools.cpu_fit_slots import reserve
    try:
        with reserve(ROOT.parent/'work/cpu_fit_slots',timeout=a.seconds):r=run(a.bank_path,a.human_root,a.benchmark,a.constraint,a.output,a.seconds)
    except Exception as exc:
        if not isinstance(exc,FileExistsError) and a.output.exists():write(a.output/'progress.json',dict(status='failed_or_incomplete',error=type(exc).__name__+': '+str(exc)))
        raise
    print(json.dumps(dict(status=r['status'],task=r['task'],goal_achieved=False)))
