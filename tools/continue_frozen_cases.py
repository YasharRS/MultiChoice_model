"""Continue preserved SNN-case fits with bounded-memory, serialized review.

This changed local recovery never re-extracts features, trains the SNN, submits
a Kaggle notebook, changes fit equations, or overwrites a previous attempt.
"""
from pathlib import Path
import argparse,json,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write,sha
from tools.visual_memory_slot import reserve

CASES=('original','physical_initial','trained')


def continue_cases(previous,output,python,seconds=2700):
    previous,output,python=map(lambda p:Path(p).resolve(),(previous,output,python))
    if output.exists():raise FileExistsError('Keep previous and recovery analyses independently')
    proof=previous/'verified/comparison.json';cache=read(proof);task=cache['task']
    if cache['status']!='verified' or cache['schema']!='verified_frozen_SNN_cases_v1':raise ValueError('Verified full case cache required')
    output.mkdir(parents=True);marker=output/'progress.json'
    binding=dict(schema='memory_bounded_visual_recovery_v1',previous=str(previous),verified_cache=str(proof),cache_sha256=sha(proof),
        reviewer_sha256=sha(ROOT/'tools/review_frozen_case_streamed.py'),producer_sha256=sha(ROOT/'tools/fit_frozen_case_connectors.py'),
        reader_sha256=sha(ROOT/'bridge/frozen_case_data.py'),previous_local_stage_conservative_charge_seconds=2700,
        new_local_recovery_cap_seconds=seconds,prior_failed_or_interrupted_attempts_excluded=False,
        scientific_equations_and_tolerances_unchanged=True,memory_strategy='One heavy visual worker;64image-block numerical replay',
        snn_training=False,new_GPU_jobs=0,human_data_used=False)
    write(output/'protocol.json',binding);last=[0.]
    def stamp(phase,**detail):
        value=dict(status='running',task=task,phase=phase,**detail);write(marker,value)
        print('MATCHED_CASE_RECOVERY '+json.dumps(value),flush=True)
    def waiting():
        if time.monotonic()-last[0]>10:
            stamp('queued_for_visual_memory_slot',process_waiting_not_numerical_progress=True);last[0]=time.monotonic()
    try:
        with reserve(ROOT.parent/'work/visual_memory_slot',timeout=5400,on_wait=waiting):
            started=time.monotonic();deadline=started+seconds;results={};assignment=None
            for case in CASES:
                if sha(proof)!=binding['cache_sha256']:raise ValueError('Verified case data changed')
                study=previous/case;existing=study/'comparison.json'
                reused=existing.is_file() and read(existing).get('status')=='complete'
                if not reused:
                    remaining=deadline-time.monotonic()
                    if remaining<180:raise TimeoutError('Recovery cap reached; completed cases preserved')
                    study=output/case;stamp('matched_case_nested_visual_TRAIN',case=case,remaining_seconds=remaining)
                    subprocess.run([str(python),str(ROOT/'tools/fit_frozen_case_connectors.py'),
                        '--proof',str(proof),'--case',case,'--output',str(study),'--seconds',str(remaining-120)],
                        check=True,timeout=remaining-60)
                    if read(study/'comparison.json')['status']!='complete':raise ValueError('Incomplete case fit excluded')
                candidates=[previous/(case+'_streamed_review/comparison.json'),previous/(case+'_review/comparison.json')]
                checked=next((p for p in candidates if p.is_file() and read(p).get('status')=='verified'
                              and read(p).get('comparison_sha256')==sha(study/'comparison.json')),None)
                if checked is None:
                    destination=output/(case+'_review');stamp('independent_memory_bounded_replay',case=case,
                        reused_completed_fit=reused,remaining_seconds=deadline-time.monotonic())
                    subprocess.run([str(python),str(ROOT/'tools/review_frozen_case_streamed.py'),
                        '--study',str(study),'--output',str(destination)],check=True,timeout=max(1,deadline-time.monotonic()))
                    checked=destination/'comparison.json'
                review=read(checked)
                if review['status']!='verified' or review['case_identity']!=cache['cases'][case] or review['contexts_replayed']!=41:
                    raise ValueError('Incomplete case or wrong physical identity after replay')
                folds=read(study/'source_folds.json')
                if assignment is not None and folds!=assignment:raise ValueError('Matched cases used different source splits')
                assignment=folds
                results[case]=dict(study=str(study),review=str(checked),review_sha256=sha(checked),reused_completed_fit=reused,
                    identity=cache['cases'][case],metrics=review['nested_metrics'],mapping=review['model_path'],mapping_sha256=review['model_sha256'])
                write(output/'partial_cases.json',results)
            best=max(v['metrics']['noisy_balanced_accuracy'] for v in results.values())
            close=[c for c in CASES if results[c]['metrics']['noisy_balanced_accuracy']>=best-.01-1e-12]
            nominated=min(close,key=lambda c:(-min(results[c]['metrics']['noisy_recall']),-results[c]['metrics']['noisy_balanced_accuracy'],CASES.index(c)))
            result=dict(schema='matched_fixed_SNN_case_readout_comparison_v1',status='complete',task=task,cases=results,
                nominated_for_further_diagnosis=nominated,checkpoint_conditioned_internal_readout_CV=True,
                test_used_for_selection=False,human_fit_accepted=False,wang_simulated=False,goal_complete=False,
                previous_attempt_preserved=str(previous),memory_bounded_recovery=True,wall_seconds=time.monotonic()-started)
            write(output/'comparison.json',result);stamp('matched_case_recovery_complete',nominated=nominated)
            value=read(marker);value['status']='complete';write(marker,value);return result
    except Exception as exc:
        write(marker,dict(status='needs_review',task=task,phase='stopped_without_retry',error=type(exc).__name__+': '+str(exc),goal_complete=False))
        raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('previous','output','python'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--seconds',type=float,default=2700);a=p.parse_args()
    if not 0<a.seconds<=2700:raise ValueError('At most45minutes for this changed local recovery')
    r=continue_cases(a.previous,a.output,a.python,a.seconds)
    print(json.dumps({key:r[key] for key in ('status','task','nominated_for_further_diagnosis')}))
