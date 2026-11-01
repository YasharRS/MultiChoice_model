"""Two single-thread local chains; four frozen SNNs, identical visual TRAIN CV.

Requires a fully collected independent four-case proof before any fit starts.
No remote submission, SNN learning, TEST scoring or human calibration occurs.
"""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from threadpoolctl import threadpool_limits
from behavioral.pilot.common import read,write,sha
from tools.cpu_fit_slots import reserve
from tools.fit_paired_learning_connectors import run as fit
from tools.review_paired_learning_connectors import review

CASES=('original','physical_initial','sg','class_stdp')


def nominate(cases):
    if set(cases)!=set(CASES) or any(c['status']!='verified' for c in cases.values()):
        raise ValueError('All four independent case reviews are required before nomination')
    best=max(c['metrics']['noisy_balanced_accuracy'] for c in cases.values())
    close=[c for c in CASES if cases[c]['metrics']['noisy_balanced_accuracy']>=best-.01-1e-12]
    return min(close,key=lambda c:(-min(cases[c]['metrics']['noisy_recall']),
        -cases[c]['metrics']['noisy_balanced_accuracy'],CASES.index(c)))


def compare(proof,output,seconds=2700):
    proof,output=Path(proof).resolve(),Path(output).resolve()
    p=read(proof)
    if (p.get('schema')!='verified_paired_learning_SNN_cases_v1' or p.get('status')!='verified'
            or p.get('task')!='3class' or set(p['cases'])!=set(CASES)
            or p.get('verifier_sha256')!=sha(ROOT/'tools/collect_paired_learning_cache.py')
            or p.get('extracted_rows')!=7380 or p.get('case_feature_rows')!=29520
            or p.get('human_data_used') is not False):
        raise ValueError('Complete independently verified four-case frozen feature bank required')
    if output.exists():raise FileExistsError('Keep every paired comparison and partial attempt')
    if not 0<seconds<=2700:raise ValueError('One retained local comparison budget at most45minutes')
    output.mkdir(parents=True)
    started=time.monotonic();deadline=started+seconds;results={};failures={}
    code={name:sha(ROOT/name) for name in ('bridge/paired_learning_data.py',
        'bridge/cumulative_kernel.py','tools/fit_paired_learning_connectors.py',
        'tools/review_paired_learning_connectors.py','tools/compare_paired_learning_connectors.py')}
    write(output/'protocol.json',dict(schema='paired_learning_conditional_TRAIN_comparison_v1',
        task='3class',cases=list(CASES),case_identities=p['cases'],proof=str(proof),proof_sha256=sha(proof),
        source_code=code,budget_seconds=seconds,worker_chains=2,threads_per_chain=1,
        outer_source_folds=5,inner_source_folds=3,seed=0,
        selection='Worst class recall within1point of best noisy TRAIN BA; then BA and registered case order',
        checkpoint_conditioned_CV=True,checkpoint_nomination_not_nested=True,
        no_TEST_selection=True,human_data_used=False,snn_training=False,wang_simulated=False,
        human_fit_accepted=False,goal_complete=False))

    def chain(case):
        folder=output/case
        def stamp(phase,**details):
            write(output/(case+'_stage.json'),dict(case=case,phase=phase,
                elapsed_seconds=time.monotonic()-started,remaining_seconds=max(0,deadline-time.monotonic()),**details))
        try:
            def waiting():
                stamp('waiting_for_local_CPU_slot')
            with reserve(ROOT.parent/'work/cpu_fit_slots',timeout=max(.01,deadline-time.monotonic()),on_wait=waiting):
                for name,digest in code.items():
                    if sha(ROOT/name)!=digest:raise ValueError('Registered paired comparison source changed')
                remaining=deadline-time.monotonic()
                if remaining<=180:raise TimeoutError('Insufficient remaining budget for a new complete case')
                stamp('nested_visual_TRAIN_fit')
                # Two chains share this one deadline, not four reset budgets.
                result=fit(proof,case,folder,seconds=min(1200,remaining-120))
                if result['status']!='complete':raise ValueError('Incomplete nested fit excluded; no automatic retry')
                stamp('independent_context_prediction_selection_replay')
                checked=review(folder,output/(case+'_review'),deadline=deadline-10)
                if checked['status']!='verified' or checked['case_identity']!=p['cases'][case]:
                    raise ValueError('Physical learning identity or independent replay differs')
                stamp('complete_verified')
                return dict(status='verified',identity=checked['case_identity'],metrics=checked['nested_metrics'],
                    study=str(folder),review=str(output/(case+'_review/comparison.json')),
                    review_sha256=sha(output/(case+'_review/comparison.json')),
                    mapping=str(folder/'model.npz'),mapping_sha256=checked['model_sha256'])
        except Exception as exc:
            failure=dict(status='incomplete_or_failed',error=type(exc).__name__+': '+str(exc))
            stamp('stopped_without_retry',**failure)
            return failure

    with threadpool_limits(limits=1),ThreadPoolExecutor(max_workers=2) as pool:
        futures={pool.submit(chain,c):c for c in CASES}
        for future in as_completed(futures):
            case=futures[future];result=future.result()
            (results if result['status']=='verified' else failures)[case]=result
            write(output/'progress.json',dict(status='running',phase='paired_learning_TRAIN_comparison',
                complete_cases=list(results),failed_cases=failures,total_cases=4,
                elapsed_seconds=time.monotonic()-started,remaining_seconds=max(0,deadline-time.monotonic())))
    folds=None
    for case in CASES:
        if case not in results:continue
        value=read(output/case/'source_folds.json')
        if folds is not None and folds!=value:raise ValueError('Learning cases used different source folds/order')
        folds=value
    complete=len(results)==4 and not failures
    report=dict(schema='paired_learning_conditional_TRAIN_comparison_v1',status='complete' if complete else 'incomplete',
        task='3class',cases=results,failures=failures,proof_sha256=sha(proof),source_code=code,
        nominated_for_Wang_diagnosis=nominate(results) if complete else None,
        checkpoint_conditioned_internal_CV=True,TEST_or_human_data_used=False,
        snn_training=False,wang_simulated=False,human_fit_accepted=False,goal_complete=False,
        wall_seconds=time.monotonic()-started,budget_seconds=seconds)
    write(output/'comparison.json',report);write(output/'progress.json',report)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('proof','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--seconds',type=float,default=2700);a=p.parse_args()
    r=compare(a.proof,a.output,a.seconds)
    print({k:r[k] for k in ('status','nominated_for_Wang_diagnosis','wall_seconds')},flush=True)
