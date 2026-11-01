"""Budgeted, two-process calibration of a verified full-current R1 bank.

No GPU calls, model selection or SNN training. The original registered folds,
observer and native choices are retained; prior historical fitting costs count.
"""
from __future__ import annotations
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
import argparse,json,subprocess,sys,threading,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,sha
from tools.kaggle_parallel_vision import write_json


def allowances_for(task,remaining):
    histogram=5.;parametric=15. if task=='3class' else 18.
    reserved=10*(histogram+parametric+4.)
    if remaining<reserved:
        raise ValueError('Full registered fit batch exceeds retained task budget')
    return dict(histogram=histogram,parametric=parametric,reserved=reserved)


def run(protocol_path,bank_path,budget_source,output):
    protocol_path,bank_path,budget_source,output=map(lambda p:Path(p).resolve(),
                                                (protocol_path,bank_path,budget_source,output))
    if output.exists():raise FileExistsError('Preserve every calibration batch; no implicit retry')
    protocol,bank,prior=map(read,(protocol_path,bank_path,budget_source))
    if (protocol['schema']!='pooled_human_fit_protocol_v1'
            or bank['schema']!='locked_trained_full_noisy_pilot_bank_v1' or bank['status']!='verified'
            or bank['cohort_sha256']!=protocol['dataset']['cohort_sha256']
            or not prior['all_40_fits_converged'] or prior['binding']['protocol_sha256']!=sha(protocol_path)):
        raise ValueError('Verified full-current bank, unchanged cohort/protocol and charged prior fits required')
    tasks={};remaining={};limits={}
    for task in ('3class','4class'):
        entry=next(e for e in bank['jobs'] if e['task']==task)
        if (entry['status']!='verified' or not entry['readout_eligible']
                or entry['full_pilot_coverage']['noisy_images']!=180*int(task[0])
                or entry['full_pilot_coverage']['native_repeats_per_image']!=1
                or sha(entry['endpoint_path'])!=entry['endpoint_sha256']):
            raise ValueError('Full aligned R1 image coverage and background eligibility required')
        tasks[task]=entry
        remaining[task]=float(prior['observed_fit_costs'][task]['retained_after_outer_process_charges'])
        limits[task]=allowances_for(task,remaining[task])
    claims=ROOT.parent/'work/pooled_fit_budget_claims'
    claims.mkdir(parents=True,exist_ok=True)
    claim=claims/(sha(budget_source)+'.json')
    # One immutable prior-charge proof cannot fund multiple independently
    # named runs. Keep the claim after failures for explicit cost review.
    with claim.open('x',encoding='utf-8') as stream:
        json.dump(dict(status='claimed',output=str(output),budget_source=str(budget_source),
                       budget_source_sha256=sha(budget_source),retained_before_run=remaining,
                       parent_pid=os.getpid()),stream,indent=2)
    output.mkdir(parents=True)
    plan=dict(schema='locked_full_pooled_fit_plan_v1',protocol_path=str(protocol_path),protocol_sha256=sha(protocol_path),
        bank_path=str(bank_path),bank_sha256=sha(bank_path),budget_source_path=str(budget_source),
        budget_source_sha256=sha(budget_source),retained_before_run=remaining,reservations=limits,
        tasks=list(tasks),groupings=['source','subject'],folds=list(range(5)),
        confidence=['histogram','parametric'],max_active_processes=2,goal_complete=False)
    write_json(output/'plan.json',plan)
    ledger=dict(schema='locked_full_pooled_fit_outer_ledger_v1',status='running',plan_path=str(output/'plan.json'),
        plan_sha256=sha(output/'plan.json'),protocol_sha256=sha(protocol_path),
        budget_source_path=str(budget_source),budget_source_sha256=sha(budget_source),retained_before_run=remaining,
        code_sha256={n:sha(ROOT/n) for n in ('tools/run_locked_pooled_fit.py','tools/fit_pooled_observation.py',
            'behavioral/research/pooled_observation.py','behavioral/research/pooled_protocol.py')},
        attempts=[],total_process_wall_seconds={t:0. for t in tasks},goal_complete=False,
        independent_final_test=False)
    lock=threading.Lock();write_json(output/'outer_ledger.json',ledger)
    def chain(task):
        entry=tasks[task]
        for grouping in ('source','subject'):
            for fold in range(5):
                for kind in ('histogram','parametric'):
                    seconds=limits[task][kind]
                    left=remaining[task]-ledger['total_process_wall_seconds'][task]
                    if left<seconds+2:
                        return dict(task=task,status='budget_exhausted_no_retry')
                    tag=f'{task}_{grouping}_{fold}_{kind}';dest=output/tag
                    allowance=output/(tag+'_allowance.json')
                    write_json(allowance,dict(schema='pooled_fit_allowance_v1',task=task,
                        protocol_sha256=sha(protocol_path),seconds_allowed=seconds,
                        retained_remaining_seconds=left,output=str(dest),
                        prior_charge_proof_path=str(budget_source),prior_charge_proof_sha256=sha(budget_source),
                        charged_in_this_batch_before_attempt=ledger['total_process_wall_seconds'][task]))
                    cmd=[sys.executable,'-X','utf8','-u',str(ROOT/'tools/fit_pooled_observation.py'),
                         '--protocol',str(protocol_path),'--allowance',str(allowance),
                         '--native',entry['endpoint_path'],'--bank-proof',str(bank_path),
                         '--output',str(dest),'--task',task,'--grouping',grouping,'--fold',str(fold),
                         '--confidence',kind,'--seconds',str(seconds),'--max-nfev','1000']
                    log=output/(tag+'.log');tick=time.monotonic();error=None
                    with log.open('w',encoding='utf-8') as stream:
                        try:
                            process=subprocess.run(cmd,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,
                                                   timeout=seconds+2,check=False)
                            returncode=process.returncode
                        except subprocess.TimeoutExpired:
                            returncode=-1;error='External calibration deadline; no retry'
                    elapsed=time.monotonic()-tick
                    result_path=dest/'result.json'
                    if not result_path.exists():
                        dest.mkdir(exist_ok=True)
                        f=protocol['tasks'][task]['folds'][grouping][fold]
                        write_json(result_path,dict(schema='pooled_mean_observation_fold_v1',status='failed',
                            error=error or 'Process ended before producing a result',charged_wall_seconds=elapsed,
                            binding=dict(task=task,grouping=grouping,fold=fold,confidence=kind,
                                dataset=protocol['dataset'],protocol_sha256=sha(protocol_path),
                                native_path=entry['endpoint_path'],native_sha256=entry['endpoint_sha256'],
                                native_proof_path=str(bank_path),native_proof_sha256=sha(bank_path),
                                allowance_path=str(allowance),allowance_sha256=sha(allowance),
                                train_signature=f['train_signature']),goal_complete=False))
                    result=read(result_path)
                    record=dict(task=task,grouping=grouping,fold=fold,confidence=kind,command=cmd,
                        returncode=returncode,external_error=error,process_wall_seconds=elapsed,
                        status=result['status'],result_path=str(result_path),result_sha256=sha(result_path),
                        log_path=str(log),log_sha256=sha(log))
                    with lock:
                        ledger['attempts'].append(record)
                        ledger['total_process_wall_seconds'][task]+=elapsed
                        write_json(output/'outer_ledger.json',ledger)
                        print('POOLED_CURRENT '+json.dumps(dict(task=task,grouping=grouping,fold=fold,
                            confidence=kind,status=result['status'],charged_seconds=ledger['total_process_wall_seconds'][task],
                            remaining_seconds=remaining[task]-ledger['total_process_wall_seconds'][task])),flush=True)
        return dict(task=task,status='all_attempts_finished')
    with ThreadPoolExecutor(max_workers=2) as pool:
        ledger['task_results']=list(pool.map(chain,tasks))
    ledger['status']='complete'
    ledger['retained_after_run']={t:remaining[t]-ledger['total_process_wall_seconds'][t] for t in tasks}
    ledger['valid_fits']=sum(r['status']=='converged' for r in ledger['attempts'])
    write_json(output/'outer_ledger.json',ledger)
    write_json(claim,dict(status='spent',output=str(output),budget_source=str(budget_source),
        budget_source_sha256=sha(budget_source),ledger_path=str(output/'outer_ledger.json'),
        ledger_sha256=sha(output/'outer_ledger.json'),retained_after_run=ledger['retained_after_run']))
    return ledger


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('protocol','bank','budget-source','output'):parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    result=run(args.protocol,args.bank,args.budget_source,args.output)
    print(json.dumps(dict(status=result['status'],fits=len(result['attempts']),valid=result['valid_fits'],
                          retained_after_run=result['retained_after_run'])))
