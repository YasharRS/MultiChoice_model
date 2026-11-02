"""Current-identity M0/M1 confidence calibration, TRAIN only, two CPU workers."""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[_n]='1'
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse,json,shutil,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,sha
from behavioral.pilot.observation import make_native
from behavioral.research.human_native_comparison import training_rows,native_rows
from behavioral.research.pooled_protocol import training_signature
from behavioral.research.pooled_observation import make_target,score
from behavioral.research.mean_confidence_transfer import fit,select
from tools.confidence_transfer_common import require,load_task,inner_partitions,signature,score_C
from tools.fit_human_bridge_native import binding
from tools.kaggle_parallel_vision import write_json


def worker(plan_path,task):
    from tools.cpu_fit_slots import reserve
    tick=time.monotonic();cpu=time.process_time();plan=read(plan_path);require(plan['registration']);reg=read(plan['registration']['path'])
    for n,h in reg['source_sha256'].items():
        if sha(ROOT/n)!=h:raise ValueError('Registered confidence fit source changed')
    output=Path(plan['output'])/task;output.mkdir();protocol,human,views=load_task(reg,task);k=int(task[0]);records=[]
    def progress(**d):
        if time.monotonic()-tick>reg['worker_watchdog_seconds']:raise TimeoutError('Confidence worker operational watchdog')
        p=dict(task=task,process_id=os.getpid(),elapsed_seconds=time.monotonic()-tick,**d)
        write_json(output/'progress.json',p);print('MEAN_CONFIDENCE '+json.dumps(p),flush=True)
    try:
      with reserve(ROOT.parent/'work/cpu_fit_slots',timeout=60):
        for grouping in ('source','subject'):
          for fold in protocol['tasks'][task]['folds'][grouping]:
            name=f"{grouping}_{fold['fold']}";train=training_rows(human,fold,grouping)
            for arm in ('reference','pipeline'):
                view=views[name,arm];folder=output/name/arm;folder.mkdir(parents=True)
                nf=native_rows(view['native'],fold,grouping);neural=make_native(nf,k)
                target=make_target(train,k,norms=fold['norms'])
                if score(target,neural,view['old_calibration'])!=view['old_calibration']['training']:
                    raise ValueError('Frozen old TRAIN time/confidence replay differs')
                if view['reference_fallback']:
                    source=output/name/'reference/TRAIN_result.json';require(binding(source))
                    record=dict(task=task,context=name,arm=arm,status='reused_reference_exactly',reference_result=binding(source),
                        old_TRAIN_result=view['old_TRAIN_result'],native_signature=signature(nf),training_signature=fold['train_signature'],held_evaluation_performed=False)
                    write_json(folder/'TRAIN_result.json',record);records.append(binding(folder/'TRAIN_result.json'));continue
                record=dict(task=task,context=name,arm=arm,status='running',native_signature=signature(nf),training_signature=fold['train_signature'],
                    old_TRAIN_result=view['old_TRAIN_result'],inner=[],held_evaluation_performed=False)
                cv={'M0':[],'M1':[]};field='source_id' if grouping=='source' else 'subject_id'
                for inner in inner_partitions(train,grouping,k):
                    itr=[r for r in train if r[field] in inner['train_ids']];iva=[r for r in train if r[field] in inner['validation_ids']]
                    def nt(ids):return [r for r in nf if r['source_id'] in ids] if grouping=='source' else nf
                    trn=make_native(nt(inner['train_ids']),k);van=make_native(nt(inner['validation_ids']),k)
                    # A fixed100point scale avoids deriving inner-validation outcome scales.
                    norms=dict(fold['norms'],C=100.);trt=make_target(itr,k,norms=norms);vat=make_target(iva,k,norms=norms)
                    cell=dict(partition=inner,training_signature=training_signature(itr),validation_signature=training_signature(iva),
                        native_training_signature=signature(nt(inner['train_ids'])),native_validation_signature=signature(nt(inner['validation_ids'])),models={})
                    m0=None
                    for family in ('M0','M1'):
                        update=lambda d:progress(context=name,arm=arm,inner=inner['fold'],**d)
                        m=fit(trt,trn,family,attempt_seconds=reg['attempt_watchdog_seconds'],max_nfev=reg['maximum_evaluations'],m0=m0,progress=update)
                        if family=='M0':m0=m
                        path=folder/f"inner{inner['fold']}_{family}.json";write_json(path,m)
                        scored=score_C(vat,van,m) if m['status']=='converged' else None
                        cell['models'][family]=dict(fit=binding(path),validation=scored)
                        cv[family].append(scored['selection_error_fraction'] if scored is not None else None)
                    record['inner'].append(cell);write_json(folder/'TRAIN_result.json',record)
                numeric={family:[v if v is not None else float('nan') for v in values] for family,values in cv.items()}
                chosen=select(numeric,reg['selection_tolerance_fraction']);record['inner_selection']=chosen;record['inner_scores']=cv
                full={};norms=dict(fold['norms'],C=100.);target=make_target(train,k,norms=norms)
                for family in (('M0','M1') if chosen=='M1' else ('M0',) if chosen=='M0' else ()):
                    update=lambda d:progress(context=name,arm=arm,inner='all_outer_TRAIN',**d)
                    m=fit(target,neural,family,attempt_seconds=reg['attempt_watchdog_seconds'],max_nfev=reg['maximum_evaluations'],m0=full.get('M0'),progress=update)
                    full[family]=m;path=folder/(family+'_fullTRAIN.json');write_json(path,m)
                if chosen in full and full[chosen]['status']=='converged':final=chosen
                elif full.get('M0',{}).get('status')=='converged':final='M0'
                else:final='old_gap'
                record.update(status='TRAIN_confidence_selection_locked',selected=final,full_models={f:binding(folder/(f+'_fullTRAIN.json')) for f in full},
                    fallback_rule='Invalidinnercomparison=>oldgap;failedselectedfullM1=>validM0elseoldgap',
                    conditional_observer_CV_not_full_head_retraining=True,choices_and_old_DT_RT_unchanged=True)
                write_json(folder/'TRAIN_result.json',record);records.append(binding(folder/'TRAIN_result.json'))
                progress(context=name,arm=arm,phase='outer_context_TRAIN_locked',selected=final,contexts_complete=len(records),contexts_total=20)
        status='TRAIN_confidence_bank_locked'
    except Exception as exc:
        status='failed_or_incomplete';error=type(exc).__name__+': '+str(exc)
    result=dict(status=status,task=task,records=records,actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
        held_evaluation_performed=False,human_fit_accepted=False,goal_complete=False)
    if status=='failed_or_incomplete':result['error']=error
    write_json(output/'TRAIN_task.json',result);return result


def run(registration,output):
    registration,output=Path(registration).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Inspect liveness/results; never duplicate completed or active fit')
    reg=read(registration)
    for key in ('protocol','legacy_scope_review','TRAIN_support','authorization'):require(reg[key])
    for spec in reg['prior_ledgers']:require(spec)
    for n,h in reg['source_sha256'].items():
        if sha(ROOT/n)!=h:raise ValueError('Registered source changed')
    if shutil.disk_usage(ROOT.anchor).free<reg['output_forecast_bytes']+reg['save_reserve_bytes']:raise OSError('Confidence output/save forecast does not fit')
    output.mkdir();plan=dict(registration=binding(registration),output=str(output),maximum_fit_processes=2,threads_per_process=1,
        held_evaluation_performed=False,source_sha256=reg['source_sha256']);write_json(output/'plan.json',plan)
    controller=dict(status='running_TRAIN_only',pid=os.getpid(),plan=binding(output/'plan.json'),
        command=[sys.executable,*sys.argv],goal_complete=False);write_json(output/'controller.json',controller)
    def one(task):
        tick=time.monotonic();log=output/(task+'.log')
        with log.open('x',encoding='utf-8') as f:
            try:code=subprocess.run([sys.executable,'-X','utf8','-u',__file__,'--worker-plan',str(output/'plan.json'),'--task',task],
                cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,timeout=reg['worker_watchdog_seconds']+60).returncode
            except subprocess.TimeoutExpired:code=-1
        path=output/task/'TRAIN_task.json';r=read(path) if path.exists() else {}
        return dict(task=task,returncode=code,result=binding(path) if path.exists() else None,actual_process_seconds=r.get('actual_process_seconds'),
            charged_wall_seconds=time.monotonic()-tick,log=binding(log))
    with ThreadPoolExecutor(max_workers=2) as pool:attempts=list(pool.map(one,reg['tasks']))
    ledger=dict(status='TRAIN_attempts_terminal',plan=binding(output/'plan.json'),attempts=attempts,
        prior_ledgers=reg['prior_ledgers'],all_prior_costs_retained=True,held_evaluation_performed=False,
        independent_TRAIN_review_required_before_held=True,human_fit_accepted=False,goal_complete=False)
    write_json(output/'outer_ledger.json',ledger);controller.update(status='TRAIN_attempts_terminal',ledger=binding(output/'outer_ledger.json'))
    write_json(output/'controller.json',controller);return ledger


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--registration',type=Path);p.add_argument('--output',type=Path)
    p.add_argument('--worker-plan',type=Path);p.add_argument('--task',choices=('3class','4class'));a=p.parse_args()
    r=worker(a.worker_plan,a.task) if a.worker_plan else run(a.registration,a.output);print(json.dumps(dict(status=r['status'])))
    raise SystemExit(2 if r['status']=='failed_or_incomplete' else 0)
