"""Fit one native-only transfer correction under original ownTRAIN scopes."""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[_n]='1'
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse,json,shutil,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,sha
from behavioral.research.onpolicy_native_link import fit,nll
from behavioral.research.neural_transfer_cv import scope_indices,partitions,split_indices,balanced_weights,qualify
from tools.confidence_transfer_common import require
from tools.fit_human_bridge_native import binding
from tools.kaggle_parallel_vision import write_json


def worker(plan_path,task):
    from tools.cpu_fit_slots import reserve
    tick=time.monotonic();cpu=time.process_time();plan=read(plan_path);require(plan['registration']);reg=read(plan['registration']['path'])
    for name,h in reg['source_sha256'].items():
        if sha(ROOT/name)!=h:raise ValueError('Registered native calibration source changed')
    require(plan['inputs']);inp=read(plan['inputs']['path']);spec=inp['tasks'][task]
    require(spec['arrays']);require(spec['metadata']);require(reg['protocol'])
    a=np.load(spec['arrays']['path']);metadata=read(spec['metadata']['path']);protocol=read(reg['protocol']['path'])
    out=Path(plan['output'])/task;out.mkdir();records=[];k=int(task[0]);attempts=0
    def progress(**d):
        if time.monotonic()-tick>reg['worker_watchdog_seconds']:raise TimeoutError('Native calibration worker watchdog')
        p=dict(task=task,pid=os.getpid(),elapsed_seconds=time.monotonic()-tick,attempts=attempts,**d)
        write_json(out/'progress.json',p);print('NATIVE_TRANSFER '+json.dumps(p),flush=True)
    def train(ids,family,base):
        nonlocal attempts
        ids=np.array([i for i in ids if metadata[i]['choice_unique']],int);w=balanced_weights(metadata,ids)
        m=fit(a['early'][ids],a['full'][ids],a['amplitude'][ids],a['choice'][ids],w,family,baseline=base,watchdog=reg['attempt_watchdog_seconds']);attempts+=1
        return m
    def score(m,ids):
        ids=np.array([i for i in ids if metadata[i]['choice_unique']],int)
        return nll(m,a['early'][ids],a['full'][ids],a['amplitude'][ids],a['choice'][ids],balanced_weights(metadata,ids)) if m['status']=='converged' else None
    try:
      with reserve(ROOT.parent/'work/cpu_fit_slots',timeout=60):
        for grouping in ('source','subject'):
          for fold in protocol['tasks'][task]['folds'][grouping]:
            name=f"{grouping}_{fold['fold']}";ids=scope_indices(metadata,name,grouping,fold['train_ids'])
            folder=out/name;folder.mkdir();cells=[];scores=[]
            for axis in ('source','stream'):
              for part in partitions(metadata,ids,axis,k):
                ti=split_indices(metadata,ids,part,True);vi=split_indices(metadata,ids,part,False)
                models={};values={}
                for family in ('full','drive_time'):
                    if family=='drive_time' and models['full']['status']!='converged':
                        m=dict(status='not_attempted_invalid_baseline',family=family)
                    else:m=train(ti,family,models.get('full'))
                    models[family]=m;p=folder/f"{axis}_{part['fold']}_{family}.json";write_json(p,m);values[family]=score(m,vi)
                cells.append(dict(partition=part,models={f:binding(folder/f"{axis}_{part['fold']}_{f}.json") for f in models},validation=values))
                scores.append(dict(axis=axis,fold=part['fold'],**values));progress(context=name,axis=axis,fold=part['fold'])
            full={}
            for family in ('full','drive_time'):
                m=train(ids,family,full.get('full')) if family=='full' or full['full']['status']=='converged' else dict(status='not_attempted_invalid_baseline',family=family)
                full[family]=m;write_json(folder/(family+'_ownTRAIN.json'),m)
            gate=qualify(scores,reg['minimum_relative_gain'],reg['required_fold_wins'])
            chosen='drive_time' if gate['qualified'] and full['drive_time']['status']=='converged' else 'full' if full['full']['status']=='converged' else None
            result=dict(task=task,context=name,grouping=grouping,status='native_calibration_terminal',own_human_TRAIN_signature=fold['train_signature'],
                all_scoped_native_paths=len(ids),unique_conditional_paths=int(sum(metadata[i]['choice_unique'] for i in ids)),
                allowed_head_contexts=sorted({metadata[i]['head_context'] for i in ids}),cells=cells,gate=gate,selected=chosen,
                full_models={f:binding(folder/(f+'_ownTRAIN.json')) for f in full},human_outcomes_used=False,
                fixed_head_conditional_native_CV_not_nested_human_fit=True,actual_full_Wang_confirmation_required=True)
            write_json(folder/'result.json',result);records.append(binding(folder/'result.json'));progress(context=name,phase='context_complete',selected=chosen,contexts_complete=len(records))
        status='native_calibrations_terminal'
    except Exception as exc:status='failed_or_incomplete';error=type(exc).__name__+': '+str(exc)
    result=dict(status=status,task=task,records=records,attempts=attempts,actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
        human_outcomes_used=False,new_native_paths=0,human_fit_accepted=False,goal_complete=False)
    if status=='failed_or_incomplete':result['error']=error
    write_json(out/'task_result.json',result);return result


def run(registration,inputs,output):
    registration,inputs,output=map(lambda p:Path(p).resolve(),(registration,inputs,output))
    if output.exists():raise FileExistsError('Never duplicate an existing calibration attempt')
    reg=read(registration)
    for key in ('TRAIN_trigger','protocol','authorization','prior_ledger'):require(reg[key])
    for n,h in reg['source_sha256'].items():
        if sha(ROOT/n)!=h:raise ValueError('Registered native source changed')
    manifest=read(inputs)
    require(reg['input_registration'])
    if manifest['registration']!=reg['input_registration']:raise ValueError('Prepared input belongs to a different registration')
    require(reg['input_preflight']);preflight=read(reg['input_preflight']['path'])
    if preflight['status']!='verified' or preflight['inputs']!=binding(inputs):raise ValueError('Independent full input proof required before fitting')
    if shutil.disk_usage(ROOT.anchor).free<reg['fit_output_forecast_bytes']+reg['save_reserve_bytes']:raise OSError('Native fit/save reserve forecast does not fit')
    output.mkdir();plan=dict(registration=binding(registration),inputs=binding(inputs),output=str(output),max_fit_processes=2,threads_per_process=1)
    write_json(output/'plan.json',plan);controller=dict(status='running',pid=os.getpid(),command=[sys.executable,*sys.argv],plan=binding(output/'plan.json'))
    write_json(output/'controller.json',controller)
    def one(task):
        log=output/(task+'.log');start=time.monotonic()
        with log.open('x',encoding='utf-8') as f:
            try:code=subprocess.run([sys.executable,'-X','utf8','-u',__file__,'--worker-plan',str(output/'plan.json'),'--task',task],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,timeout=reg['worker_watchdog_seconds']+60).returncode
            except subprocess.TimeoutExpired:code=-1
        p=output/task/'task_result.json';d=read(p) if p.exists() else {}
        return dict(task=task,returncode=code,result=binding(p) if p.exists() else None,actual_process_seconds=d.get('actual_process_seconds'),charged_wall_seconds=time.monotonic()-start,log=binding(log))
    with ThreadPoolExecutor(max_workers=2) as pool:attempts=list(pool.map(one,('3class','4class')))
    ledger=dict(status='native_calibration_attempts_terminal',plan=binding(output/'plan.json'),attempts=attempts,prior_ledger=reg['prior_ledger'],
        all_prior_costs_retained=True,human_outcomes_used=False,independent_review_required_before_promotion=True,human_fit_accepted=False,goal_complete=False)
    write_json(output/'outer_ledger.json',ledger);controller.update(status='terminal',ledger=binding(output/'outer_ledger.json'));write_json(output/'controller.json',controller);return ledger


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--registration',type=Path);p.add_argument('--inputs',type=Path);p.add_argument('--output',type=Path);p.add_argument('--worker-plan',type=Path);p.add_argument('--task',choices=('3class','4class'));a=p.parse_args()
    r=worker(a.worker_plan,a.task) if a.worker_plan else run(a.registration,a.inputs,a.output)
    print(json.dumps(dict(status=r['status'])));raise SystemExit(2 if r['status']=='failed_or_incomplete' else 0)
