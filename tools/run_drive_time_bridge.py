"""Matched full/drive-time connector learning on original human TRAIN only."""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[_n]='1'
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse,json,shutil,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,sha
from behavioral.research.drive_time_bridge import fit,probabilities
from behavioral.research.human_spike_bridge import choice_summary
from tools.confidence_transfer_common import require
from tools.fit_human_bridge_native import binding
from tools.kaggle_parallel_vision import write_json


def progress_record(task,pid,worker_elapsed,attempts,details):
    detail=dict(details)
    if 'elapsed_seconds' in detail:detail['attempt_elapsed_seconds']=detail.pop('elapsed_seconds')
    record=dict(task=task,pid=pid,elapsed_seconds=worker_elapsed,attempts=attempts)
    if record.keys()&detail.keys():raise ValueError('Progress details cannot overwrite worker counters')
    record.update(detail);return record


def diagnostic(phi,w,d,scale,beta):
    p=probabilities(phi,w,d,scale,beta);out=np.zeros((len(p),p.shape[1]+2));raw=np.maximum(np.asarray(phi).reshape(-1,phi.shape[-1])@w,0).reshape(phi.shape[:2]+(w.shape[1],))
    zero=raw.sum((1,2))==0;tie=~zero&((p==p.max(1,keepdims=True)).sum(1)>1);good=~zero&~tie
    out[good,:p.shape[1]]=p[good];out[tie,-2]=1;out[zero,-1]=1
    return raw,out


def worker(plan_path,task):
    from tools.cpu_fit_slots import reserve
    tick=time.monotonic();cpu=time.process_time();controller=read(plan_path);require(controller['registration']);reg=read(controller['registration']['path'])
    for n,h in reg['source_sha256'].items():
        if sha(ROOT/n)!=h:raise ValueError('Bound connector source changed')
    require(controller['inputs']);manifest=read(controller['inputs']['path']);require(manifest['tasks'][task]);plan=read(manifest['tasks'][task]['path']);f=plan['features'];k=len(f['classes'])
    for key in ('phi','clean_phi','prior'):require(f[key])
    phi=np.load(f['phi']['path'],mmap_mode='r');clean=np.load(f['clean_phi']['path'],mmap_mode='r');prior=np.load(f['prior']['path']);d=np.array(f['lengths_s'])
    labels=np.array([s['label'] for s in f['samples']]);noise=np.array([s['noise_level'] for s in f['samples']]);out=Path(controller['output'])/task;out.mkdir();records=[];attempts=0
    def progress(**v):
        if time.monotonic()-tick>reg['worker_watchdog_seconds']:raise TimeoutError('Connector worker operational save watchdog')
        p=progress_record(task,os.getpid(),time.monotonic()-tick,attempts,v);write_json(out/'progress.json',p);print('DRIVE_TIME_BRIDGE '+json.dumps(p),flush=True)
    try:
      with reserve(ROOT.parent/'work/cpu_fit_slots',timeout=60):
        for c in plan['contexts']:
            require(c['targets']);require(c['warm_model'])
            with np.load(c['targets']['path']) as z:counts=z['full']
            with np.load(c['warm_model']['path']) as z:old=z['weights']
            for family in ('full','drive_time'):
                folder=out/c['name']/family;folder.mkdir(parents=True);require(c['links'][family]);beta=read(c['links'][family]['path'])['coefficients'];trials=[]
                for j,start in enumerate([prior,old]):
                    def update(v,w):
                        progress(context=c['name'],family=family,start=j,phase='human_TRAIN_connector_fit',**v);np.savez_compressed(folder/f'start{j}_checkpoint.npz',weights=w)
                    record,w=fit(phi,counts,prior,start,c['alpha'],d,c['scale_hz'],beta,seconds=reg['attempt_watchdog_seconds'],progress=update);attempts+=1
                    np.savez_compressed(folder/f'start{j}_weights.npz',weights=w,initial_weights=start)
                    record.update(start_index=j,weights=binding(folder/f'start{j}_weights.npz'));write_json(folder/f'start{j}_result.json',record);trials.append(record)
                eligible=[i for i,t in enumerate(trials) if t['status']=='converged'];chosen=None
                if eligible:
                    best=min(trials[i]['loss'] for i in eligible);chosen=min(i for i in eligible if trials[i]['loss']<=best+1e-12)
                result=dict(context=c['name'],task=task,family=family,status='converged' if chosen is not None else 'invalid_all_starts',attempts=[binding(folder/f'start{j}_result.json') for j in range(2)],selected_start=chosen,
                    ownTRAIN_signature=c['train_signature'],alpha=c['alpha'],scale_anchor=c['scale_anchor'],positive_scale95=c['positive_scale95'],scale_hz=c['scale_hz'],
                    frozen_native_link=c['links'][family],native_Wang_simulated=False,held_human_outcomes_evaluated=False)
                if chosen is not None:
                    with np.load(trials[chosen]['weights']['path']) as z:w=z['weights']
                    raw,p=diagnostic(phi,w,d,c['scale_hz'],beta);_,basep=diagnostic(phi,prior,d,c['scale_hz'],beta)
                    new=choice_summary(counts,p,labels,noise);reference=choice_summary(counts,basep,labels,noise)
                    newclean=np.maximum(clean.reshape(-1,256)@w,0);positive=newclean[newclean>0];head95=float(np.quantile(positive,.95)) if len(positive) else 0.
                    maximum=float(max(raw.max(),newclean.max())*c['scale_hz']*.0001)
                    np.savez_compressed(folder/'model.npz',weights=w)
                    np.savez_compressed(folder/'evidence.npz',evidence=raw,predicted_conditional_diagnostic=p)
                    unique=float(np.average(p[np.flatnonzero(counts.sum(1)>0),:k].sum(1)>0,weights=counts[counts.sum(1)>0].sum(1)))
                    gate=bool(maximum<1 and new['choice_jsd']<=reference['choice_jsd']+1e-12 and new['accuracy_mae']<=reference['accuracy_mae']+1e-12 and new['argmax_balanced_accuracy']>1/k and min(new['recall'])>0 and unique>=.8)
                    result.update(model=binding(folder/'model.npz'),evidence=binding(folder/'evidence.npz'),TRAIN_diagnostic=new,visual_reference_TRAIN_diagnostic=reference,
                        maximum_Poisson_step_probability=maximum,physical_domain_valid=maximum<1,raw_evidence_unique_fraction=unique,
                        new_head_clean95_DIAGNOSTIC_NOT_USED=head95,preliminary_TRAIN_probe_eligible=gate,
                        no_claim_of_inner_human_CV=True,regularizer_reused_exactly_no_new_hyperparameter_search=True)
                write_json(folder/'result.json',result);records.append(binding(folder/'result.json'));progress(context=c['name'],family=family,phase='context_family_terminal',contexts_complete=len(records),contexts_total=20)
        status='connector_attempts_terminal'
    except Exception as exc:status='failed_or_incomplete';error=type(exc).__name__+': '+str(exc)
    result=dict(task=task,status=status,records=records,attempts=attempts,actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
        held_human_outcomes_evaluated=False,new_native_paths=0,human_fit_accepted=False,goal_complete=False)
    if status=='failed_or_incomplete':result['error']=error
    write_json(out/'task_result.json',result);return result


def run(registration,inputs,output):
    registration,inputs,output=map(lambda p:Path(p).resolve(),(registration,inputs,output))
    if output.exists():raise FileExistsError('Never duplicate an active or terminal connector attempt')
    reg=read(registration)
    for key in ('input_registration','input_preflight','authorization','prior_ledger'):require(reg[key])
    for n,h in reg['source_sha256'].items():
        if sha(ROOT/n)!=h:raise ValueError('Registered connector source changed')
    if read(inputs)['registration']!=reg['input_registration'] or read(reg['input_preflight']['path'])['inputs']!=binding(inputs):raise ValueError('Exact independently checked inputs required')
    if read(reg['input_preflight']['path'])['status']!='verified':raise ValueError('Input preflight not verified')
    if shutil.disk_usage(ROOT.anchor).free<reg['fit_output_forecast_bytes']+reg['save_reserve_bytes']:raise OSError('Fit outputs/save reserve do not fit')
    output.mkdir();plan=dict(registration=binding(registration),inputs=binding(inputs),output=str(output));write_json(output/'plan.json',plan)
    state=dict(status='running',pid=os.getpid(),command=[sys.executable,*sys.argv],plan=binding(output/'plan.json'));write_json(output/'controller.json',state)
    def one(task):
        t=time.monotonic();log=output/(task+'.log')
        with log.open('x',encoding='utf-8') as f:
            try:code=subprocess.run([sys.executable,'-X','utf8','-u',__file__,'--worker-plan',str(output/'plan.json'),'--task',task],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,timeout=reg['worker_watchdog_seconds']+60).returncode
            except subprocess.TimeoutExpired:code=-1
        p=output/task/'task_result.json';r=read(p) if p.exists() else {}
        return dict(task=task,returncode=code,result=binding(p) if p.exists() else None,actual_process_seconds=r.get('actual_process_seconds'),charged_wall_seconds=time.monotonic()-t,log=binding(log))
    with ThreadPoolExecutor(max_workers=2) as pool:attempts=list(pool.map(one,('3class','4class')))
    success=all(a['returncode']==0 and a['result'] and read(a['result']['path'])['status']=='connector_attempts_terminal' for a in attempts)
    ledger=dict(status='connector_attempts_terminal' if success else 'failed_or_incomplete',plan=binding(output/'plan.json'),attempts=attempts,prior_ledger=reg['prior_ledger'],all_prior_costs_retained=True,independent_TRAIN_review_required_before_native_or_held=True,human_fit_accepted=False,goal_complete=False)
    write_json(output/'outer_ledger.json',ledger);state.update(status='terminal',ledger=binding(output/'outer_ledger.json'));write_json(output/'controller.json',state);return ledger


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--registration',type=Path);p.add_argument('--inputs',type=Path);p.add_argument('--output',type=Path);p.add_argument('--worker-plan',type=Path);p.add_argument('--task',choices=('3class','4class'));a=p.parse_args()
    r=worker(a.worker_plan,a.task) if a.worker_plan else run(a.registration,a.inputs,a.output);print(json.dumps({'status':r['status']}));raise SystemExit(2 if r['status']=='failed_or_incomplete' else 0)
