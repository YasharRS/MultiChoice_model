"""Independent TRAIN-only check of physical drive/time connector learning.

No optimizer and no held human targets are imported or opened. Frozen target
provenance is reused; physical units, all last iterates and selected heads are
replayed with separate tensor algebra, including failed numerical attempts.
"""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[_n]='1'
from pathlib import Path
import argparse,hashlib,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.special import logsumexp
from behavioral.pilot.common import read,sha
from tools.confidence_transfer_common import require
from tools.fit_human_bridge_native import binding
from tools.review_human_spike_bridge import metrics
from tools.kaggle_parallel_vision import write_json


def replay(w,x,counts,prior,alpha,lengths,scale,beta):
    ids=np.flatnonzero(counts.sum(1)>0);x=np.asarray(x[ids],float);c=counts[ids].copy();c/=c.sum();k=c.shape[1]
    raw=np.einsum('ntf,fk->ntk',x,w,optimize=True);rate=np.maximum(raw,0)*scale
    f=np.einsum('ntk,t->nk',rate,lengths,optimize=True);e=np.einsum('ntk,t->nk',rate[:,:5],lengths[:5],optimize=True)
    sf=f.sum(1,keepdims=True)+k*1e-9;se=e.sum(1,keepdims=True)+k*1e-9;pf=(f+1e-9)/sf;pe=(e+1e-9)/se
    amp=np.log(1+f.sum(1,keepdims=True)/(40*k));b=np.asarray(beta);ge=np.zeros_like(e)
    logits=b[0]*(pf-1/k)
    if len(b)==3:logits+=b[1]*(pe-1/k)+b[2]*amp*(pe-1/k)
    lp=logits-logsumexp(logits,axis=1)[:,None];res=np.exp(lp)*c.sum(1,keepdims=True)-c
    gf=b[0]*(res-np.sum(res*pf,axis=1,keepdims=True))/sf
    if len(b)==3:
        ge=(b[1]+b[2]*amp)*(res-np.sum(res*pe,axis=1,keepdims=True))/se
        gf+=b[2]*np.sum(res*(pe-1/k),axis=1,keepdims=True)/(40*k+f.sum(1,keepdims=True))
    derivative=gf[:,None,:]*lengths[None,:,None];derivative[:,:5]+=ge[:,None,:]*lengths[None,:5,None]
    derivative*=scale*(raw>0)
    delta=w-prior;value=float(-np.sum(c*lp)+alpha*np.sum(delta*delta))
    gradient=np.einsum('ntf,ntk->fk',x,derivative,optimize=True)+2*alpha*delta
    return value,gradient


def predictions(w,x,d,scale,beta):
    raw=np.maximum(np.einsum('ntf,fk->ntk',x,w,optimize=True),0);rate=raw*scale;k=w.shape[1]
    f=np.sum(rate*d[None,:,None],axis=1);e=np.sum(rate[:,:5]*d[None,:5,None],axis=1)
    q=lambda a:(a+1e-9)/(a.sum(1,keepdims=True)+k*1e-9)-1/k
    logits=beta[0]*q(f)
    if len(beta)==3:logits+=(beta[1]+beta[2]*np.log1p(f.sum(1,keepdims=True)/(40*k)))*q(e)
    p=np.exp(logits-logsumexp(logits,axis=1,keepdims=True));out=np.zeros((len(x),k+2))
    for i in range(len(x)):
        if raw[i].sum()==0:out[i,k+1]=1
        elif np.count_nonzero(p[i]==p[i].max())>1:out[i,k]=1
        else:out[i,:k]=p[i]
    return raw,out


def check_metrics(actual,expected):
    if actual['groups']!=expected['groups']:raise ValueError('Class/noise condition order differs')
    for key in ('choice_jsd','accuracy_mae','argmax_balanced_accuracy','recall','human_matrix','model_matrix'):
        np.testing.assert_allclose(actual[key],expected[key],rtol=0,atol=1e-10)


def review(fits,output):
    tick=time.monotonic();cpu=time.process_time();fits,output=Path(fits).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve independent TRAIN reviews')
    plan=read(fits/'plan.json');require(plan['registration']);reg=read(plan['registration']['path']);require(plan['inputs']);inputs=read(plan['inputs']['path'])
    for n,h in reg['source_sha256'].items():
        if sha(ROOT/n)!=h:raise ValueError('Completed fit source changed')
    require(reg['input_preflight']);require(reg['original_feature_review'])
    if read(reg['input_preflight']['path'])['status']!='verified' or read(reg['input_preflight']['path'])['inputs']!=plan['inputs']:raise ValueError('Actual input preflight differs')
    checked=[];attempts_checked=0;invalid_attempts=0
    for task,spec in inputs['tasks'].items():
        require(spec);original=read(spec['path']);f=original['features'];k=len(f['classes'])
        for key in ('phi','clean_phi','prior'):require(f[key])
        x=np.load(f['phi']['path'],mmap_mode='r');clean=np.load(f['clean_phi']['path'],mmap_mode='r');prior=np.load(f['prior']['path']);d=np.array(f['lengths_s'])
        task_result=read(fits/task/'task_result.json')
        if task_result['status']!='connector_attempts_terminal' or len(task_result['records'])!=20 or task_result['attempts']!=40:raise ValueError('Full matched fit task coverage required')
        old=[]
        for specold in reg['old_fit_banks'][task]:require(specold);old.extend(read(specold['path'])['contexts'])
        for c in original['contexts']:
            require(c['targets']);require(c['warm_model']);oldc=next(t for t in old if t['name']==c['name'])
            if c['alpha']!=oldc['alpha'] or c['warm_model']!=oldc['model'] or c['train_signature']!=oldc['train_signature']:raise ValueError('Regularizer/warm head/scope changed')
            with np.load(c['targets']['path']) as z:counts=z['full']
            with np.load(c['warm_model']['path']) as z:oldwarm=z['weights']
            for family in ('full','drive_time'):
                folder=fits/task/c['name']/family;result=read(folder/'result.json')
                if binding(folder/'result.json') not in task_result['records']:raise ValueError('Unregistered family result')
                if result['ownTRAIN_signature']!=c['train_signature'] or result['scale_hz']!=40*f['native_gain']/f['baseline_scale95'] or result['positive_scale95']!=f['baseline_scale95'] or result['frozen_native_link']!=c['links'][family]:raise ValueError('Fixed physical scale, TRAIN or native link differs')
                require(c['links'][family]);beta=read(c['links'][family]['path'])['coefficients'];models=[];valid=[]
                if len(result['attempts'])!=2:raise ValueError('Both fixed starts must be preserved')
                for j,ref in enumerate(result['attempts']):
                    require(ref);attempt=read(ref['path']);require(attempt['weights'])
                    with np.load(attempt['weights']['path']) as z:w,start=z['weights'],z['initial_weights']
                    np.testing.assert_array_equal(start,prior if j==0 else oldwarm)
                    value,g=replay(w,x,counts,prior,c['alpha'],d,c['scale_hz'],beta);initial,_=replay(start,x,counts,prior,c['alpha'],d,c['scale_hz'],beta);norm=float(np.max(abs(g)))
                    np.testing.assert_allclose([value,initial,norm],[attempt['loss'],attempt['initial_loss'],attempt['gradient_inf']],rtol=1e-8,atol=1e-10)
                    numerically_valid=bool(attempt['solver_success'] and np.isfinite(w).all() and np.isfinite(g).all() and value<=initial+1e-12 and norm<=1e-4)
                    if numerically_valid!=(attempt['status']=='converged'):raise ValueError('Failed numerical attempt scored as valid or valid status inconsistent')
                    if numerically_valid:valid.append(j)
                    else:invalid_attempts+=1
                    models.append((attempt,w));attempts_checked+=1
                selected=None
                if valid:
                    loss=min(models[j][0]['loss'] for j in valid);selected=min(j for j in valid if models[j][0]['loss']<=loss+1e-12)
                if selected!=result['selected_start']:raise ValueError('Fixed start selection changed')
                check=dict(task=task,context=c['name'],family=family,status='invalid_all_starts' if selected is None else 'verified',result=binding(folder/'result.json'),native_probe_eligible=False)
                if selected is not None:
                    w=models[selected][1];require(result['model']);require(result['evidence'])
                    with np.load(result['model']['path']) as z:np.testing.assert_array_equal(w,z['weights'])
                    raw,p=predictions(w,x,d,c['scale_hz'],beta);_,refp=predictions(prior,x,d,c['scale_hz'],beta)
                    with np.load(result['evidence']['path']) as z:
                        np.testing.assert_allclose(raw,z['evidence'],rtol=0,atol=1e-10);np.testing.assert_allclose(p,z['predicted_conditional_diagnostic'],rtol=0,atol=1e-10)
                    new=metrics(counts,p,f['samples']);reference=metrics(counts,refp,f['samples']);check_metrics(new,result['TRAIN_diagnostic']);check_metrics(reference,result['visual_reference_TRAIN_diagnostic'])
                    eraw=np.maximum(np.einsum('ntf,fk->ntk',clean,w,optimize=True),0);pos=eraw[eraw>0];head95=float(np.quantile(pos,.95)) if len(pos) else 0.
                    maximum=float(max(raw.max(),eraw.max())*c['scale_hz']*.0001);ids=np.flatnonzero(counts.sum(1)>0);unique=float(np.average(p[ids,:k].sum(1)>0,weights=counts[ids].sum(1)))
                    np.testing.assert_allclose([head95,maximum,unique],[result['new_head_clean95_DIAGNOSTIC_NOT_USED'],result['maximum_Poisson_step_probability'],result['raw_evidence_unique_fraction']],rtol=0,atol=1e-10)
                    gate=bool(maximum<1 and new['choice_jsd']<=reference['choice_jsd']+1e-12 and new['accuracy_mae']<=reference['accuracy_mae']+1e-12 and new['argmax_balanced_accuracy']>1/k and min(new['recall'])>0 and unique>=.8)
                    if gate!=result['preliminary_TRAIN_probe_eligible']:raise ValueError('Preliminary TRAIN gate differs')
                    # Same class-balanced source-block scheme as the closed
                    # original TRAIN native controls, generalized to K pools.
                    blocks=[set() for _ in range(5)]
                    for label in range(k):
                        sources=sorted({f['samples'][i]['source_id'] for i in ids if f['samples'][i]['label']==label},key=lambda s:hashlib.sha256(('urgency-inner-seed0|'+s).encode()).hexdigest())
                        for j,s in enumerate(sources):blocks[j%5].add(s)
                    stable=[]
                    for block in blocks:
                        cc=counts.copy()
                        for i,s in enumerate(f['samples']):
                            if s['source_id'] not in block:cc[i]=0
                        a,b=metrics(cc,p,f['samples']),metrics(cc,refp,f['samples'])
                        stable.append(bool(a['choice_jsd']<=.95*b['choice_jsd'] and a['accuracy_mae']<=b['accuracy_mae']+1e-12))
                    check.update(native_probe_eligible=bool(gate and sum(stable)>=3),source_blocks_improved=sum(stable),preliminary_gate=gate,TRAIN_diagnostic=new,reference_TRAIN_diagnostic=reference,
                        maximum_step_probability=maximum,unchanged_visual_scale95=f['baseline_scale95'],new_head_scale95_NOT_USED=head95)
                checked.append(check)
    summary={}
    for task in ('3class','4class'):
        summary[task]={family:dict(valid_heads=sum(x['status']=='verified' for x in checked if x['task']==task and x['family']==family),
            source_contexts_qualified=sum(x['native_probe_eligible'] for x in checked if x['task']==task and x['family']==family and x['context'].startswith('source_')))
            for family in ('full','drive_time')}
    if attempts_checked!=80 or len(checked)!=40:raise ValueError('All original matched context/start views must be verified')
    result=dict(schema='independent_drive_time_connector_TRAIN_review_v1',status='verified',fit_plan=binding(fits/'plan.json'),input_preflight=reg['input_preflight'],records=checked,summary=summary,
        all80_last_iterates_checked=attempts_checked==80,accepted_and_invalid_attempts_replayed=attempts_checked,invalid_attempts_preserved=invalid_attempts,
        no_held_human_target_file_read=True,new_native_paths=0,human_fit_accepted=False,goal_complete=False,source_sha256=sha(__file__),
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,prior_ledger=binding(fits/'outer_ledger.json'),all_prior_costs_retained=True)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--fits',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=review(a.fits,a.output);print(json.dumps(dict(status=r['status'],summary=r['summary'])))
