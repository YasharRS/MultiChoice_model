"""Rebuild ownTRAIN targets and independently replay every convex matrix fit."""
import os
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_name]='1'
from pathlib import Path
import argparse,json,math,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from tools.review_human_spike_bridge import target,assignment,probabilities,metrics
from behavioral.research.pooled_protocol import read_rows,training_signature
from tools.seal_nmda_charge_image_review import read,meta
from tools.kaggle_parallel_vision import write_json


def replay(m,x,counts,alpha):
    p=np.zeros_like(x)
    for n,row in enumerate(x):
        total=math.fsum(map(float,row))
        if total>0:p[n]=row/total
    c=counts/counts.sum();value=0.;gradient=np.zeros((4,4))
    for n in range(len(p)):
        for j in range(4):
            q=math.fsum(float(p[n,i])*float(m[i,j]) for i in range(4))
            value-=float(c[n,j])*math.log(q+1e-9)
            for i in range(4):gradient[i,j]-=float(c[n,j])*float(p[n,i])/(q+1e-9)
    value+=alpha*math.fsum(float((m[i,j]-(i==j))**2) for i in range(4) for j in range(4))
    gradient+=2*alpha*(m-np.eye(4))
    return value,gradient


def verify(m,x,counts,alpha,attempt):
    if attempt['status']!='converged' or attempt['solver_success'] is not True:
        raise ValueError('Invalid numerical attempt has no valid score')
    value,g=replay(m,x,counts,alpha)
    feasibility=float(np.max(np.abs(m.sum(1)-1.)))
    residual=max(float(np.max(np.abs(row_g[row>1e-8]-np.min(row_g)))) for row,row_g in zip(m,g))
    if m.min()<0 or feasibility>1e-9 or residual>1e-5:raise ValueError('Independent feasibility/KKT failed')
    warm=.99*np.eye(4)+.01/4
    start=replay(warm,x,counts,alpha)[0];reference=replay(np.eye(4),x,counts,alpha)[0]
    if value>min(start,reference)+1e-12:raise ValueError('No-worse-than-start/identity guard failed')
    np.testing.assert_allclose([value,start,reference],
        [attempt['loss'],attempt['initial_loss'],attempt['identity_loss']],rtol=0,atol=1e-10)
    return dict(loss=value,kkt_residual=residual,row_sum_error=feasibility,minimum_weight=float(m.min()))


def review(registration,output):
    cpu,tick=time.process_time(),time.monotonic();reg=read(registration);output=Path(output)
    if output.exists():raise FileExistsError('Preserve independent matrix review')
    for name,h in reg['source_sha256'].items():
        if meta(ROOT/name)['sha256']!=h:raise ValueError('Bound producer source changed')
    plan=read(reg['feature_plan']['path']);f=plan['features'];ctx=next(c for c in plan['contexts'] if c['name']=='source_0')
    protocol_path=ROOT.parent/'work/pooled_human_fit_20261101/protocol_01.json';protocol=read(protocol_path)
    rows=read_rows(protocol['dataset']['trials_path']);outer=protocol['tasks']['4class']['folds']['source'][0]
    train=[r for r in rows if r['task']=='4class' and r['source_id'] in set(outer['train_ids'])]
    if len(train)!=11200 or training_signature(train)!=ctx['train_signature'] or ctx['train_signature']!=outer['train_signature']:
        raise ValueError('Original source0 ownTRAIN signature differs')
    for key in ('phi','prior','fixed_visual_mapping'):
        if meta(f[key]['path'])!=f[key]:raise ValueError('Frozen visual evidence identity changed')
    phi=np.load(f['phi']['path'],mmap_mode='r',allow_pickle=False);w=np.load(f['prior']['path'],allow_pickle=False)
    e=np.maximum(np.asarray(phi)@w,0.);lengths=np.asarray(f['lengths_s']);x=np.einsum('ntk,t->nk',e,lengths)
    folder=Path(reg['output']);producer=read(folder/'result.json')
    if producer['status']!='CPU_pilot_locked_independent_review_pending':raise ValueError('No complete CPU matrix pilot')
    with np.load(ctx['targets']['path'],allow_pickle=False) as z:full,tr,va=z['full'],z['inner_train'],z['inner_valid']
    np.testing.assert_allclose(target(train,f['samples'],4),full,rtol=0,atol=1e-15)
    groups=assignment(train,'source',4)
    for fold in range(3):
        inside=[r for r in train if groups[r['source_id']]!=fold];valid=[r for r in train if groups[r['source_id']]==fold]
        np.testing.assert_allclose(target(inside,f['samples'],4),tr[fold],rtol=0,atol=1e-15)
        np.testing.assert_allclose(target(valid,f['samples'],4),va[fold],rtol=0,atol=1e-15)
        if training_signature(inside)!=ctx['inner_partitions'][fold]['train_signature'] or training_signature(valid)!=ctx['inner_partitions'][fold]['validation_signature']:
            raise ValueError('Inner source grouping changed')
    with np.load(folder/'inner_checkpoints.npz',allow_pickle=False) as z:inner=z['weights']
    if meta(folder/'matrix.npz')!=producer['matrix']:raise ValueError('Final matrix changed')
    with np.load(folder/'matrix.npz',allow_pickle=False) as z:matrix=z['matrix']
    checked=[];scores={a:[] for a in reg['alphas']};reference=[]
    for fold in range(3):
        reference.append(replay(np.eye(4),x,va[fold],0.)[0])
        for j,alpha in enumerate(reg['alphas']):
            a=next(v for v in producer['attempts'] if v['inner_fold']==fold and v['alpha']==alpha)
            proof=verify(inner[fold,j],x,tr[fold],alpha,a)
            validation=replay(inner[fold,j],x,va[fold],0.)[0]
            np.testing.assert_allclose(validation,a['inner_valid_crossentropy'],rtol=0,atol=1e-10)
            scores[alpha].append(validation);checked.append(dict(fold=fold,alpha=alpha,**proof))
    averages={a:float(np.mean(v)) for a,v in scores.items()};best=min(averages.values())
    alpha=max(a for a,v in averages.items() if v<=best+1e-12)
    if alpha!=producer['alpha']:raise ValueError('Independent inner selection differs')
    final=verify(matrix,x,full,alpha,producer['final_attempt'])
    improvement=1-averages[alpha]/np.mean(reference)
    np.testing.assert_allclose(improvement,producer['relative_inner_loss_reduction'],rtol=0,atol=1e-10)
    mixed=e@matrix
    np.testing.assert_allclose(mixed.sum(2),e.sum(2),rtol=0,atol=1e-8)
    if np.any(mixed<0):raise ValueError('Negative sensory evidence')
    maximum=float(mixed[full.sum(1)>0].max()*40*f['native_gain']/f['baseline_scale95']*.0001)
    gate=improvement>=reg['minimum_inner_improvement'] and maximum<=1.
    if gate!=producer['proposal_gate_passed']:raise ValueError('Proposal eligibility differs')
    result=dict(schema='independent_K4_ownTRAIN_class_mix_CPU_review_v29',status='verified_CPU_proposal_only',
        producer=meta(folder/'result.json'),matrix=producer['matrix'],registration=meta(registration),
        original_protocol=meta(protocol_path),all11200ownTRAIN_rows_and_innerpartitions_rebuilt=True,
        accepted_inner_fits=checked,final_fit=final,selected_alpha=alpha,
        reference_inner_crossentropy=float(np.mean(reference)),selected_inner_crossentropy=averages[alpha],
        relative_inner_crossentropy_reduction=improvement,proposal_gate_passed=gate,
        diagnostic_only_original=metrics(full,probabilities(e,lengths),f['samples']),
        diagnostic_only_mixed=metrics(full,probabilities(mixed,lengths),f['samples']),
        row_matrix=matrix.tolist(),raw_evidence_and_total_activity_preserved=True,
        maximum_ownTRAIN_Poisson_step_probability=maximum,
        held_human_outcomes_used=False,Wang_simulated=False,new_human_time_confidence_fit=False,
        actual_native_choice_effect_unknown=True,best_replaced=False,human_fit_accepted=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,goal_complete=False)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--registration',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=review(a.registration,a.output);print(json.dumps(dict(status=r['status'],gate=r['proposal_gate_passed'])))
