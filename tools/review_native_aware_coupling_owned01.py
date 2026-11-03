"""Independent ownTRAIN counts, coupled-head calculus and selection replay."""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_n]='1'
from pathlib import Path
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.special import logsumexp
from behavioral.pilot.common import read,sha
from behavioral.research.pooled_protocol import read_rows,training_signature
from tools.review_human_spike_bridge import target,assignment
from tools.kaggle_parallel_vision import write_json


def bind(p):return dict(path=str(Path(p).resolve()),sha256=sha(p))


def bound(s):
    if bind(s['path'])!=s:raise ValueError('Sealed native-aware coupling input changed')
    return read(s['path'])


def close(a,b,tol=1e-12):np.testing.assert_allclose(a,b,rtol=0,atol=tol)


def replay(theta,raw,counts,sources,labels,helper,gain,scale,alpha):
    """Scalar-feature derivative, independent of producer helper/VJP/optimizer."""
    n,_,k=raw.shape;theta=np.asarray(theta);matrix=np.eye(k)
    pairs=[(i,j) for i in range(k) for j in range(k) if i!=j]
    for value,(i,j) in zip(theta,pairs):matrix[i,j]=value
    pre=raw@matrix;hz=np.maximum(pre,0.)*40*gain/scale
    widths=np.diff(np.rint(np.linspace(50.,1050.,31)/.1).astype(int))
    parts=((0,5),(0,30),(20,30))
    means=np.stack([(hz[:,a:b]*widths[a:b,None]).sum(1)/widths[a:b].sum() for a,b in parts],axis=2)
    logs=np.log1p(means/40.);h=np.asarray(helper['theta'])/np.asarray(helper['rms'])
    logits=np.zeros((n,k+2));local=np.zeros((n,k,12))
    for j in range(k):
        other=logs[:,[i for i in range(k) if i!=j]]
        local[:,j]=np.concatenate((logs[:,j],other.max(1),other.mean(1),logs[:,j]-other.max(1)),axis=1)
        logits[:,j]=local[:,j]@h[:12]
    logits[:,k]=h[36]+logs.mean(1)@h[37:40]
    logits[:,k+1]=h[42]+logs.mean(1)@h[43:46]
    logp=logits-logsumexp(logits,axis=1,keepdims=True)
    q=counts/counts.sum(1,keepdims=True);q=np.pad(q,((0,0),(0,2)))
    w=np.zeros(n)
    for label in sorted(set(map(int,labels))):
        members=sorted(set(sources[labels==label]))
        for source in members:
            use=(labels==label)&(sources==source)
            w[use]=1./(k*len(members)*use.sum())
    close(w.sum(),1.)
    loss=-float(np.sum(w[:,None]*q*logp))+.5*alpha*float(theta@theta)
    residual=w[:,None]*(np.exp(logp)-q);gradient=[]
    for i,j in pairs:
        dh=np.zeros_like(hz);dh[:,:,j]=raw[:,:,i]*(pre[:,:,j]>0)*40*gain/scale
        dm=np.stack([(dh[:,a:b]*widths[a:b,None]).sum(1)/widths[a:b].sum() for a,b in parts],axis=2)
        dl=dm/(40.+means);dz=np.zeros_like(logits)
        for out in range(k):
            rivals=[m for m in range(k) if m!=out];values=logs[:,rivals];derivatives=dl[:,rivals]
            mask=values==values.max(1,keepdims=True)
            dmax=(mask*derivatives).sum(1)/mask.sum(1)
            dlocal=np.concatenate((dl[:,out],dmax,derivatives.mean(1),dl[:,out]-dmax),axis=1)
            dz[:,out]=dlocal@h[:12]
        dz[:,k]=dl.mean(1)@h[37:40];dz[:,k+1]=dl.mean(1)@h[43:46]
        gradient.append(float(np.sum(residual*dz)))
    return loss,np.asarray(gradient)+alpha*theta,np.exp(logp)


def review(fits_path,output):
    cpu,tick=time.process_time(),time.monotonic();fits_path,output=Path(fits_path).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every independent native-aware review')
    saved=read(fits_path);reg=bound(saved['registration'])
    for n,d in reg['source_sha256'].items():
        if sha(ROOT/n)!=d:raise ValueError('Registered coupling producer/reviewer source changed')
    proof=bound(reg['native_helper_review']);oldmodel=bound(proof['tasks']['4class']['producer_result'])
    helper=oldmodel['fits'][oldmodel['final_models']['physical']['fit_id']]
    if proof['status']!='verified' or proof['tasks']['4class']['status']!='qualified_physical_native_emulator':raise ValueError('Technical native model not verified')
    plan=bound(reg['feature_plan']);f=plan['features'];ctx=next(c for c in plan['contexts'] if c['name']=='source_0')
    for name in ('phi','prior','fixed_basis_manifest','fixed_visual_mapping'):
        if bind(f[name]['path'])!=f[name]:raise ValueError('Frozen feature basis changed')
    protocol=bound(reg['protocol']);fold=next(x for x in protocol['tasks']['4class']['folds']['source'] if x['fold']==0)
    humans=[x for x in read_rows(protocol['dataset']['trials_path']) if x['task']=='4class' and x['source_id'] in set(fold['train_ids'])]
    if training_signature(humans)!=ctx['train_signature'] or ctx['train_signature']!=fold['train_signature']:raise ValueError('OwnTRAIN signature differs')
    if ctx['targets']!=reg['ownTRAIN_targets'] or bind(ctx['targets']['path'])!=ctx['targets']:raise ValueError('OwnTRAIN target source differs')
    with np.load(ctx['targets']['path'],allow_pickle=False) as z:counts={n:z[n].copy() for n in z.files}
    close(counts['full'],target(humans,f['samples'],4),1e-15)
    groups=assignment(humans,'source',4)
    for inner in range(3):
        for name,flag in (('inner_train',False),('inner_valid',True)):
            rows=[h for h in humans if (groups[h['source_id']]==inner)==flag]
            signature=ctx['inner_partitions'][inner]['validation_signature' if flag else 'train_signature']
            if training_signature(rows)!=signature:raise ValueError('Inner source grouping changed')
            close(counts[name][inner],target(rows,f['samples'],4),1e-15)
    phi=np.load(f['phi']['path'],mmap_mode='r',allow_pickle=False);prior=np.load(f['prior']['path'],allow_pickle=False)
    native=bound(reg['native_inputs_manifest'])['tasks']['4class']['inputs']
    if bind(native['path'])!=native:raise ValueError('Native pilot support changed')
    with np.load(native['path'],allow_pickle=False) as z:
        reference_ids=z['sample_indices'][z['point_ids']=='reference'].copy();base=z['rates'][z['point_ids']=='reference'].copy()
    ids=np.flatnonzero(counts['full'].sum(1)>0)
    if ids.tolist()!=saved['image_indices'] or len(ids)!=560 or len(reference_ids)!=170 or not set(reference_ids).issubset(set(ids)):raise ValueError('Foreign/incomplete original ownTRAIN scope')
    raw=np.asarray(phi[ids])@prior;gain=reg['fixed_native_input']['gain'];scale=f['baseline_scale95']
    np.testing.assert_allclose(np.maximum(np.asarray(phi[reference_ids])@prior,0.),base*scale/(40*gain),rtol=1e-10,atol=1e-10)
    source=np.array([f['samples'][i]['source_id'] for i in ids]);labels=np.array([f['samples'][i]['label'] for i in ids])
    valid={};models=saved['fits'];seen=set()
    if [m['id'] for m in models]!=list(range(len(models))):raise ValueError('Fit ID ordering changed')
    for record in models:
        if record!=read(fits_path.parent/'fits'/f"{record['id']:02d}.json"):raise ValueError('Fit record changed')
        scope=record['scope'];rawcounts=counts['full'] if scope=='full_ownTRAIN_pilot' else counts['inner_train'][int(scope.split('_')[1])]
        mask=rawcounts[ids].sum(1)>0
        if record['image_indices']!=ids[mask].tolist() or (scope,record['alpha']) in seen:raise ValueError('Fit membership or repeat changed')
        seen.add((scope,record['alpha']));valid[record['id']]=False
        initial,_,_=replay(np.zeros(12),raw[mask],rawcounts[ids[mask]],source[mask],labels[mask],helper,gain,scale,record['alpha'])
        close(initial,record['initial_loss'])
        if 'theta' not in record:
            if record['status']=='converged':raise ValueError('Missing accepted coupling weights')
            continue
        loss,gradient,_=replay(record['theta'],raw[mask],rawcounts[ids[mask]],source[mask],labels[mask],helper,gain,scale,record['alpha'])
        close(loss,record['loss']);close(max(abs(gradient)),record['gradient_inf'],1e-10)
        numerical=bool(record['solver_success'] and np.isfinite(loss) and np.isfinite(gradient).all() and loss<=initial+1e-12 and max(abs(gradient))<=1e-4)
        accepted=numerical and np.linalg.norm(record['theta'])<=.1+1e-12
        if accepted!=(record['status']=='converged') or numerical!=record['numerical_convergence_valid']:raise ValueError('Convergence or trust acceptance changed')
        valid[record['id']]=accepted
    cells=saved['inner'];eligible=[]
    if len(cells)!=9:raise ValueError('Expected exact3fold/3alpha proposal search')
    for alpha in (.1,1.,10.):
        scores=[];baselines=[]
        for inner in range(3):
            entry=next(x for x in cells if x['fold']==inner and x['alpha']==alpha);rec=models[entry['fit_id']]
            mask=counts['inner_valid'][inner][ids].sum(1)>0;cc=counts['inner_valid'][inner][ids[mask]]
            if entry['validation_indices']!=ids[mask].tolist() or rec['scope']!=f'inner_{inner}' or rec['alpha']!=alpha:raise ValueError('Validation cell alignment changed')
            baseline,_,_=replay(np.zeros(12),raw[mask],cc,source[mask],labels[mask],helper,gain,scale,0.)
            close(baseline,entry['baseline_NLL']);baselines.append(baseline)
            if valid[rec['id']]:
                value,_,_=replay(rec['theta'],raw[mask],cc,source[mask],labels[mask],helper,gain,scale,0.)
                close(value,entry['proposal_NLL']);scores.append(value)
            elif entry['proposal_NLL'] is not None:raise ValueError('Invalid proposal received a valid score')
        if len(scores)==3:eligible.append(dict(alpha=alpha,mean_NLL=float(np.mean(scores)),baseline_mean_NLL=float(np.mean(baselines)),improving_folds=sum(a<b for a,b in zip(scores,baselines))))
    if len(eligible)!=len(saved['eligible']):raise ValueError('Regularizer eligibility differs')
    for a,b in zip(eligible,saved['eligible']):
        for n in a:close(a[n],b[n])
    qualifies=False;selected=None
    if eligible:
        minimum=min(x['mean_NLL'] for x in eligible);selected=max((x for x in eligible if x['mean_NLL']<=minimum+1e-12),key=lambda x:x['alpha'])
        qualifies=(selected['baseline_mean_NLL']-selected['mean_NLL'])/selected['baseline_mean_NLL']>=reg['minimum_inner_relative_NLL_gain'] and selected['improving_folds']>=2
    if (selected is None)!=(saved['selected'] is None):raise ValueError('Inner selection presence differs')
    if selected is not None:
        for n in selected:close(selected[n],saved['selected'][n])
    expected={(f'inner_{i}',a) for i in range(3) for a in (.1,1.,10.)}
    if qualifies:
        final=saved['final'];qualifies=valid[final['id']]
        if final!=models[final['id']] or final['alpha']!=selected['alpha']:raise ValueError('Final proposal refit differs')
        expected.add(('full_ownTRAIN_pilot',selected['alpha']))
    if seen!=expected:raise ValueError('Unregistered or repeated coupling fit')
    if bool(qualifies)!=saved['producer_qualified'] or saved['surrogate_loss_is_actual_Wang_J'] or saved['held_human_outcomes_used']:raise ValueError('Proposal mislabeled or held outcomes used')
    if qualifies:
        spec=saved['proposal'];matrix=np.eye(4);matrix[~np.eye(4,dtype=bool)]=saved['final']['theta']
        for name in ('head','mixing','evidence'):
            if bind(spec[name]['path'])!=spec[name]:raise ValueError('Exported coupling payload changed')
        close(np.load(spec['mixing']['path']),matrix);close(np.load(spec['head']['path']),prior@matrix)
        with np.load(spec['evidence']['path'],allow_pickle=False) as z:
            close(z['evidence'],np.maximum(np.asarray(phi)@(prior@matrix),0.))
            close(z['labels'],[s['label'] for s in f['samples']]);close(z['noise'],[s['noise_level'] for s in f['samples']])
            if z['source_ids'].tolist()!=[s['source_id'] for s in f['samples']]:raise ValueError('Exported source order differs')
        if spec['static_clean_visual_TRAIN_q95']!=scale:raise ValueError('Static scale changed')
    result=dict(status='verified_proposal_ready_for_actual_Wang' if qualifies else 'verified_negative_proposal_preserved',
        producer_result=bind(fits_path),registration=saved['registration'],fits_replayed=len(models),invalid_or_untrusted_fits_preserved=sum(not x for x in valid.values()),
        ownTRAIN_target_and_source_partitions_rebuilt=True,accepted_gradients_independently_replayed=True,
        selected=selected,qualified_for_native_measurement=bool(qualifies),actual_neural_paths=0,
        human_fit_accepted=False,goal_complete=False,held_human_outcomes_used=False,
        process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--fits',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();result=review(a.fits,a.output);print(json.dumps(result))
