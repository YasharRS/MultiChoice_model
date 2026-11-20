"""Choice-only sparse nonnegative Conv3 pools with all-candidate KKT checks."""
import os
for variable in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[variable]="1"
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp,softmax

L2=.001
KKT_TOL=1e-5
COEF_MIN=1e-7
FRACTIONS=(.65,.20,.05)


def candidates(binary,target):
    """Positive selectivity to the human-chosen option, using TRAIN rows only."""
    n,k=target.shape
    assert binary.shape[0]==n and np.isfinite(target).all()
    np.testing.assert_allclose(target.sum(1),1.,atol=1e-12,rtol=0)
    mass=target.sum(0)
    assert (mass>0).all()
    mean=target.T@binary/mass[:,None]
    _,unique=np.unique(np.packbits(binary.T,axis=1),axis=0,return_index=True)
    unique=np.sort(unique)
    varied=(binary.sum(0)>0)&(binary.sum(0)<n)
    prior=target.mean(0)
    ids=[];design=[];max_gradient=[]
    for c in range(k):
        margin=mean[c]-np.delete(mean,c,axis=0).max(0)
        selected=unique[varied[unique]&(margin[unique]>1e-12)]
        x=np.ascontiguousarray(binary[:,selected],dtype=float)
        gradient=x.T@(target[:,c]-prior[c])/n
        ids.append(selected);design.append(x)
        max_gradient.append(max(float(gradient.max(initial=0.)),1e-8))
    return dict(ids=ids,design=design,target=np.asarray(target,float),prior=prior,
        null_gradient=np.array(max_gradient),conditional_event_means=mean,
        all_spatial_neurons_scanned=binary.shape[1],distinct_activity_patterns=len(unique))


def predict(fit,binary):
    score=np.broadcast_to(fit["bias"],(len(binary),len(fit["heads"]))).copy()
    for c,head in enumerate(fit["heads"]):
        if len(head["ids"]): score[:,c]+=binary[:,head["ids"]]@head["weights"]
    return softmax(score,axis=1),score


def fit(prepared,fraction,initial=None):
    x=prepared["design"];y=prepared["target"];n,k=y.shape
    penalty=fraction*prepared["null_gradient"]
    full=[np.zeros(matrix.shape[1]) for matrix in x]
    bias=np.log(np.maximum(prepared["prior"],1e-10));bias-=bias[-1]
    if initial is not None:
        bias=np.array(initial["bias"],float)
        for c,head in enumerate(initial["heads"]):
            where={int(neuron):i for i,neuron in enumerate(prepared["ids"][c])}
            for neuron,value in zip(head["ids"],head["weights"]):
                if int(neuron) in where:full[c][where[int(neuron)]]=value
    active=[np.flatnonzero(w>COEF_MIN).tolist() for w in full]
    optimizations=0;iterations=0
    for expansion in range(100):
        score=np.broadcast_to(bias,(n,k)).copy()
        for c in range(k):
            if active[c]:score[:,c]+=x[c][:,active[c]]@full[c][active[c]]
        probability=softmax(score,axis=1)
        error=probability-y
        projected=[]
        for c in range(k):
            gradient=x[c].T@error[:,c]/n+penalty[c]+L2*full[c]
            projected.append(np.where(full[c]>COEF_MIN,abs(gradient),np.maximum(-gradient,0.)))
            available=np.ones(len(full[c]),bool);available[active[c]]=False
            violating=np.flatnonzero(available&(gradient < -KKT_TOL))
            if len(violating):
                order=violating[np.argsort(gradient[violating],kind="stable")[:16]]
                active[c].extend(order.tolist())
        residual=max([float(v.max(initial=0.)) for v in projected]+[float(abs(error.mean(0)[:-1]).max(initial=0.))])
        if residual<=KKT_TOL:
            break
        selected=[np.ascontiguousarray(matrix[:,support]) for matrix,support in zip(x,active)]
        offsets=np.cumsum([0]+[len(support) for support in active])
        theta=np.concatenate([*(full[c][active[c]] for c in range(k)),bias[:-1]])
        bounds=[(0.,None)]*int(offsets[-1])+[(None,None)]*(k-1)
        def objective(value):
            scores=np.zeros((n,k));scores[:,:-1]=value[offsets[-1]:]
            regularizer=0.
            for c in range(k):
                w=value[offsets[c]:offsets[c+1]]
                scores[:,c]+=selected[c]@w
                regularizer+=penalty[c]*w.sum()+.5*L2*(w@w)
            loss=float(np.mean(logsumexp(scores,axis=1)-(scores*y).sum(1))+regularizer)
            difference=softmax(scores,axis=1)-y
            gradient=np.empty_like(value)
            for c in range(k):
                w=value[offsets[c]:offsets[c+1]]
                gradient[offsets[c]:offsets[c+1]]=selected[c].T@difference[:,c]/n+penalty[c]+L2*w
            gradient[offsets[-1]:]=difference.mean(0)[:-1]
            return loss,gradient
        optimized=minimize(objective,theta,jac=True,bounds=bounds,method="L-BFGS-B",
            options=dict(ftol=1e-14,gtol=1e-8,maxiter=1600,maxls=45,maxcor=20))
        optimizations+=1;iterations+=optimized.nit
        for c in range(k):
            full[c][:]=0.
            values=optimized.x[offsets[c]:offsets[c+1]]
            full[c][active[c]]=values
            active[c]=np.flatnonzero(full[c]>COEF_MIN).tolist()
            full[c][full[c]<=COEF_MIN]=0.
        bias=np.r_[optimized.x[offsets[-1]:],0.]
    else:
        raise RuntimeError("Sparse choice optimizer did not meet all-neuron KKT tolerance")
    heads=[]
    for c in range(k):
        chosen=np.flatnonzero(full[c]>COEF_MIN)
        order=np.lexsort((prepared["ids"][c][chosen],-full[c][chosen]))
        chosen=chosen[order]
        heads.append(dict(ids=prepared["ids"][c][chosen].copy(),weights=full[c][chosen].copy()))
    result=dict(heads=heads,bias=bias,fraction=float(fraction),penalties=penalty,
        max_KKT_residual=float(residual),all_candidate_KKT_passed=True,
        eligible_neurons_by_choice=[len(a) for a in prepared["ids"]],
        distinct_activity_patterns=prepared["distinct_activity_patterns"],
        all_spatial_neurons_scanned=prepared["all_spatial_neurons_scanned"],
        active_set_expansions=expansion,optimizer_calls=optimizations,optimizer_iterations=iterations)
    # Verify stationarity above on the complete feature space, not only on active weights.
    assert all((h["weights"]>0).all() for h in heads)
    return result


def fit_path(prepared):
    previous=None;result={}
    for fraction in FRACTIONS:
        previous=fit(prepared,fraction,previous)
        result[fraction]=previous
    return result


def synthetic_check():
    rng=np.random.default_rng(28112026)
    binary=rng.integers(0,2,(55,18)).astype(bool)
    z=binary[:,:3]@np.array([[1.,0.,0.],[0.,1.4,0.],[0.,0.,1.1]])
    target=.92*softmax(z,axis=1)+.08/3
    prep=candidates(binary,target)
    sparse=fit(prep,.05)
    k=target.shape[1];design=prep["design"]
    offsets=np.cumsum([0]+[a.shape[1] for a in design]);penalties=.05*prep["null_gradient"]
    def dense_objective(value):
        scores=np.zeros_like(target);scores[:,:-1]=value[offsets[-1]:]
        reg=0.
        for c in range(k):
            weights=value[offsets[c]:offsets[c+1]];scores[:,c]+=design[c]@weights
            reg+=penalties[c]*weights.sum()+.5*L2*(weights@weights)
        difference=softmax(scores,axis=1)-target
        gradient=np.empty_like(value)
        for c in range(k):
            weights=value[offsets[c]:offsets[c+1]]
            gradient[offsets[c]:offsets[c+1]]=design[c].T@difference[:,c]/len(binary)+penalties[c]+L2*weights
        gradient[offsets[-1]:]=difference.mean(0)[:-1]
        return float(np.mean(logsumexp(scores,axis=1)-(scores*target).sum(1))+reg),gradient
    start=np.zeros(int(offsets[-1])+k-1)
    dense=minimize(dense_objective,start,jac=True,bounds=[(0,None)]*int(offsets[-1])+[(None,None)]*(k-1),
        method="L-BFGS-B",options=dict(ftol=1e-14,gtol=1e-10,maxiter=1500))
    fitted=np.zeros_like(start)
    for c,head in enumerate(sparse["heads"]):
        index={int(n):i for i,n in enumerate(prep["ids"][c])}
        for neuron,value in zip(head["ids"],head["weights"]):fitted[offsets[c]+index[int(neuron)]]=value
    fitted[offsets[-1]:]=sparse["bias"][:-1]
    np.testing.assert_allclose(dense_objective(fitted)[0],dense.fun,atol=2e-8,rtol=0)
    epsilon=1e-6
    numerical=np.array([(dense_objective(start+np.eye(len(start))[i]*epsilon)[0]-dense_objective(start-np.eye(len(start))[i]*epsilon)[0])/(2*epsilon) for i in range(len(start))])
    np.testing.assert_allclose(numerical,dense_objective(start)[1],atol=2e-8,rtol=0)
    return dict(status="passed",checks=["Sparse active-set objective matches full dense nonnegative optimization","Analytic multinomial gradient matches finite differences","All-neuron KKT residual passes"])
