"""Split-half human and human-model agreement on the same named-error images."""
import argparse
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "A45_rivals"))
from rival_analysis import load, norm, save

COLS = ("images", "objects", "conditions", "informative_images",
        "hh_match", "hh_reference", "hh_excess", "hw_match", "hw_reference",
        "hw_excess", "hh_minus_hw", "raw_hh_minus_hw")
SPLITS = 4096


def partitions(h, w, seed, n):
    # Uniform random halves. With an odd number, leave out a random observer.
    rng = np.random.default_rng(seed)
    order = np.argsort(rng.random((n,len(h))),axis=1)
    size = len(h)//2
    def half(idx):
        mask = np.zeros((n,len(h)))
        np.put_along_axis(mask,idx,1,axis=1)
        return (mask @ h.reshape(len(h),-1)).reshape(n,*h.shape[1:])
    return half(order[:,:size]), half(order[:,size:2*size]), w.sum(0)[None]


def prepare(parts, cells, objects, min_errors=1, min_cell=1):
    a,b,w = parts
    ok = (a.sum(-1)>=min_errors)&(b.sum(-1)>=min_errors)&(w.sum(-1)>=min_errors)
    if min_cell>1:
        for c in np.unique(cells):
            m = cells==c
            ok[:,m] &= ok[:,m].sum(1,keepdims=True)>=min_cell
    x,y,z = map(norm,parts)
    avg = (x+y)*.5
    same = np.stack(((x*y).sum(-1),(avg*z).sum(-1)),axis=-1)
    return ok, x, y, np.broadcast_to(z,x.shape), same, cells, objects


def score(data, weights=None, idx=slice(None)):
    ok,x,y,z,same,cell,obj = data
    m = ok[idx].astype(float)
    if weights is not None:
        m *= weights[:,obj]
    n = m.sum(1)
    assert (n>0).all()
    matched = 100*np.einsum('bi,bij->bj',m,same[idx])/n[:,None]
    ref = np.zeros_like(matched)
    nc = np.zeros_like(n)
    informative = np.zeros_like(n)
    # Input ordered by target and degradation. A singleton contributes zero excess.
    for l,r in zip(*cell_slices(cell)):
        mass = m[:,l:r]
        count = mass.sum(1)
        nc += count>0
        informative += count*(count>1)
        a,b,w = [np.einsum('bi,bij->bj',mass,q[idx,l:r]) for q in (x,y,z)]
        ref[:,0] += (a*b).sum(1)/np.maximum(count,1)
        ref[:,1] += ((a+b)*w).sum(1)*.5/np.maximum(count,1)
    ref *= 100/n[:,None]
    excess = matched-ref
    ng = sum(np.any(m[:,obj==g]>0,axis=1) for g in np.unique(obj))
    return np.column_stack((n,ng,nc,informative,matched[:,0],ref[:,0],excess[:,0],
                            matched[:,1],ref[:,1],excess[:,1],excess[:,0]-excess[:,1],matched[:,0]-matched[:,1]))


def cell_slices(cells):
    boundaries = np.r_[0,np.flatnonzero(np.diff(cells))+1,len(cells)]
    return boundaries[:-1],boundaries[1:]


def check_by_pairs(data, values):
    # Independent calculation from every within-cell pairing for the first split.
    ok,x,y,z,_,cells,_ = data
    for j,(a,b) in enumerate(((x,y),((x+y)*.5,z))):
        obs = exp = 0.
        for c in np.unique(cells):
            ids = np.flatnonzero(ok[0] & (cells==c))
            if len(ids):
                pair = a[0,ids] @ b[0,ids].T
                obs += pair.trace()
                exp += pair.sum()/len(ids)
        np.testing.assert_allclose(values[0,4+j*3:6+j*3],
                                   np.array([obs,exp])*100/ok[0].sum(),atol=1e-10)


def boot(data, all_cells, all_obj, k, draws=2000, inner=64):
    # Whole objects sampled within target, retaining all views and noise levels.
    rng = np.random.default_rng(48100+k)
    groups = [np.unique(o) for o in all_obj.reshape(k,180)]
    assert len(all_cells)==k*180 and sum(map(len,groups))==all_obj.max()+1
    results=[]
    for start in range(0,draws,8):
        d=min(8,draws-start)
        wt=np.zeros((d,all_obj.max()+1))
        for ids in groups:
            wt[:,ids]=rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),size=d)
        idx=rng.integers(len(data[0]),size=d*inner)
        vals=score(data,np.repeat(wt,inner,axis=0),idx)
        results.append(vals.reshape(d,inner,-1).mean(1))
    return np.vstack(results)


def human_only(h,cell,obj,seed):
    # No model eligibility condition. The placeholder is used only to reuse
    # the paired implementation. Discard all columns involving it.
    eligible = h.sum((0,2))>=2
    x = h[:,eligible]
    placeholder = x.sum(0,keepdims=True)
    chunks=[]
    rng = np.random.default_rng(seed)
    for start in range(0,SPLITS,256):
        order = np.argsort(rng.random((256,len(x))),axis=1)
        mask = np.zeros(order.shape)
        np.put_along_axis(mask,order[:,:10],1,axis=1)
        a = (mask @ x.reshape(len(h),-1)).reshape(256,*x.shape[1:])
        parts = a,placeholder-a,placeholder
        chunks.append(score(prepare(parts,cell[eligible],obj[eligible]))[:,:7])
    return np.vstack(chunks).mean(0)


def run(args,k,summary,limits):
    _,cell,obj,H,W,keep,_,_=load(args,k)
    # Only remove images which cannot contribute to any split.
    use=(H.sum((0,2))>=2)&(W.sum((0,2))>0)
    h,w,c,g=H[:,use],W[:,use],cell[use],obj[use]
    seed=48000+k
    parts=partitions(h,w,seed,SPLITS)
    def record(name,values):
        summary.append(dict(task=k,variant=name,partitions=len(values),
                            **dict(zip(COLS,values.mean(0)))))
    def spread(name,values):
        for col,vals in zip(COLS,values.T):
            limits.append(dict(task=k,check=name,metric=col,n=len(vals),minimum=vals.min(),
                               p025=np.quantile(vals,.025),median=np.median(vals),
                               p975=np.quantile(vals,.975),maximum=vals.max()))
    data=prepare(parts,c,g)
    vals=score(data)
    check_by_pairs(data,vals)
    record('primary',vals)
    spread('random_partition',vals)
    spread('object_bootstrap',boot(data,cell,obj,k))
    for name,m,t in [('two_errors_each',2,1),('two_images_per_cell',1,2)]:
        record(name,score(prepare(parts,c,g,m,t)))
    if k==3:
        record('exclude_schedule_conflict',score(prepare(partitions(h[keep],w,seed,SPLITS),c,g)))
    for kind,units in [('observer',h),('repeat',w)]:
        rows=[]
        for j in range(len(units)):
            reduced=np.delete(units,j,axis=0)
            pair=(reduced,w) if kind=='observer' else (h,reduced)
            rows.append(score(prepare(partitions(*pair,seed,512),c,g)).mean(0))
        spread('omit_one_'+kind,np.array(rows))
    hh = human_only(H,cell,obj,seed)
    assert hh[0]>=vals[:,0].mean()
    summary.append(dict(task=k,variant='human_support_only',partitions=SPLITS,
                        **dict(zip(COLS[:7],hh))))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--human',type=Path,required=True)
    p.add_argument('--release',type=Path,default=HERE.parents[2]/'publication/r10')
    p.add_argument('--reference',type=Path,default=HERE.parent/'A40_fit/files/choice_shares.csv')
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    summary,limits=[],[]
    for k in (3,4):
        run(args,k,summary,limits)
    save(summary,args.out/'agreement.csv')
    save(limits,args.out/'sensitivity.csv')
