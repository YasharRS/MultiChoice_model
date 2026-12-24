"""A38. Directed rival input and wrong choices. All outputs aggregate over images."""
import argparse
from collections import defaultdict
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
VISION = HERE.parent / "A37_vision"
sys.path.insert(0, str(VISION))
from selectivity import data, save, RELEASE, LEVELS

DRAWS = 10_000
SEED = 38045


def load_choices(task, data_dir, names, y, level):
    n, k = len(y), len(names)
    columns = ("subject_id task source_id vision_match_status vision_sample_index class_name "
               "true_label_vision noise_level choice_class choice_vision correct valid_choice "
               "valid_DT metadata_source_conflict").split()
    d = pd.read_csv(data_dir/f"behavioral_{task}_DT3_C1.csv", usecols=columns)
    assert len(d) == {3:10785, 4:14324}[k] and d.subject_id.nunique() == 20
    assert d.valid_choice.all() and d.valid_DT.all() and d.task.eq(task).all()
    assert d.vision_match_status.eq("matched").all()
    assert not d.duplicated(["subject_id","vision_sample_index"]).any()
    idx = d.vision_sample_index.to_numpy()
    assert idx.min() == 0 and idx.max() == n-1
    with np.load(RELEASE/"reference/aggregate_reference.npz") as z:
        np.testing.assert_array_equal(z[task+"__source_id"][idx], d.source_id)
    np.testing.assert_array_equal(y[idx], d.true_label_vision)
    np.testing.assert_array_equal(names[y[idx]], d.class_name)
    np.testing.assert_allclose(level[idx], 100*d.noise_level, atol=1e-10, rtol=0)
    assert d.choice_vision.between(0, k-1).all()
    np.testing.assert_array_equal(names[d.choice_vision], d.choice_class)
    np.testing.assert_array_equal(d.correct, d.choice_vision.to_numpy()==y[idx])
    human = np.full((20,n), -2, dtype=int)
    people = pd.factorize(d.subject_id,sort=True)[0]
    human[people,idx] = d.choice_vision
    assert ((human >= 0).sum(0)>=18).all()
    drop = np.unique(people[d.metadata_source_conflict.to_numpy()])
    assert len(drop) == int(k==3)
    with np.load(RELEASE/task/"expected.npz") as z:
        ids, ch = z["image_indices_0"], z["choice"]
        rep = z["repeat" if k==3 else "repeat_ids"]
        assert np.nanmin(z["crossing_time_ms"][ch>=0]) > 101.7
    model = np.full((10,n), -2, dtype=int)
    model[rep,ids] = ch
    assert len(ids)==10*n and model.min()>=-1 and model.max()<k
    h = pd.read_csv(HERE.parents[1]/"01_behavior/A36_human/files/choices.csv")
    v = pd.read_csv(VISION/"files/option_shares.csv")
    for j, name in enumerate(names):
        for lv in LEVELS:
            keep = (y==j)&(level==lv)
            a = h[(h.task==task)&(h.target==name)&(h.replacement_pct==lv)].set_index("response").loc[names]
            b = v[(v.task==task)&(v.category==name)&(v.replacement_pct==lv)].set_index("response").loc[names]
            hc = np.array([(human[:,keep]==c).sum() for c in range(k)])
            mc = np.array([(model[:,keep]==c).sum() for c in range(k)])
            np.testing.assert_array_equal(a.n_response,hc)
            np.testing.assert_array_equal(b.human_count,hc)
            np.testing.assert_array_equal(b.wang_count,mc)
            assert (a.n_trials == hc.sum()).all() and (b.timeout_count == 360-mc.sum()).all()
    return human, model, drop


def pearson(x, y):
    a, b = x-x.mean(), y-y.mean()
    denom = np.sqrt((a*a).sum()*(b*b).sum())
    return (a*b).sum()/denom if denom>0 else np.nan


def center(x, groups):
    centered = x.copy()
    for g in groups:
        centered[g] -= x[g].mean()
    return centered


def benchmark(task, k, y, rival, level, image, objects, rates, edges, choice, groups):
    """Reproduce A15's rounding, Spearman ranking and unstratified bootstrap."""
    ref = json.loads((HERE.parent/"A15_rivals/files/neural_results.json").read_bytes())["tasks"][task]["similarity"]
    # Preserve the original multiplication order since ranks are sensitive to ties.
    dose = (rates*(np.diff(edges)*.0001)[None,:,None]).sum(axis=1)
    share = dose/dose.sum(1,keepdims=True)
    x = share[image,rival]-share[image,y]
    np.testing.assert_allclose(np.column_stack((image,y,rival,level,x,choice)),ref["scatter_rows"],
                               atol=1e-12,rtol=0)
    xr, yr = center(x,groups), center(choice,groups)
    np.testing.assert_allclose([xr,yr],[ref["residual_x"],ref["residual_y"]],atol=1e-12,rtol=0)
    rho = pearson(rankdata(xr),rankdata(yr))
    np.testing.assert_allclose(rho,ref["within_true_rival_noise_residual_Spearman"],atol=1e-12,rtol=0)
    rng = np.random.default_rng(202611271+k)
    blocks = [np.flatnonzero(objects==z) for z in np.unique(objects)]
    g = np.empty(len(x),int)
    for j,ind in enumerate(groups):
        g[ind]=j
    boot = []
    for _ in range(1500):
        ids = np.concatenate([blocks[j] for j in rng.integers(len(blocks),size=len(blocks))])
        mask = g[ids]
        slices = [np.flatnonzero(mask==j) for j in np.unique(mask)]
        bx,by = center(x[ids],slices),center(choice[ids],slices)
        boot.append(pearson(rankdata(bx),rankdata(by)))
    lo,hi = np.quantile(boot,[.025,.975])
    np.testing.assert_allclose([lo,hi],ref["CI95_source_object_bootstrap"],atol=1e-12,rtol=0)
    return dict(task=task, n_pairs=len(image), objects=len(blocks), spearman=rho, lower95=lo, upper95=hi,
                draws=len(boot), seed=202611271+k)


def task_tables(task, assets, data_dir, tables):
    first, names, labels, noise, obj_ids, pools, rates = data(assets,task)
    del first, pools
    human, model, drop = load_choices(task,data_dir,names,labels,noise)
    k = len(names)
    image, rival = np.nonzero(labels[:,None]!=np.arange(k))
    y, level, obj = labels[image],noise[image],obj_ids[image]
    assert len(image)==len(labels)*(k-1)
    group_code = y*k*5+rival*5+np.searchsorted(LEVELS,level)
    groups = [np.flatnonzero(group_code==j) for j in np.unique(group_code)]
    assert all(len(g)==36 for g in groups)
    pairs = [(i,j) for i in range(k) for j in range(k) if i!=j]
    slices = [np.flatnonzero((y==i)&(rival==j)) for i,j in pairs]
    assert all(len(g)==180 for g in slices)
    slices.append(np.arange(len(image)))
    label = [(names[i],names[j]) for i,j in pairs]+[("all","all")]
    with np.load(assets/task/"input_capsule.npz") as z:
        edges = z["output_tick_edges"]
    x = []
    for end in (1017,5667):
        # Integrate rates only over the part of each bin preceding this boundary.
        width = np.clip(end-edges[:-1],0,np.diff(edges))/10000
        dose = (rates*width[None,:,None]).sum(1)
        x.append(dose[image,rival]-dose[image,y])
    w = (model[:,image]==rival).mean(0)
    h = (human[:,image]==rival).sum(0)/(human[:,image]>=0).sum(0)
    tables["rival_reference"].append(benchmark(task,k,y,rival,level,image,obj,rates,edges,w,groups))
    # Sets of image-rival rows are identical in raw and adjusted analyses, including zero dose.
    bins = []
    for z,end in zip(x,[101.7,566.7]):
        for adjustment in ["raw","centered"]:
            a,b,c = [center(t,groups) if adjustment=="centered" else t for t in (z,h,w)]
            quant = np.floor((rankdata(np.round(a,12))-.5)*10/len(a)).astype(int)+1
            for q in np.unique(quant):
                idx = np.flatnonzero(quant==q)
                bins.append(dict(task=task,through_ms=end,adjustment=adjustment,bin=q,n_pairs=len(idx),
                    n_images=len(np.unique(image[idx])),mean_dose_difference=a[idx].mean(),
                    human_pct=100*b[idx].mean(),wang_pct=100*c[idx].mean()))
    tables["rival_bins"].extend(bins)

    # For centered Pearson correlations, the inner product with x already removes
    # each y group mean. Compute the y sums of squares separately by group.
    inputs = np.stack([x,[center(z,groups) for z in x]])
    def correlations(choices):
        # choices has one row per draw, with 36 repeated image observations per stratum.
        results = []
        for ind in slices[:-1]:
            a = inputs[:,:,ind]
            b = choices[:,ind]
            a0 = a[0]-a[0].mean(1,keepdims=True)
            b0 = b-b.mean(axis=1,keepdims=True)
            raw = np.einsum("ij,kj->ki",a0,b0)
            # Within one ordered pair, re-order image rows by replacement level.
            order = np.argsort(level[ind],kind="stable")
            c = b[:,order].reshape(len(b),5,36)
            c = (c-c.mean(2,keepdims=True)).reshape(len(b),-1)
            adj = np.einsum("ij,kj->ki",a[1][:,order],c)
            xy = np.stack([raw,adj],axis=1)
            xx = np.stack([(a0*a0).sum(1),(a[1]*a[1]).sum(1)])
            yy = np.stack([(b0*b0).sum(1),(c*c).sum(1)],axis=1)
            results.append((xy,xx,yy))
        total = choices-choices.mean(1,keepdims=True)
        a = inputs[0]-inputs[0].mean(1,keepdims=True)
        xy = np.stack([np.einsum("ij,kj->ki",a,total),sum(r[0][:,1] for r in results)],axis=1)
        xx = np.stack([(a*a).sum(1),sum(r[1][1] for r in results)])
        yy = np.stack([(total*total).sum(1),sum(r[2][:,1] for r in results)],axis=1)
        results.append((xy,xx,yy))
        out = []
        for xy,xx,yy in results:
            den = np.sqrt(xx[None,:,:]*yy[:,:,None])
            out.append(np.divide(xy,den,out=np.full_like(xy,np.nan),where=den>0))
        return np.stack(out,axis=1)

    for pop, observed, subjects in [("human",h,human),("wang",w,model)]:
        score = correlations(observed[None,:])[0]
        hits = (subjects[:,image]==rival).astype(float)
        valid = (subjects[:,image]!=-2).astype(float)
        rng = np.random.default_rng(SEED+10*k+int(pop=="wang"))
        n = len(subjects)
        weights = rng.multinomial(n,np.full(n,1/n),size=DRAWS)
        samples = []
        for start in range(0,DRAWS,200):
            weight = weights[start:start+200]
            denom = np.einsum("ij,jk->ik",weight,valid)
            assert (denom>0).all()
            choices = np.einsum("ij,jk->ik",weight,hits)/denom
            samples.append(correlations(choices))
        boot = np.concatenate(samples)
        omitted = np.full_like(score,np.nan)
        if pop=="human" and len(drop):
            weights19 = np.ones(n)
            weights19[drop]=0
            omitted = correlations(((weights19@hits)/(weights19@valid))[None,:])[0]
        for p,(ind,(target,response)) in enumerate(zip(slices,label)):
            for adj,adjustment in enumerate(["raw","centered"]):
                for d,end in enumerate([101.7,566.7]):
                    # Independently evaluate the point estimate and leave-one-object-out range.
                    def direct(kept):
                        xx,yy = x[d][kept],observed[kept]
                        if adj:
                            key = group_code[kept]
                            gs = [np.flatnonzero(key==j) for j in np.unique(key)]
                            xx,yy = center(xx,gs),center(yy,gs)
                        return pearson(xx,yy)
                    r = score[p,adj,d]
                    np.testing.assert_allclose(r,direct(ind),atol=1e-12,rtol=0)
                    values = [direct(ind[obj[ind]!=o]) for o in np.unique(obj[ind])]
                    draws = boot[:,p,adj,d]
                    lo,hi = np.nanquantile(draws,[.025,.975])
                    tables["rival_association"].append(dict(task=task,target=target,rival=response,
                        through_ms=end,adjustment=adjustment,population=pop,n_images=len(np.unique(image[ind])),
                        n_pairs=len(ind),objects=len(values),r=r,lower95=lo,upper95=hi,
                        defined_draws=np.isfinite(draws).sum(),min_without_object=np.nanmin(values),
                        max_without_object=np.nanmax(values),without_conflict_observer_r=omitted[p,adj,d]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("assets","data-dir","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    args = parser.parse_args()
    results = defaultdict(list)
    for task in ("3class","4class"):
        task_tables(task,args.assets,args.data_dir,results)
    save(args.out,results)
    print("Verified A15, A36 and A37. Recorded directional pair correlations for both tasks.")
