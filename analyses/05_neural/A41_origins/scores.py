"""Compare normalized intermediate shares with actual human choices on matched images."""
import argparse
from collections import defaultdict
from importlib import import_module
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CAT = HERE.parents[1]
sys.path.insert(0, str(CAT))
a40 = import_module("01_behavior.A40_fit.images")
STAGES = ("counts", "allocation", "input", "pools", "choice")
CUTOFFS = ("90.7", "101.7", "crossing")


def check(x, y):
    np.testing.assert_allclose(x, y, rtol=0, atol=1e-9)


def normalize(x):
    """Preserve all ties. With zero mass use a uniform distribution over named options."""
    s = x.sum(-1, keepdims=True)
    return np.divide(x, s, out=np.full(x.shape, 1/x.shape[-1]), where=s>0)


def traces(visual, cache, task, cats, cell, prob):
    k, n = len(cats), len(cell)
    with np.load(visual/(task+".npz")) as z:
        check(z["index"], np.arange(n))
        check(z["target"], cell//5)
        check(z["replacement"], np.array(a40.LEVELS)[cell%5])
        np.testing.assert_array_equal(z["classes"],cats)
        edges, prefix, allocation, rates = [z[name] for name in
            ("output_ticks", "prefix_counts", "allocation", "rates_hz")]
        check(prefix,z["new_events"].cumsum(1))
        check(allocation,normalize(np.exp(prefix-prefix.max(-1,keepdims=True))))
        check(rates,rates.sum(-1,keepdims=True)*allocation)
        assert edges[0]==667 and edges[-1]==5667
    with np.load(cache/(task+".npz")) as z:
        image, rep, choice, ms = [z[name] for name in ("image","repeat","choice","commit_ms")]
        check(np.sort(rep*n+image), np.arange(10*n))
        np.testing.assert_array_equal(z["classes"],cats)
        check(z["label"],(cell//5)[image])
        check(z["noise"],np.array(a40.LEVELS)[cell[image]%5])
        fixed = z["fixed"][:,[24,35]]
        check(z["time"][[24,35]],[90.7,101.7])
        check(z["widths"][2],50)
        at_choice = z["scales"][:,2,1]
        native = z["scales"][:,0 if k==3 else 4,1]
        check(z["widths"],[20,35,50,100,195])
        check(z["scales"][:,2,0],fixed[:,1])
        saved = z["dose"]
    with np.load(a40.RELEASE/task/"expected.npz") as z:
        check(choice,z["choice"])
        check(ms,z["crossing_time_ms"])
        check(image,z["image_indices_0"])
        check(rep,z["repeat" if k==3 else "repeat_ids"])
    hit = choice>=0
    assert (np.isfinite(ms)==hit).all() and ms[hit].min()>101.7
    order = np.argsort(image*10+rep).reshape(n,10)
    check(np.eye(k+1)[choice][order].mean(1),prob)
    for m,name in enumerate(CUTOFFS):
        stopping = name=="crossing"
        valid = hit if stopping else np.ones(len(hit),bool)
        cutoff = np.rint(np.where(hit,10*ms,667)).astype(int) if stopping else np.full(len(ms),[907,1017][m])
        duration = np.clip(cutoff[:,None]-edges[:-1],0,np.diff(edges))
        check(duration.sum(1), np.clip(cutoff-667,0,5000))
        dose = np.einsum("nb,nbk->nk",duration/10000,rates[image])
        if m:
            check(dose,saved[:,m-1])
        # A bin contributes iff its left edge precedes the cutoff. The whole
        # prefix count for that bin was known when its first tick began.
        j = np.maximum(0,np.searchsorted(edges[:-1],cutoff,side="left")-1)
        cnt = prefix[image,j]
        check(cnt[valid].sum(1)==0,dose[valid].sum(1)==0)
        pools = at_choice if stopping else fixed[:,m]
        assert (pools[valid].sum(1)>0).all()
        def estimate(x):
            rows = np.column_stack([x*valid[:,None],~valid])
            check(rows.sum(1),1)
            return rows[order].mean(1)
        models = np.stack([estimate(normalize(cnt)),estimate(allocation[image,j]),
            estimate(normalize(dose)),estimate(normalize(pools)),prob],axis=1)
        check(models.sum(2),1)
        if stopping:
            check(models[:,:,-1],np.tile(prob[:, -1:],(1,len(STAGES))))
        else:
            check(models[:,:-1,-1],0)
        silent = ((dose.sum(1)==0)&valid)[order].any(1)
        # A second comparison carries the same observed omissions at every
        # time to isolate changes of observation boundary on matched paths.
        matched = models.copy()
        if not stopping:
            check(pools.sum(1)>0,np.ones(len(hit),bool))
            for q,values in enumerate([normalize(cnt),allocation[image,j],normalize(dose),normalize(pools)]):
                matched[:,q] = np.column_stack([values*hit[:,None],~hit])[order].mean(1)
        check(matched.sum(2),1)
        check(matched[:,:,-1],np.tile(prob[:, -1:],(1,len(STAGES))))
        native_share = None
        if stopping:
            check(native[hit].argmax(1),choice[hit])
            native_share = estimate(normalize(np.where(hit[:,None],native,0)))
            check(native_share[:,-1],prob[:,-1])
        yield name,models,silent,matched,native_share


def scores(p, h, cell):
    """Per-image Brier and its exact decomposition around uniform named choices."""
    k = p.shape[-1]-1
    omissions = p[:,:,-1]
    centered = p[:,:,:k]-(1-omissions[:,:,None])/k
    concentration = np.sum(centered**2,axis=2)
    alignment = 2*np.sum(centered*(h[:,None,:k]-1/k),axis=2)
    cost = (1+1/k)*omissions**2
    loss = 1+(p*p).sum(2)-2*(p*h[:,None,:]).sum(2)
    check(loss,1-1/k+concentration-alignment+cost)
    # Permuting entire vectors within a condition preserves their concentration
    # and omission costs. The expected inner product pairs each vector with the
    # mean observer vector over its 36 images.
    centroid = np.stack([h[cell==v].mean(0) for v in range(k*5)])[cell]
    random = 1+(p*p).sum(2)-2*(p*centroid[:,None,:]).sum(2)
    return dict(brier=loss,concentration=concentration,alignment=alignment,omission_cost=cost,
                random_brier=random,top_pct=100*p[:,:,:k].max(2),omission_pct=100*omissions)


def analyze(task, args, out):
    cats,cell,group,_,_,df,_,prob = a40.load(args.data_dir,task)
    k,n = len(cats),len(cell)
    count,h,_ = a40.human(df,n,k)
    weight = a40.object_weights(k,cell,group)
    archive = HERE.parents[1]/"01_behavior/A40_fit/files"
    baseline = pd.read_csv(archive/"images_choices.csv",dtype={"replacement_pct":str})
    baseline = baseline[baseline.task==task].set_index(["category","replacement_pct"])
    interval = pd.read_csv(archive/"images_choice_intervals.csv")
    ref = interval[(interval.task==task)&(interval.measure=="wang_brier")].iloc[0]
    earlier = {}
    for cutoff,p,silent,matched,native in traces(args.visual,args.cache,task,cats,cell,prob):
        results = scores(p,h,cell)
        paired = scores(matched,h,cell)
        if cutoff!="crossing":
            earlier[cutoff] = paired
        else:
            check(paired["brier"],results["brier"])
            extra = scores(np.stack([p[:,3],native,p[:,4]],axis=1),h,cell)
            check(extra["brier"][:,[0,2]],results["brier"][:,3:])
        brier = results["brier"]
        # Independent direct scoring of observed labels, weighted equally by image.
        idx = df.vision_sample_index.to_numpy()
        targets = np.eye(k+1)[df.choice_vision.to_numpy()]
        direct = ((p[idx]-targets[:,None,:])**2).sum(2)
        reconstructed = np.zeros_like(brier)
        np.add.at(reconstructed,idx,direct/count[idx,None])
        check(reconstructed,brier)
        for cat,v,sel in a40.groups(cats,cell):
            info = dict(task=task,category=cat,replacement_pct=v,cutoff=cutoff,
                        images=sel.sum(),trials=count[sel].sum(),objects=len(np.unique(group[sel])),
                        silent_images=silent[sel].sum())
            means = {key:x[sel].mean(0) for key,x in results.items()}
            old = baseline.loc[(cat,str(v))]
            check([means["brier"][-1],means["random_brier"][-1],means["top_pct"][-1]],
                  [old.wang_brier,old.random_expected_brier,old.wang_top_pct])
            w = weight[:,sel]
            samples = (w@brier[sel])/w.sum(1,keepdims=True)
            lo,hi = np.quantile(samples,[.025,.975],axis=0)
            if cat==v=="all":
                check([lo[-1],hi[-1]],[ref.lower95,ref.upper95])
            if cutoff=="crossing":
                for time,first in earlier.items():
                    diff = paired["brier"][sel]-first["brier"][sel]
                    check(diff[:,-1],0)
                    ci = np.quantile((w@diff)/w.sum(1,keepdims=True),[.025,.975],axis=0)
                    for j,stage in enumerate(STAGES[:-1]):
                        delta_c,delta_a = [(paired[key][sel,j]-first[key][sel,j]).mean()
                                           for key in ("concentration","alignment")]
                        check(diff[:,j].mean(),delta_c-delta_a)
                        out["cutoffs"].append(dict(task=task,category=cat,replacement_pct=v,
                            fixed_ms=float(time),stage=stage,images=sel.sum(),
                            omission_pct=means["omission_pct"][-1],
                            fixed_brier=first["brier"][sel,j].mean(),
                            crossing_brier=paired["brier"][sel,j].mean(),
                            delta_brier=diff[:,j].mean(),lower95=ci[0,j],upper95=ci[1,j],
                            delta_concentration=delta_c,delta_alignment=delta_a))
                labels = ("pools","native","choice")
                for j in [0,1]:
                    step = {key:np.diff(x[sel,j:j+2],axis=1)[:,0] for key,x in extra.items()}
                    check(step["brier"],step["concentration"]-step["alignment"])
                    lo2,hi2 = np.quantile((w@step["brier"])/w.sum(1),[.025,.975])
                    out["readout"].append(dict(**info,earlier=labels[j],later=labels[j+1],
                        native_ms=20 if k==3 else 195,before=extra["brier"][sel,j].mean(),
                        after=extra["brier"][sel,j+1].mean(),delta_brier=step["brier"].mean(),
                        lower95=lo2,upper95=hi2,delta_concentration=step["concentration"].mean(),
                        delta_alignment=step["alignment"].mean()))
            for j,stage in enumerate(STAGES):
                out["stages"].append(dict(**info,stage=stage,uniform_brier=1-1/k,
                    **{key:x[j] for key,x in means.items()},lower95=lo[j],upper95=hi[j]))
            for i,j in [(0,1),(1,2),(2,3),(3,4),(0,2),(2,4),(0,4)]:
                a,b = np.quantile(samples[:,j]-samples[:,i],[.025,.975])
                delta = {key:x[j]-x[i] for key,x in means.items()}
                check(delta["brier"],delta["concentration"]-delta["alignment"]+delta["omission_cost"])
                out["changes"].append(dict(**info,earlier=STAGES[i],later=STAGES[j],
                    delta_brier=delta["brier"],lower95=a,upper95=b,
                    delta_concentration=delta["concentration"],delta_alignment=delta["alignment"],
                    delta_omission_cost=delta["omission_cost"]))
        active = ~silent & ((prob[:,-1]<1) if cutoff=="crossing" else True)
        for label,sel in [("active",active),("all_resolved",prob[:,-1]==0),
                          ("active_all_resolved",~silent&(prob[:,-1]==0))]:
            for j,stage in enumerate(STAGES):
                out["sensitivity"].append(dict(task=task,cutoff=cutoff,support=label,stage=stage,
                    images=sel.sum(),trials=count[sel].sum(),brier=brier[sel,j].mean(),
                    trial_brier=np.average(brier[sel,j],weights=count[sel]),
                    trial_brier_full=np.average(brier[:,j],weights=count)))
        if k==3:
            valid = df[~df.metadata_source_conflict]
            n2,h2,_ = a40.human(valid,n,k)
            x = scores(p,h2,cell)["brier"]
            for j,stage in enumerate(STAGES):
                out["sensitivity"].append(dict(task=task,cutoff=cutoff,support="exclude_conflict_schedule",
                    stage=stage,images=n,trials=n2.sum(),brier=x[:,j].mean(),
                    trial_brier=np.average(x[:,j],weights=n2),trial_brier_full=np.average(brier[:,j],weights=count)))
        print(task,cutoff,"scores",np.round(brier.mean(0),5),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data-dir","visual","cache","out"):
        parser.add_argument("--"+name,required=True,type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions for checks against archived observations.")
    tables = defaultdict(list)
    for task in ["3class","4class"]:
        analyze(task,args,tables)
    args.out.mkdir(exist_ok=True,parents=True)
    for name,rows in tables.items():
        pd.DataFrame(rows).to_csv(args.out/("scores_"+name+".csv"),index=False,
                                   float_format="%.12g",lineterminator="\n")
