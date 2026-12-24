"""Human vs Wang participant profiles and A12 leave-one-person-out checks.

Private records stay in memory. Outputs contain aggregate comparisons only.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
RELEASE = HERE.parents[2]/"publication/r10"
METRICS = ("accuracy", "departure", "confidence")
A12_LABELS = ("Accuracy", "Departure D", "Confidence")
UNITS = ("pp", "ms", "points")
SCALE = (100., 1000., 1.)
N = 20
DRAWS = 10_000


def means(x, axis):
    count = np.isfinite(x).sum(axis=axis)
    return np.divide(np.nansum(x, axis=axis), count, out=np.full(count.shape, np.nan),
                     where=count > 0)


def load(data_dir, task):
    with np.load(RELEASE/"reference/aggregate_reference.npz") as ref:
        names, labels, levels, c1 = [ref[task+"__"+key] for key in
                                    ("classes", "labels", "noise", "confidence_C1_mask")]
    n = len(labels)
    cells = labels*5+(levels-68)//6
    assert set(levels)=={68,74,80,86,92} and np.all(np.bincount(cells)==36)
    summary = HERE.parent/"A06_r10/files/success-results-20261122.json"
    meta = json.loads(summary.read_text(encoding="utf-8-sig"))["tasks"][task]
    np.testing.assert_array_equal(meta["classes"], names)
    with np.load(RELEASE/task/"expected.npz") as z:
        ii, ch, latency, defined, rating = [z[key] for key in (
            "image_indices_0","choice","neural_latency_ms","confidence_valid_C1","confidence_fixed50")]
        rr = z["repeat" if task=="3class" else "repeat_ids"]
        np.testing.assert_array_equal(np.sort(rr*n+ii), np.arange(n*10))
        np.testing.assert_array_equal(defined, c1[ii]&np.isfinite(rating))
        np.testing.assert_array_equal(np.isfinite(latency), ch>=0)
        # Retain seconds and binary outcomes until ranking to preserve the A12 tie convention.
        paths = np.column_stack((ch==labels[ii], latency/1000+meta["DT_offset_s"],
                                 np.where(defined,rating,np.nan)))
        expected = np.column_stack((z["cell_accuracy_percent"]/100,z["cell_DT_s"],z["cell_confidence"]))
    all_model = np.stack([means(paths[cells[ii]==i],0) for i in np.unique(cells)])
    np.testing.assert_allclose(all_model,expected,atol=1e-9,rtol=0)
    model = np.stack([means(paths[ii==j],0) for j in range(n)])
    cols = ["subject_id","vision_sample_index","choice_vision","class_name","noise_level",
            "decision_time_s","confidence_0_100","valid_C","valid_choice","valid_DT"]
    h = pd.read_csv(data_dir/f"behavioral_{task}_DT3_C1.csv", usecols=cols, dtype=str)
    assert h.subject_id.nunique()==N and len(h)=={3:10785,4:14324}[len(names)]
    assert h.valid_choice.eq("True").all() and h.valid_DT.eq("True").all()
    assert not h.duplicated(["subject_id","vision_sample_index"]).any()
    person = pd.factorize(h.subject_id,sort=True)[0]
    ids = h.vision_sample_index.to_numpy(int)
    np.testing.assert_array_equal(h.class_name,names[labels[ids]])
    np.testing.assert_allclose(h.noise_level.to_numpy(float)*100,levels[ids])
    chosen = h.choice_vision.to_numpy(int)
    assert np.all((chosen>=0)&(chosen<len(names)))
    assert h.valid_C.isin(["True","False"]).all()
    valid = h.valid_C.eq("True").to_numpy()
    assert valid.sum()=={3:8350,4:11117}[len(names)] and c1[ids][valid].all()
    human = np.full((N,n,3),np.nan)
    human[person,ids] = np.column_stack((chosen==labels[ids],pd.to_numeric(h.decision_time_s),
        pd.to_numeric(h.confidence_0_100,errors="coerce").where(valid)))
    np.testing.assert_array_equal(np.isfinite(human).sum(axis=(0,1)),[len(h),len(h),valid.sum()])
    all_human = np.stack([means(human[:,cells==j],1) for j in np.unique(cells)],axis=1)
    assert np.isfinite(all_human).all()
    target = {(item["category"],item["noise_percent"]):item for item in meta["cells"]}
    for j in np.unique(cells):
        row = target[names[j//5],68+6*(j%5)]
        np.testing.assert_allclose(all_model[j]*[100,1,1],
                                   row["model_accuracy_pp_D_s_C"],rtol=0,atol=1e-8)
        actual = means(human[:,cells==j],(0,1))
        actual[2] = all_human[:,j,2].mean()
        np.testing.assert_allclose(actual*[100,1,1],row["human_accuracy_pp_D_s_C"],rtol=0,atol=1e-8)
    return names,cells,human,model,all_human,all_model


def leave_one_out(x):
    return (x.sum(axis=0)-x)/(len(x)-1)


def rho(x,y,rank=True):
    y = np.broadcast_to(y,x.shape)
    if rank:
        x = rankdata(x,axis=1,method="average")
        y = rankdata(y,axis=1,method="average")
    x = x-x.mean(1,keepdims=True)
    y = y-y.mean(1,keepdims=True)
    den = np.sqrt((x*x).sum(1)*(y*y).sum(1))
    assert (den>0).all()
    return (x*y).sum(1)/den


def centered(x,cells):
    out = x.copy()
    for j in np.unique(cells):
        sel = cells==j
        out[:,sel] -= out[:,sel].mean(axis=1,keepdims=True)
    return out


def image_agreement(x,m,cells,meta,reference,tables):
    y = leave_one_out(x)
    z = np.broadcast_to(m,x.shape)
    for analysis in ("marginal","condition_centered"):
        a,b,c = [centered(v,cells) for v in (x,y,z)] if analysis=="condition_centered" else (x,y,z)
        w,l = rho(a,c),rho(a,b)
        diff = w-l
        ref = reference.loc[meta["task"],A12_LABELS[METRICS.index(meta["metric"])],analysis]
        assert ref.n_images==x.shape[1]
        np.testing.assert_allclose([w.mean(),l.mean(),diff.mean()],
            [ref.model_person,ref.human_LOPO,ref.model_minus_LOPO],atol=1e-10,rtol=0)
        tables["images"].append(dict(**meta,analysis=analysis,n_images=x.shape[1],
            wang_rho=w.mean(),lopo_rho=l.mean(),difference=diff.mean(),
            lower95=ref.difference_CI_lower,upper95=ref.difference_CI_upper,
            wang_pearson=rho(a,c,False).mean(),lopo_pearson=rho(a,b,False).mean(),
            wang_rho_rounded=rho(a.round(10),c.round(10)).mean(),
            lopo_rho_rounded=rho(a.round(10),b.round(10)).mean(),
            wang_higher_count=int((diff>1e-10).sum()),
            lopo_higher_count=int((diff< -1e-10).sum()),
            tied_count=int((np.abs(diff)<=1e-10).sum()),
            difference_median=np.median(diff),difference_q25=np.quantile(diff,.25),
            difference_q75=np.quantile(diff,.75)))


def profile(x,m,meta,support,weights,tables):
    """Profile MAE against a frozen model and the other 19 people's mean profile."""
    # Centering preserves profile order. Remove sub-numerical differences in equal rates.
    raw = np.round(x,10)
    wang_rank = rho(raw,np.round(m,10)).mean()
    reference_rank = rho(raw,np.round(leave_one_out(x),10)).mean()
    for analysis in ("raw","centered"):
        a = x if analysis=="raw" else x-x.mean(1,keepdims=True)
        b = m if analysis=="raw" else m-m.mean()
        ref = leave_one_out(a)
        w = np.abs(a-b).mean(1)
        l = np.abs(a-ref).mean(1)
        diff = w-l
        # Within each draw exclude all copies of the target identity from its reference.
        total = weights@a
        weighted = np.zeros(DRAWS)
        for i in range(N):
            mult = weights[:,i,None]
            other = (total-mult*a[i])/(N-mult)
            weighted += weights[:,i]*(w[i]-np.abs(a[i]-other).mean(1))/N
        lo,hi = np.quantile(weighted,[.025,.975])
        tables["profiles"].append(dict(**meta,support=support,analysis=analysis,
            n_cells=x.shape[1],wang_mae=w.mean(),lopo_mae=l.mean(),difference=diff.mean(),
            lower95=lo,upper95=hi,wang_lower_count=int((diff< -1e-10).sum()),
            lopo_lower_count=int((diff>1e-10).sum()),tied_count=int((np.abs(diff)<=1e-10).sum()),
            wang_rho=wang_rank,lopo_rho=reference_rank,
            wang_lower_quartile=np.quantile(w,.25),wang_median=np.median(w),wang_upper_quartile=np.quantile(w,.75),
            lopo_lower_quartile=np.quantile(l,.25),lopo_median=np.median(l),lopo_upper_quartile=np.quantile(l,.75),
            difference_median=np.median(diff)))


def compare(task,data_dir,reference,tables):
    names,cells,human,model,all_human,all_model = load(data_dir,task)
    rng = np.random.default_rng(40090+len(names))
    weights = rng.multinomial(N,np.full(N,1/N),size=DRAWS)
    assert weights.max()<N
    for e,metric in enumerate(METRICS):
        meta = dict(task=task,metric=metric,unit=UNITS[e],people=N)
        shared = np.isfinite(human[:,:,e]).all(0)&np.isfinite(model[:,e])
        cc = cells[shared]
        x,m = human[:,shared,e],model[shared,e]
        image_agreement(x,m,cc,meta,reference,tables)
        assert set(cc)==set(cells)
        a = np.stack([x[:,cc==j].mean(axis=1) for j in np.unique(cc)],axis=1)
        b = np.array([m[cc==j].mean() for j in np.unique(cc)])
        for support,p,q in [("available",all_human[:,:,e],all_model[:,e]),("shared",a,b)]:
            p,q = p*SCALE[e],q*SCALE[e]
            profile(p,q,meta,support,weights,tables)
            other = leave_one_out(p)
            for j in np.unique(cells):
                w = np.abs(p[:,j]-q[j])
                l = np.abs(p[:,j]-other[:,j])
                tables["cells"].append(dict(**meta,support=support,category=names[j//5],
                    replacement_pct=68+6*(j%5),shared_images=(cc==j).sum(),
                    participant_mean=p[:,j].mean(),wang=q[j],participant_sd=p[:,j].std(ddof=1),
                    wang_mae=w.mean(),lopo_mae=l.mean(),difference=(w-l).mean(),
                    wang_lower_count=(w<l-1e-10).sum(),lopo_lower_count=(w>l+1e-10).sum(),
                    tied_count=(np.abs(w-l)<=1e-10).sum()))


def main(data_dir,out):
    if not __debug__:
        raise RuntimeError("Enable assertions to check the reference tables.")
    reference = pd.read_csv(HERE.parent/"A12_lopo/files/image_agreement_summary.csv").set_index(
        ["task","endpoint","analysis"])
    tables = {key:[] for key in ("images","profiles","cells")}
    for task in ["3class","4class"]:
        compare(task,data_dir,reference,tables)
    out.mkdir(exist_ok=True,parents=True)
    for key,rows in tables.items():
        frame = pd.DataFrame(rows)
        assert len(frame)==dict(images=12,profiles=24,cells=210)[key]
        assert not frame.isna().any().any()
        frame.to_csv(out/f"participants_{key}.csv",index=False,float_format="%.12g",lineterminator="\n")
    print("Verified A06 profiles and all 12 A12 image contrasts. Wrote three aggregate tables.")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    main(args.data_dir,args.out)
