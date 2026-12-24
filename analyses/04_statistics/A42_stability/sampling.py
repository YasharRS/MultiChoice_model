"""Paired sampling sensitivity of the frozen R10 fit. Export only public aggregates."""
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
fit = import_module("01_behavior.A40_fit.fit")
ARCHIVE = CAT / "01_behavior/A40_fit/files"
METRICS = list(fit.LABELS)
SOURCES = ["people", "repeats", "objects"]


def same(x, y):
    np.testing.assert_allclose(x, y, rtol=0, atol=1e-7)


def divide(x, y):
    return np.divide(x, y, where=y>0, out=np.full_like(x, np.nan, dtype=float))


def summaries(x, grid, ids, n_objects):
    """Keep sufficient statistics for each object, participant or repeat, level and metric."""
    s = np.zeros((n_objects, len(x), 5, 3))
    c = np.zeros_like(s)
    for images in grid:
        for key in np.unique(ids[images[0]]):
            v = x[:, images[:, ids[images[0]]==key]]
            s[key] = np.nansum(v, axis=2)
            c[key] = np.isfinite(v).sum(axis=2)
    return s, c


def estimates(parts, obj_by_category, objects, units, people=False):
    """One object sample with both fixed and resampled unit weights."""
    out = []
    for keys in obj_by_category:
        # Aggregate the selected views before forming each person's confidence mean.
        s, c = [(objects[:,keys] @ v[keys].reshape(len(keys), -1)).reshape(-1,len(units[0]),5,3)
                for v in parts]
        if people:
            s[:,:,:,2] /= np.maximum(1, c[:,:,:,2])
            c[:,:,:,2] = c[:,:,:,2]>0
        def total(v):
            return np.einsum("bu,buld->bld", units, v)
        out.append((divide(s.sum(1), c.sum(1)), divide(total(s), total(c))))
    return tuple(np.concatenate(z, axis=1) for z in zip(*out))


def design(task, grid, src, h, w):
    """Reconstruct the A40 object and unit draws once, then reuse them in all combinations."""
    settings = fit.read(CAT/"02_timing/A08_departure/files/metrics.json")[task]["exploratory_crossed_bootstrap"]
    seed, draws = settings["seed"], settings["draws"]
    assert draws==5000 and seed==675360+int(task[0])
    names, ids = np.unique([s.split("-")[0] for s in src], return_inverse=True)
    keys = [np.unique(ids[row[0]]) for row in grid]
    assert list(map(len,keys))==settings["objects_per_category"]
    same(np.sort(np.concatenate(keys)), np.arange(len(names)))
    rng = np.random.default_rng(seed)
    def sample(n):
        return rng.multinomial(n, np.full(n, 1/n), size=draws)
    objects = np.zeros((draws, len(names)))
    for group in keys:
        objects[:,group] = sample(len(group))
    people, repeats = sample(len(h)), sample(len(w))
    hp = summaries(h, grid, ids, len(names))
    wp = summaries(w, grid, ids, len(names))
    h0, w0 = [fit.centers(*fit.stats(x,grid,x is h)) for x in (h,w)]
    base = w0 - h0
    same(np.abs(base).mean(0), read(task, "fit_summary").mae)
    ones = np.ones((1,len(names)))
    hf, human = estimates(hp, keys, ones, people, people=True)
    wf, wang = estimates(wp, keys, ones, repeats)
    same(hf[0],h0)
    same(wf[0],w0)
    ho, hop = estimates(hp, keys, objects, people, people=True)
    wo, wor = estimates(wp, keys, objects, repeats)
    # Same objects for both sources, with separate whole-unit multipliers.
    gaps = dict(people=w0-human, repeats=wang-h0, objects=wo-ho,
                people_repeats=wang-human, objects_people=wo-hop,
                objects_repeats=wor-ho, crossed=wor-hop)
    same(gaps["people"]+gaps["repeats"]-base, gaps["people_repeats"])
    same(gaps["objects_people"]+gaps["objects_repeats"]-gaps["objects"], gaps["crossed"])
    crossed = gaps["crossed"]
    mae = abs(crossed).mean(1)
    same(np.isfinite(mae).sum(0), settings["valid_draws"])
    same(np.nanquantile(mae,[.025,.95,.975],axis=0), settings["mae_p025_p95_p975"])
    ref = read(task,"cell_intervals")
    same(base,ref.gap.to_numpy().reshape(-1,3))
    same(np.isfinite(crossed).sum(0).ravel(),ref.cross_valid)
    same(np.nanquantile(crossed,.025,axis=0).ravel(),ref.cross_lower95)
    same(np.nanquantile(crossed,.975,axis=0).ravel(),ref.cross_upper95)

    # Changes relative to the same full grid, with one unit left out.
    def drop(n):
        return 1. - np.eye(n)
    view_counts = np.bincount(ids[grid[:,0,:]].ravel())
    changes = {}
    for mode, weights in [("objects",drop(len(names))), ("equal_object",1./view_counts[None])]:
        hc = estimates(hp, keys, weights, people[:1], people=True)[0]
        wc = estimates(wp, keys, weights, repeats[:1])[0]
        changes[mode] = wc-hc
    changes["people"] = w0-estimates(hp,keys,ones,drop(len(h)),people=True)[1]
    changes["repeats"] = estimates(wp,keys,ones,drop(len(w)))[1]-h0
    # Full-grid direct omission checks independent of sufficient statistics.
    for mode, source, sign in [("people",h,-1),("repeats",w,1)]:
        s,n = fit.stats(source,grid,mode=="people")
        omitted = divide(s.sum(0)-s,n.sum(0)-n)
        same(changes[mode],(w0 if sign<0 else -h0)+sign*omitted)
    for i in range(len(names)):
        keep = ids!=i
        def reduced(x):
            y = x.copy()
            y[:,~keep] = np.nan
            return fit.centers(*fit.stats(y,grid,x is h))
        same(changes["objects"][i], reduced(w)-reduced(h))
    return base, gaps, changes


def read(task, name):
    z = pd.read_csv(ARCHIVE/(name+".csv"))
    return z[z.task==task].reset_index(drop=True)


def endpoint(x):
    return (x[:,4::5]-x[:,::5]).mean(1)


def rms(x, axis):
    return np.sqrt(np.nanmean(x*x,axis=axis))


def describe(meta, base, gaps, margin, out):
    """Pointwise summaries of paired gaps. Leave unsupported cells undefined."""
    mae = abs(base).mean(0)
    bias = base.mean(0)
    delta = endpoint(base[None])[0]
    m0 = abs(gaps["people_repeats"]).mean(1)
    for name, d in gaps.items():
        totals = abs(d).mean(1)
        valid = np.isfinite(totals)
        ok = totals<=margin
        complete = valid[:,:2].all(1)
        flags = ok[complete,0].astype(int)+2*ok[complete,1]
        both0 = (m0[complete,:2]<=margin[:2]).all(1)
        assert np.isfinite(m0[complete,:2]).all()
        counts = np.bincount(flags,minlength=4)
        rates = 100*counts/len(flags)
        same(rates.sum(),100)
        lost = (both0 & (flags!=3)).sum()
        gained = (~both0 & (flags==3)).sum()
        same(counts[3],both0.sum()-lost+gained)
        out["joint"].append(dict(task=meta[0]["task"], scheme=name, draws=len(d),valid=len(flags),
            within_both_pct=rates[3], accuracy_only_pct=rates[1], departure_only_pct=rates[2],
            neither_pct=rates[0],within_both=counts[3], fixed_objects_within_both=both0.sum(),
            lost_vs_people_repeats=lost, gained_vs_people_repeats=gained))
        lo,med,q95,hi = np.nanquantile(totals,[.025,.5,.95,.975],axis=0)
        bl,bh = np.nanquantile(d.mean(1),[.025,.975],axis=0)
        change = endpoint(d)
        cl,ch = np.nanquantile(change,[.025,.975],axis=0)
        for j,key in enumerate(meta):
            use = valid[:,j]
            # E|X| minus |EX| isolates the change due to averaging absolute values.
            mean_mae = totals[use,j].mean()
            mean_profile = np.abs(d[use,:,j].mean(0)).mean()
            convexity = mean_mae-mean_profile
            assert convexity>=-1e-10
            same(mean_mae-mae[j], convexity+(mean_profile-mae[j]))
            out["summary"].append(dict(**key,scheme=name,draws=len(d),valid=use.sum(),
                margin=margin[j],mae=mae[j],mae_lo95=lo[j],mae_median=med[j],mae_p95=q95[j],
                mae_hi95=hi[j],within_pct=100*ok[use,j].mean(),
                cell_rms=rms(d[use,:,j]-base[:,j],axis=None),bias=bias[j],bias_lo95=bl[j],bias_hi95=bh[j],
                change=delta[j], change_lo95=cl[j],change_hi95=ch[j],
                change_valid=np.isfinite(change[:,j]).sum(),mean_mae=mean_mae,
                mean_profile_mae=mean_profile,absolute_value_effect=convexity,
                mean_profile_shift=mean_profile-mae[j]))


def cells(cats, meta, base, gaps, changes, out):
    shifts = {name:rms(d-base,0) for name,d in gaps.items()}
    crossed = gaps["crossed"]
    lo,hi = np.nanquantile(crossed,[.025,.975],axis=0)
    for i in range(len(base)):
        for j,key in enumerate(meta):
            g = base[i,j]
            valid = np.isfinite(crossed[:,i,j])
            y = crossed[valid,i,j]
            same_sign = 100*np.mean(y*np.sign(g)>1e-10) if abs(g)>1e-10 else np.nan
            stats = {}
            for name,x in changes.items():
                a = x[:,i,j]
                if name=="equal_object":
                    stats["equal_object_gap"] = a[0]
                else:
                    stats[name+"_max_omit_shift"] = np.nanmax(abs(a-g))
            out["cells"].append(dict(**key,category=cats[i//5],replacement_pct=fit.LEVELS[i%5],gap=g,
                **{name+"_rms":v[i,j] for name,v in shifts.items()},
                largest_source=max(SOURCES,key=lambda s:shifts[s][i,j]),crossed_draws=len(crossed),
                crossed_valid=valid.sum(),crossed_same_sign_pct=same_sign,
                crossed_lo95=lo[i,j],crossed_hi95=hi[i,j],**stats))


def influence(cats, meta, base, changes, margin, out):
    """Leave-one comparisons for complete grids, then for reduced sets of conditions."""
    observed = abs(base).mean(0)
    for j,key in enumerate(meta):
        for mode,z in changes.items():
            x = z[:,:,j]
            valid = np.isfinite(x).all(1)
            x = x[valid]
            mae = abs(x).mean(1)
            bias = x.mean(1)
            shift = abs(x-base[:,j])
            out["influence"].append(dict(**key,source=mode,cases=len(z),valid=valid.sum(),
                mae=observed[j],mae_min=mae.min(),mae_max=mae.max(),max_mae_shift=max(abs(mae-observed[j])),
                max_cell_shift=shift.max(),bias_min=bias.min(),bias_max=bias.max(),
                within_margin=(mae<=margin[j]).sum(),margin=margin[j]))
        for mode,names,idx in [("category",cats,np.arange(len(base))//5),
                               ("level",fit.LEVELS,np.arange(len(base))%5)]:
            for slot,name in enumerate(names):
                kept = base[idx!=slot,j]
                mae = abs(kept).mean()
                out["omissions"].append(dict(**key,removed=mode,label=name,remaining_cells=len(kept),
                    mae=observed[j],remaining_mae=mae,mae_shift=mae-observed[j],remaining_bias=kept.mean(),
                    removed_error_pct=100*abs(base[idx==slot,j]).sum()/abs(base[:,j]).sum()))


def main(input_path, out_path):
    if not __debug__:
        raise RuntimeError("Enable assertions to check all archived results.")
    out = defaultdict(list)
    for task in ("3class","4class"):
        cats, grid, src, _, h, w, _, _, ref, _ = fit.data(input_path,task)
        margin = np.array(ref["margins_accuracy_pp_D_ms_C"])
        same(margin,read(task,"fit_summary").margin)
        base,gaps,changes = design(task,grid,src,h,w)
        meta = [dict(task=task,metric=name,unit=fit.UNIT[j]) for j,name in enumerate(METRICS)]
        describe(meta,base,gaps,margin,out)
        cells(cats,meta,base,gaps,changes,out)
        influence(cats,meta,base,changes,margin,out)
        print(task,"reproduced all A40 estimates and crossed intervals",flush=True)
    fit.save({"sampling_"+name:rows for name,rows in out.items()},out_path)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    main(args.data_dir,args.out)
