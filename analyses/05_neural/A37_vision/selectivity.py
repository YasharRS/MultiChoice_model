"""Describe individual Conv3 first-event selectivity and the fixed R10 pools.

All unit and image computations stay in memory. Output contains aggregate tables.
"""
import argparse
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
RELEASE = HERE.parents[2] / "publication/r10"
sys.path[:0] = [str(RELEASE), str(RELEASE/"runtime/native_source")]
import replay

LEVELS = (68, 74, 80, 86, 92)


def data(assets, task):
    if not __debug__:
        raise RuntimeError("Release validation requires assertions")
    folder = assets/task
    replay.verify_release(task, assets, inputs_only=True)
    rates = replay.check_inputs(task, folder)
    with np.load(folder/"conv3_first_bin.npz") as z:
        first = z["first_bin"]
    with np.load(RELEASE/"reference/aggregate_reference.npz") as z:
        cats, labels, noise, sources = [z[f"{task}__{key}"] for key in
                                         ("classes", "labels", "noise", "source_id")]
    with np.load(folder/"selected_pools.npz") as z:
        np.testing.assert_array_equal(cats, z["classes"])
        pools = [z[str(c)+"_neuron_ids_0"].astype(int) for c in cats]
    assert all(len(set(sources[noise == p])) == len(cats)*36 for p in LEVELS)
    assert len(set(sources)) == len(cats)*36
    for c in range(len(cats)):
        assert len(np.unique(sources[labels == c])) == 36
    objects = np.array([name.split("-")[0] for name in sources])
    assert len(set(objects)) == {3:29, 4:39}[len(cats)]
    assert all(len(set(labels[objects == name])) == 1 for name in set(objects))
    return first, cats, labels, noise, objects, pools, rates


def paired_onsets(task, x, level, obj, y, cats, set_name, tables):
    """Compare identical spatial sites on the same source view at the two endpoints."""
    with np.load(RELEASE/"reference/aggregate_reference.npz") as z:
        source = z[task+"__source_id"]
    a,b = [np.flatnonzero(level==p)[np.argsort(source[level==p])] for p in (68,92)]
    for vec in (source,obj,y):
        np.testing.assert_array_equal(vec[a],vec[b])
    left,right = x[a],x[b]
    both = (left>0)&(right>0)
    shift = right.astype(np.int16)-left
    n = both.sum(1)
    # Denominator is the number of sites for each image. Average views within objects.
    metrics = {"both_pct":100*both.mean(1), "lost_pct":100*((left>0)&(right==0)).mean(1),
               "gained_pct":100*((left==0)&(right>0)).mean(1),
               "neither_pct":100*((left==0)&(right==0)).mean(1)}
    for name,test in [("later_pct",shift>0),("same_pct",shift==0),("earlier_pct",shift<0)]:
        metrics[name] = np.divide(100*(both&test).sum(1),n,out=np.full(len(n),np.nan),where=n>0)
    metrics["paired_shift_bins"] = np.divide((shift*both).sum(1),n,out=np.full(len(n),np.nan),where=n>0)
    for name in ["all", *cats]:
        mask = (cats[y[a]]==name) if name!="all" else np.ones(len(a),bool)
        ids = np.unique(obj[a][mask])
        row = dict(task=task,subset=set_name,category=name,units=x.shape[1],objects=len(ids),
                   views=int(mask.sum()),views_with_pairs=int((mask&(n>0)).sum()),
                   paired_sites_across_views=int(n[mask].sum()))
        for key,measure in metrics.items():
            vals = [measure[(obj[a]==o)&np.isfinite(measure)] for o in ids]
            means = np.array([v.mean() for v in vals if len(v)])
            row[key] = means.mean() if len(means) else None
        row["objects_with_pairs"] = len(means)
        row["objects_later_on_average"] = int((means>0).sum())
        np.testing.assert_allclose(sum(row[key] for key in list(metrics)[:4]),100)
        np.testing.assert_allclose(sum(row[key] for key in list(metrics)[4:7]),100)
        tables["paired_onsets"].append(row)


def save(folder, tables):
    folder.mkdir(exist_ok=True, parents=True)
    for key, rows in tables.items():
        d = pd.DataFrame(rows)
        d.to_csv(folder/(key+".csv"), index=False, float_format="%.12g", lineterminator="\n")


def rank_vectors(x):
    ranks = rankdata(x, axis=1, method="average")
    centered = ranks - ranks.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(centered, axis=1, keepdims=True)
    return np.divide(centered, norm, out=np.full_like(centered, np.nan), where=norm>0)


def analyze(task, assets, tables):
    first, cats, y, level, obj, pools, _ = data(assets, task)
    k, n = len(cats), first.shape[1]
    counts = np.bincount(np.concatenate(pools), minlength=n)
    for mult in range(k+1):
        tables["multiplicity"].append(dict(task=task, memberships=mult,
            unique_units=int((counts == mult).sum()), total_memberships=int(mult*(counts == mult).sum())))
    for j, a in enumerate(pools):
        for h, b in enumerate(pools):
            both = len(np.intersect1d(a, b))
            tables["overlap"].append(dict(task=task, pool=cats[j], other=cats[h],
                members=len(a), exclusive=int((counts[a] == 1).sum()),
                shared=both, jaccard=both/(len(a)+len(b)-both)))
    for cut in [5, 30]:
        fired = (first > 0) & (first <= cut)
        for lev in LEVELS:
            # Each unit's entry is the number of images (out of 36) evoking a first event.
            hits = np.stack([fired[(level == lev) & (y == c)].sum(0)
                             for c in range(k)], axis=1)
            assert hits.max() <= 36
            top = hits.max(1)
            unique = (hits == top[:,None]).sum(1) == 1
            if lev == 68:
                # Freeze a reference label at the lowest degradation, excluding tied maxima.
                defined = unique.copy()
                ref = hits.argmax(axis=1)
                rank68 = rank_vectors(hits)
            rho = np.sum(rank68 * rank_vectors(hits), axis=1)
            for subset, use in [("all",counts>=0), ("selected",counts>0), ("unselected",counts==0)]:
                ids = np.flatnonzero(use & defined)
                preferred = hits[ids,ref[ids]]
                other = (hits[ids].sum(1)-preferred)/(k-1)
                kept = top[ids] == preferred
                valid_rho = rho[ids][np.isfinite(rho[ids])]
                tables["stability"].append(dict(task=task, subset=subset, bin=cut, replacement_pct=lev,
                    n_units=use.sum(), unique_at_68=len(ids), flat_or_tied_at_68=use.sum()-len(ids),
                    no_response_current=int((use & (top == 0)).sum()),
                    stable_pct=100*(kept & unique[ids]).mean(),
                    tied_top_pct=100*(kept & ~unique[ids]).mean(), displaced_pct=100*(~kept).mean(),
                    mean_preferred_pct=100*preferred.mean()/36, mean_other_pct=100*other.mean()/36,
                    advantage_pp=100*(preferred-other).mean()/36, valid_rank_pairs=len(valid_rho),
                    mean_spearman=valid_rho.mean() if len(valid_rho) else None))
            for i, ids in enumerate(pools):
                own = hits[ids, i]
                rivals = np.delete(hits[ids], i, axis=1)
                margin = (own - rivals.max(1))*100/36
                row = dict(task=task, pool=cats[i], bin=cut, replacement_pct=lev, members=len(ids))
                tables["pool_preference"].append(dict(**row, aligned=int((margin>0).sum()),
                    tied=int((margin==0).sum()), stronger_rival=int((margin<0).sum()),
                    silent_all_categories=int((top[ids]==0).sum()),
                    aligned_pct=100*(margin>0).mean(), mean_vs_best_rival_pp=margin.mean(),
                    mean_vs_other_pp=100*(own.mean()-rivals.mean())/36,
                    q25_pp=np.percentile(margin,25), median_pp=np.median(margin),
                    q75_pp=np.percentile(margin,75)))
                for j, target in enumerate(cats):
                    activity = hits[ids,j]
                    tables["pool_response"].append(dict(**row, target=target, images=36,
                        mean_active_members=activity.sum()/36, active_pct=100*activity.mean()/36,
                        members_ever_active=np.count_nonzero(activity)))
    # Each unit-event belongs to a physical position. Shared memberships count once here.
    for set_name, ids in [("selected",np.flatnonzero(counts)),("all",slice(None))]:
        x = first[:,ids]
        paired_onsets(task,x,level,obj,y,cats,set_name,tables)
        active = (x>0).sum(1)
        early = ((x>0)&(x<=5)).sum(1)
        assert active.min()>0
        features = np.stack([100*early/x.shape[1], 100*active/x.shape[1], x.sum(1)/active], axis=1)
        object_ids = np.unique(obj)
        values = np.array([[features[(obj == o) & (level == lev)].mean(0)
                            for lev in LEVELS] for o in object_ids])
        labels = np.array([y[obj == o][0] for o in object_ids])
        rng = np.random.default_rng(37021+k)
        groups = [np.flatnonzero(labels == c) for c in range(k)]
        samples = np.concatenate([rng.choice(a, size=(10000,len(a))) for a in groups],axis=1)
        delta = values[:,-1,:]-values[:,0,:]
        assert np.isfinite(delta).all()
        for m, what in enumerate(("active5_pct","active30_pct","mean_first_bin")):
            d = delta[:,m]
            loo = (d.sum()-d)/(len(d)-1)
            lo, hi = np.quantile(d[samples].mean(axis=1),[.025,.975])
            tables["object_changes"].append(dict(task=task,subset=set_name,measure=what,
                n_objects=len(d),mean68=values[:,0,m].mean(),mean92=values[:,-1,m].mean(),
                change=d.mean(),lower95=lo,upper95=hi,min_without_one=loo.min(),
                max_without_one=loo.max(),negative=int((d<0).sum()),positive=int((d>0).sum())))
    print(task, "verified", n, "units and", len(np.flatnonzero(counts)), "distinct selected units")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    tables = defaultdict(list)
    for task in replay.TASKS:
        analyze(task, args.assets, tables)
    save(args.out, tables)
