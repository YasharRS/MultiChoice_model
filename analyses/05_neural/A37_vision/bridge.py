"""Connect the visual representation to the first common circuit window.

The 101.7 ms checkpoint comes from A20. All R10 paths stay in the analysis.
Stored counts and rates are read only. No samples are simulated.
"""
from collections import defaultdict
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

from selectivity import data, save, LEVELS, RELEASE, HERE, replay

A18 = HERE.parent/"A18_dynamics/files/time_course.csv"
A20 = HERE.parent/"A20_temporal/files/temporal_checkpoints.csv"
HUMAN = HERE.parents[1]/"01_behavior/A36_human/files/choices.csv"


def target_difference(a, y):
    return (a.shape[1]*a[np.arange(len(y)),y] - a.sum(1))/(a.shape[1]-1)


def circuit(folder, task, rates, y):
    """Recompute A18/A20 trailing 50 ms population shares from the ten saved repeats."""
    values = np.full((10,len(y)),np.nan)
    replay.verify_release(task,folder.parent)
    raw = folder/"raw"
    files = sorted(raw.glob("r*_b*.npz"))
    assert len(files) == {"3class":50,"4class":60}[task]
    for f in files:
        with np.load(f) as z:
            slots = z["phase"]=="data"
            idx = z["image_indices_0"][slots]
            r = z["repeat"].item()
            assert int(z["pool_size"]) == rates.shape[-1]*120
            np.testing.assert_allclose(z["time_ms"][1017],101.7,atol=1e-8,rtol=0)
            np.testing.assert_allclose(z["input_bin_rates_hz"][slots],rates[idx],atol=1e-11,rtol=0)
            q = z["pool_counts"][slots,:,518:1018].sum(2)
        assert np.isnan(values[r,idx]).all() and (q.sum(1)>0).all()
        values[r,idx] = target_difference(q/q.sum(1,keepdims=True),y[idx])
    assert np.isfinite(values).all()
    return values.mean(0)


def window(rates, edges, tick):
    # Integration until the boundary, using fractional exposure to the final bin.
    width = np.clip(tick-edges[:-1], 0, np.diff(edges)) / 10000
    dose = (rates * width[None,:,None]).sum(1)
    total = dose.sum(1, keepdims=True)
    share = np.divide(dose,total,out=np.full_like(dose,np.nan),where=total>0)
    return dose, share


def corr(x, y):
    if len(x)>2 and np.std(x)>0 and np.std(y)>0:
        return np.corrcoef(x,y)[0,1]
    return np.nan


def summarize(task, assets, tables):
    first, cats, y, level, obj, pools, rates = data(assets,task)
    k = len(cats)
    folder = assets/task
    with np.load(folder/"input_capsule.npz") as z:
        events = z["unit_first_event_by_bin"].astype(float)
        edges = z["output_tick_edges"]
        gain = float(z["task_output_unit_gain"])
        assert z["dt_ms"] == .1
    assert edges[:6].tolist() == [667,834,1000,1167,1334,1500] and edges[-1] == 5667
    protocol = replay.read(RELEASE/task/"protocol.json")
    counts = np.cumsum(events,axis=1)
    score = np.exp(counts-counts.max(2,keepdims=True))
    p = score/score.sum(2,keepdims=True)
    mass = events.sum(2) * gain * protocol["mu0"]
    np.testing.assert_allclose(mass[:,:,None]*p,rates*np.diff(edges)[None,:,None]/10000,
                               rtol=1e-13,atol=1e-13)
    early, early_share = window(rates, edges,1017)
    full, share = window(rates, edges,5667)
    assert np.isfinite(share).all()
    input_margin = target_difference(early,y)
    active5 = 100*((first>0)&(first<=5)).mean(1)
    active30 = 100*(first>0).mean(1)
    target = share[np.arange(len(y)),y]*100
    margin = circuit(folder,task,rates,y)
    with np.load(RELEASE/task/"expected.npz") as z:
        idx, choices, times = [z[key] for key in ("image_indices_0","choice","crossing_time_ms")]
        model = z["cell_choice"]
        rep = z["repeat" if k==3 else "repeat_ids"]
    assert times[choices>=0].min()>101.7
    for i in range(10):
        np.testing.assert_array_equal(np.sort(idx[rep==i]),np.arange(len(y)))
    a18 = pd.read_csv(A18).query("task == @task and time_ms == 101.7").set_index("noise")
    a20 = pd.read_csv(A20).query("task == @task and time_ms == 101.7").iloc[0]
    hu = pd.read_csv(HUMAN).query("task == @task")
    obj_ids = np.unique(obj)
    value = np.stack([input_margin,margin],axis=1)
    obj_values = {}
    for lev in LEVELS:
        use = level == lev
        assert a18.loc[lev,"decision_fraction"]==0
        np.testing.assert_allclose(margin[use].mean(),a18.loc[lev,"mean_margin"],atol=1e-10,rtol=0)
        obj_values[lev] = np.stack([value[use & (obj==o)].mean(0) for o in obj_ids])
        x, z = obj_values[lev].T
        if lev in [68,92]:
            np.testing.assert_allclose(z.mean(),a20["mean"+str(lev)],atol=1e-10,rtol=0)
        tables["early_circuit"].append(dict(task=task,replacement_pct=lev,n_images=use.sum(),
            n_objects=len(x),images_without_dose=int((early[use].sum(1)==0).sum()),
            image_mean_dose_margin=input_margin[use].mean(), image_mean_circuit_margin=margin[use].mean(),
            object_mean_dose_margin=x.mean(),object_mean_circuit_margin=z.mean()))
    delta = obj_values[92]-obj_values[68]
    x,z = delta.T
    labels = np.array([y[obj==o][0] for o in obj_ids])
    rng = np.random.default_rng(37022+k)
    groups = [np.flatnonzero(labels==i) for i in range(k)]
    samples = np.concatenate([rng.choice(a,size=(10000,len(a))) for a in groups],axis=1)
    dx,dz = x[samples], z[samples]
    dx -= dx.mean(1,keepdims=True)
    dz -= dz.mean(1,keepdims=True)
    bs = (dx*dz).sum(1)/np.sqrt((dx**2).sum(1)*(dz**2).sum(1))
    lo,hi = np.quantile(bs,[.025,.975])
    loo = [corr(np.delete(x,i),np.delete(z,i)) for i in range(len(x))]
    centered = delta.copy()
    for g in groups:
        centered[g] -= centered[g].mean(0)
    tables["early_association"].append(dict(task=task,n_objects=len(x),change_input=x.mean(),
        change_circuit=z.mean(),r=corr(x,z),r_centered_by_category=corr(*centered.T),
        lower95=lo,upper95=hi,min_without_object=min(loo),max_without_object=max(loo)))
    mae = []
    for j, name in enumerate(cats):
        for li, lev in enumerate(LEVELS):
            use = (level==lev)&(y==j)
            trials = use[idx]
            assert use.sum()==36 and trials.sum()==360
            row = hu[(hu.replacement_pct==lev)&(hu.target==name)].set_index("response").loc[cats]
            h = row.response_pct.to_numpy()
            m = np.array([(choices[trials]==a).sum() for a in range(k)]+[(choices[trials]<0).sum()])
            np.testing.assert_allclose(m/360,model[j*5+li],rtol=0,atol=1e-10)
            meta = dict(task=task,category=name,replacement_pct=lev,images=36)
            hit = early[use].sum(1)>0
            tables["vision_cells"].append(dict(**meta,n_objects=len(set(obj[use])),
                active5_pct=active5[use].mean(),active30_pct=active30[use].mean(),
                early_positive=int(hit.sum()),early_dose_margin=input_margin[use].mean(),
                early_circuit_margin=margin[use].mean(),full_target_share_pct=target[use].mean(),
                human_accuracy_pct=h[j],wang_accuracy_pct=m[j]/3.6,timeout_count=m[-1],
                share_minus_human_pp=target[use].mean()-h[j],wang_minus_human_pp=m[j]/3.6-h[j]))
            mae.append(abs(target[use].mean()-h[j]))
            for c,label in enumerate(cats):
                tables["option_shares"].append(dict(**meta,response=label,early_positive=int(hit.sum()),
                    early_conditional_share_pct=100*early_share[use,c][hit].mean() if hit.any() else None,
                    full_input_share_pct=100*share[use,c].mean(),
                    human_count=row.n_response.iloc[c],human_trials=row.n_trials.iloc[c],human_pct=h[c],
                    wang_count=m[c],wang_trials=360,wang_pct=m[c]/3.6,timeout_count=m[-1],
                    wang_minus_human_pp=m[c]/3.6-h[c]))
    np.testing.assert_allclose(np.mean(mae),{3:2.493,4:.068}[k],rtol=0,atol=.00051)
    if k==3:
        gate = round(protocol["reader"]["gate_ms"]*10)
        assert gate==1147
        use = (level==80)&(cats[y]=="cow")
        t = use[idx]
        instant = t & np.isclose(times,gate/10)
        assert (choices[t]>=0).all() and times[t].min()==gate/10
        for tick in [1017,gate,5667]:
            dose, frac = window(rates,edges,tick)
            leader = np.where(np.sort(frac,axis=1)[:,-1]-np.sort(frac,axis=1)[:,-2]>1e-12,
                              frac.argmax(1),-1)
            valid = use & (dose.sum(1)>0)
            for i,name in enumerate(cats):
                tables["cow_timing"].append(dict(through_ms=tick/10,option=name,
                    n_images=int(use.sum()),n_active=int(valid.sum()),
                    mean_share_active_pct=100*frac[valid,i].mean(),unique_leads=int((leader[use]==i).sum()),
                    no_unique_lead=int((leader[use]<0).sum()),paths=int(t.sum()),
                    lead_matches=int((leader[idx[t]]==choices[t]).sum()),at_gate=int(instant.sum()),
                    matches_at_gate=int((leader[idx[instant]]==choices[instant]).sum())))
    manifest = replay.read(RELEASE/task/"extraction.json")["rows"]
    keyed = {}
    for i,row in enumerate(manifest):
        assert i==row["index"] and row["label"]==y[i] and row["noise"]==level[i]
        keyed[row["image_sha256"]] = (cats[y[i]],int(level[i]),obj[i],active5[i],active30[i],target[i])
    assert len(keyed)==len(y)
    print(task,"verified",len(idx),"paths. Full input share MAE (pp)",np.mean(mae))
    return keyed


def matched(a,b,tables):
    common = sorted(a.keys()&b.keys())
    assert len(common)==180
    assert all(a[s][:3]==b[s][:3] and a[s][0]=="cow" for s in common)
    for lev in LEVELS:
        keys = [s for s in common if a[s][1]==lev]
        assert len(keys)==36
        obj = np.array([a[s][2] for s in keys])
        for col,metric in enumerate(("active5_pct","active30_pct","full_target_share_pct"),3):
            x,y = [np.array([archive[s][col] for s in keys]) for archive in [a,b]]
            z = y-x
            by_object = np.array([z[obj==o].mean() for o in np.unique(obj)])
            tables["matched_cow"].append(dict(replacement_pct=lev,measure=metric,
                images=len(keys),n_objects=len(by_object),three_choice=x.mean(),four_choice=y.mean(),
                difference_pp=z.mean(),higher_in_four=int((z>0).sum()),ties=int((z==0).sum()),
                object_mean_difference_pp=by_object.mean(),objects_higher_in_four=int((by_object>0).sum())))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    tables=defaultdict(list)
    a,b=[summarize(task,args.assets,tables) for task in replay.TASKS]
    matched(a,b,tables)
    save(args.out,tables)
