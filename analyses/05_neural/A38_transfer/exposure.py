"""Sensory exposure up to each path's recorded R10 crossing, from frozen rates only."""
import argparse
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
import pandas as pd

VISION = Path(__file__).resolve().parents[1]/"A37_vision"
sys.path.insert(0, str(VISION))
from selectivity import data, save, RELEASE, LEVELS

EARLY = 1017   # 101.7 ms on the circuit clock
DRAWS = 10_000
SEED = 38127
TOL = 1e-12
ZERO, TIE = -2, -1


def integrated(rates, edges, idx, end):
    """One dose per path and option, stopping before tick end. Absolute clock in 0.1 ms."""
    ticks = np.clip(end[:, None] - edges[:-1], 0, np.diff(edges))
    np.testing.assert_array_equal(ticks.sum(1), np.clip(end - edges[0], 0, edges[-1]-edges[0]))
    return np.einsum("nt,ntk->nk", ticks / 10_000, rates[idx])


def leaders(dose):
    total = dose.sum(-1)
    top = np.sort(dose, axis=-1)
    close = top[..., -1] - top[..., -2] <= TOL*total
    return np.where(total == 0, ZERO, np.where(close, TIE, dose.argmax(-1)))


def first_events(rates, edges, label):
    """First active left boundary and first interval endpoint with target leading."""
    ticks = np.arange(edges[0], edges[-1])
    index = np.searchsorted(edges, ticks, side="right") - 1
    active = rates.sum(-1) > 0
    assert active.any(1).all()
    onset = edges[active.argmax(1)]
    first = np.full(len(rates), np.inf)
    # Use partial-bin integration on the delivery clock. The event times are
    # right endpoints of the already delivered 0.1 ms intervals.
    width = np.diff(edges)
    full = np.cumsum(rates * width[None, :, None], axis=1)
    base = np.zeros_like(full)
    base[:, 1:] = full[:, :-1]
    for i in range(0, len(rates), 32):
        sl = slice(i, min(i+32, len(rates)))
        vals = base[sl, index] + rates[sl, index] * (ticks+1-edges[index])[None, :, None]
        target = leaders(vals) == label[sl,None]
        first[sl] = np.where(target.any(1), ticks[target.argmax(1)]+1, np.inf)
    assert np.all(first>onset)
    return onset, first


def check_counts(task, frame, image_leads):
    ref = pd.read_csv(VISION/"files/vision_cells.csv")
    for row in ref[ref.task == task].itertuples():
        cells = frame[(frame.category == row.category) & (frame.level == row.replacement_pct)]
        assert len(cells)==360 and cells.image.nunique()==36 and cells.timeout.sum()==row.timeout_count
        assert cells.early_zero.sum()==(36-row.early_positive)*10
        np.testing.assert_allclose(100*cells.correct.mean(),row.wang_accuracy_pct,rtol=0,atol=1e-8)
    if task == "3class":
        cow = frame[(frame.category == "cow") & (frame.level == 80)]
        gate = cow[cow.tick == 1147]
        for z in pd.read_csv(VISION/"files/cow_timing.csv").itertuples():
            lead = image_leads[round(10*z.through_ms)]
            assert len(gate)==z.at_gate and len(cow)==z.paths
            assert (lead[cow.image] == cow.choice).sum()==z.lead_matches
            assert (lead[gate.image] == gate.choice).sum()==z.matches_at_gate
        assert gate.choice_match.sum()==288 and len(gate)==290


def load(assets, task):
    _, cats, y, noise, obj, _, rates = data(assets,task)
    with np.load(assets/task/"input_capsule.npz") as z:
        edges = z["output_tick_edges"]
        assert z["dt_ms"]==.1 and edges[0]==667 and edges[-1]==5667
    with np.load(RELEASE/task/"expected.npz") as z:
        idx, choice, ms, start, timeout = [z[key] for key in
            ("image_indices_0","choice","crossing_time_ms","dwell_window_start_ms","timeout")]
        rep = z["repeat" if task=="3class" else "repeat_ids"]
        assert not z["tie"].any() and not z["pre_stimulus_crossing"].any()
    for r in range(10):
        np.testing.assert_array_equal(np.sort(idx[rep==r]),np.arange(len(y)))
    hit = choice>=0
    np.testing.assert_array_equal(timeout, ~hit)
    assert np.isfinite(ms).tolist()==hit.tolist() and np.isfinite(start).tolist()==hit.tolist()
    def to_ticks(values):
        ticks = np.rint(np.where(hit,values,0)*10).astype(int)
        np.testing.assert_allclose(ticks[hit]/10,values[hit],atol=1e-9,rtol=0)
        return ticks
    tick, dwell = to_ticks(ms), to_ticks(start)
    assert np.all(tick[hit] > EARLY) and np.all(dwell[hit] > edges[0])
    assert np.all((tick-dwell)[hit]==(0 if task=="3class" else 120))
    images = np.arange(len(y))
    fixed = {t:integrated(rates,edges,images,np.full(len(y),t)) for t in [EARLY,1147,5667]}
    fixed_leads = {t:leaders(v) for t,v in fixed.items()}
    whole = fixed[5667].sum(1)
    assert whole.min()>0
    onset, first = first_events(rates, edges, y)
    early = fixed_leads[EARLY][idx]
    correct = choice==y[idx]
    frame = pd.DataFrame(dict(category=cats[y[idx]],level=noise[idx],repeat=rep,image=idx,
        target=y[idx],choice=choice,tick=tick,timeout=~hit,correct=correct,error=hit & ~correct,
        early=early, early_zero=early==ZERO,early_tie=early==TIE,
        early_match=(early>=0)&(early==choice), early_target=early==y[idx]))
    # Never infer a crossing or decision-limited share for a timeout.
    path_id = idx[hit]
    def stopped(t):
        v = integrated(rates,edges,path_id,t[hit])
        return leaders(v), 100*v.sum(1)/whole[path_id]
    lead, fraction = stopped(tick)
    dlead, dfrac = stopped(dwell)
    assert np.all((fraction>=0)&(fraction<=100+1e-9)) and np.all(dfrac<=fraction+1e-9)
    np.testing.assert_array_equal((lead==ZERO),tick[hit]<=onset[path_id])
    target_led = first[path_id]<=tick[hit]
    assert np.all(target_led[lead==y[path_id]])
    for name,x in dict(at_choice=lead,choice_match=lead==choice[hit],
                       dwell_match=dlead==choice[hit],dwell_zero=dlead==ZERO,dwell_tie=dlead==TIE,
                       fraction=fraction,dwell_fraction=dfrac,first_target=target_led,
                       onset_ms=np.where(lead!=ZERO,(onset[path_id]-edges[0])/10,np.nan),
                       first_target_ms=np.where(target_led,(first[path_id]-edges[0])/10,np.nan)).items():
        frame.loc[hit,name] = x.astype(float)
    frame.loc[~hit,"early_match"] = False
    check_counts(task,frame,fixed_leads)
    return frame


def counts(x):
    return dict(paths=len(x),resolved=int((~x.timeout).sum()),correct=int(x.correct.sum()),
                error=int(x.error.sum()),timeout=int(x.timeout.sum()))


def describe(x):
    """All rows in x have a crossing."""
    assert not x.timeout.any()
    row = dict(n=len(x),early_zero=int(x.early_zero.sum()),early_tie=int(x.early_tie.sum()),
               choice_zero=int((x.at_choice==ZERO).sum()),choice_tie=int((x.at_choice==TIE).sum()),
               dwell_zero=int(x.dwell_zero.sum()),dwell_tie=int(x.dwell_tie.sum()),
               first_target_paths=int(x.first_target.sum()),early_matches=int(x.early_match.sum()),
               choice_matches=int(x.choice_match.sum()),dwell_matches=int(x.dwell_match.sum()))
    for key in ["early","choice","dwell"]:
        unique=len(x)-row[key+"_zero"]-row[key+"_tie"]
        row[key+"_unique"]=unique
        row[key+"_match_unique_pct"]=100*row[key+"_matches"]/unique if unique else np.nan
    row.update(mean_exposure_pct=x.fraction.mean(),dwell_exposure_pct=x.dwell_fraction.mean(),
               median_exposure_pct=x.fraction.median(),median_crossing_ms=x.tick.median()/10,
               median_onset_after_input_ms=x.onset_ms.median() if x.onset_ms.notna().any() else np.nan,
               median_target_lead_after_input_ms=x.first_target_ms.median() if x.first_target_ms.notna().any() else np.nan,
               by_150_pct=100*(x.tick<=1500).mean(),early_match_pct=100*x.early_match.mean(),
               dwell_match_pct=100*x.dwell_match.mean(),choice_match_pct=100*x.choice_match.mean(),
               change_match_pp=100*(x.choice_match-x.early_match.astype(float)).mean())
    return row


def summarize(task,frame,out):
    rng = np.random.default_rng(SEED+int(task[0]))
    w = rng.multinomial(10, np.full(10,.1), size=DRAWS)
    groups = [("all","all",frame)]
    for l in LEVELS:
        part = frame[frame.level==l]
        groups.append(("all",l,part))
        groups.extend((name,l,z) for name,z in part.groupby("category"))
    for name,lev,paths in groups:
        meta=dict(task=task,category=name,replacement_pct=lev)
        x = paths[~paths.timeout].copy()
        row = describe(x)
        out["exposure_summary"].append(dict(**meta,**counts(paths),early_zero_all=int(paths.early_zero.sum()),
             early_tie_all=int(paths.early_tie.sum()),**row))
        for result,flag in [("correct",x.correct),("error",x.error)]:
            out["exposure_outcomes"].append(dict(**meta,outcome=result,**describe(x[flag])))
        for key in ("early","at_choice"):
            leader=x[key].to_numpy()
            x[key+"_state"]=np.select([leader==ZERO,leader==TIE,leader==x.target],
                                           ["silent","tie","target"],default="rival")
        for a in ("silent","tie","target","rival"):
            for b in ("silent","tie","target","rival"):
                h=x[(x.early_state==a)&(x.at_choice_state==b)]
                out["exposure_transitions"].append(dict(**meta,early=a,at_choice=b,
                    n=len(h),correct=h.correct.sum(),error=h.error.sum(),
                    same_unique_option=((h.early==h.at_choice)&(h.early>=0)).sum(),
                    early_matches=h.early_match.sum(),choice_matches=h.choice_match.sum()))
        for low,high in [(1017,1146),(1146,1147),(1147,1500),(1500,3000),(3000,5667),(5667,30000)]:
            h=x[(x.tick>low)&(x.tick<=high)]
            out["exposure_timing"].append(dict(**meta,after_ms=low/10,through_ms=high/10,
                n=len(h),correct=h.correct.sum(),error=h.error.sum(),active=(h.at_choice!=ZERO).sum(),
                early_matches=h.early_match.sum(),choice_matches=h.choice_match.sum(),
                mean_exposure_pct=h.fraction.mean(),still_open=int((x.tick>high).sum()+paths.timeout.sum())))
        metrics=dict(mean_exposure_pct=x.fraction,choice_match_pct=100*x.choice_match,
                     early_match_pct=100*x.early_match,dwell_match_pct=100*x.dwell_match,
                     by_150_pct=100*(x.tick<=1500),change_match_pp=100*(x.choice_match-x.early_match.astype(float)))
        vals=pd.DataFrame(metrics)
        totals=vals.groupby(x.repeat).sum().reindex(range(10),fill_value=0)
        n=x.groupby("repeat").size().reindex(range(10),fill_value=0)
        per=totals.div(n.replace(0,np.nan),axis=0)
        by_rep=[counts(p) for r,p in paths.groupby("repeat")]
        for r in range(10):
            out["exposure_repeats"].append(dict(**meta,repeat_0=r,**by_rep[r],**per.loc[r].to_dict()))
        draws=w@n.to_numpy()
        keep=draws>0
        estimates=(w[keep]@totals.to_numpy())/draws[keep,None]
        for i,key in enumerate(metrics):
            lo,hi=np.quantile(estimates[:,i],[.025,.975])
            np.testing.assert_allclose(row[key],totals[key].sum()/len(x),rtol=0,atol=1e-8)
            out["exposure_intervals"].append(dict(**meta,metric=key,resolved=len(x),
                estimate=row[key],lower95=lo,upper95=hi,valid_draws=int(keep.sum()),
                repeat_min=per[key].min(),repeat_max=per[key].max()))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    tables=defaultdict(list)
    for k in [3,4]:
        task=f"{k}class"
        paths=load(args.assets,task)
        summarize(task,paths,tables)
        print(task,counts(paths))
    assert len(tables["exposure_summary"])==47 and len(tables["exposure_repeats"])==470
    save(args.out,tables)
