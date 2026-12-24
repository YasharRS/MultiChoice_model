"""Assemble the A38 35-condition grid and check dependence on the observation boundary."""
from pathlib import Path
from collections import defaultdict
import argparse
import numpy as np
import pandas as pd

from transfer import data, save, masks, RELEASE, EARLY, PREVIOUS, LEVELS
from exposure import integrated, leaders, TIE, ZERO
from rivals import load_choices

DRAWS = 10000
SEED = 38061


def compare(task,assets,data_dir,tables):
    _,cats,y,level,obj,_,rates = data(assets,task)
    k = len(cats)
    people,model,_ = load_choices(task,data_dir,cats,y,level)
    with np.load(assets/task/'input_capsule.npz') as z:
        edges = z['output_tick_edges']
    with np.load(RELEASE/task/'expected.npz') as z:
        idx,ch,ms = [z[key] for key in ('image_indices_0','choice','crossing_time_ms')]
        rep = z['repeat' if k==3 else 'repeat_ids']
        dwell_start = z['dwell_window_start_ms']
    ok = ch>=0
    np.testing.assert_array_equal(ch,model[rep,idx])
    tick = np.rint(ms[ok]*10).astype(int)
    selected,choice = idx[ok],ch[ok]
    first = np.full(len(y),30001)
    np.minimum.at(first,selected,tick)
    assert (first[selected]<=tick).all() and tick.min()>EARLY
    elapsed = np.rint(dwell_start[ok]*10).astype(int)
    assert elapsed.min()>=909
    # The earliest observed dwell begins at 90.9 ms across the tasks. This is
    # an additional fixed-time check, chosen after inspecting the archive.
    cutoffs = dict(before_dwell=np.full(len(tick),909), common=np.full(len(tick),EARLY),
                   first_crossing=first[selected], own_crossing=tick)
    results = {}
    for key,stop in cutoffs.items():
        assert (stop<=tick).all()
        expected = integrated(rates,edges,selected,stop)
        results[key] = leaders(expected)
    # Independent participant and repeat draws preserve the full condition grid.
    rng = np.random.default_rng(SEED+k)
    person_weights = rng.multinomial(20,np.full(20,1/20),size=DRAWS)
    model_weights = rng.multinomial(10,np.full(10,.1),size=DRAWS)
    for category,lv,u in masks(cats,y,level):
        use = u[selected]
        meta = dict(task=task,category=category,replacement_pct=lv)
        for key,ld in results.items():
            row = ld[use]
            assert len(row)
            matches = row==choice[use]
            have = row>=0
            tables['cutoffs'].append(dict(**meta,boundary=key,paths=int(use.sum()),
                images_with_choice=int(np.unique(selected[use]).size),
                images_no_choice=int(u.sum()-np.unique(selected[use]).size),
                before_or_at_crossing=int((cutoffs[key][use]<=tick[use]).sum()),
                median_cutoff_ms=np.median(cutoffs[key][use])/10,zero=int((row==ZERO).sum()),
                tie=int((row==TIE).sum()),matches=int(matches.sum()),match_pct=100*matches.mean(),
                match_unique_pct=100*matches[have].mean() if have.any() else None,
                target_led=int((row==y[selected[use]]).sum())))
        if category=='all':
            continue
        eligible = (people[:,u]>=0).sum(1)
        correct = (people[:,u]==y[u]).sum(1)
        rate = (model[:,u]==y[u]).mean(1)*100
        h = 100*correct.sum()/eligible.sum()
        w = rate.mean()
        ph = 100*(person_weights@correct)/(person_weights@eligible)
        pw = model_weights@rate/10
        lo,hi = np.quantile(pw-ph,[.025,.975])
        tables['accuracy'].append(dict(**meta,objects=len(np.unique(obj[u])),
            human_trials=int(eligible.sum()),human_accuracy_pct=h,wang_accuracy_pct=w,
            wang_minus_human_pp=w-h,lower95=lo,upper95=hi))


def combine(src,out,tables):
    keys = ['task','category','replacement_pct']
    def cells(d):
        d=d[d.category!='all'].copy()
        d['replacement_pct']=d.replacement_pct.astype(int)
        assert len(d)==35 and not d.duplicated(keys).any()
        return d.set_index(keys).sort_index()
    def read(key):
        return pd.read_csv(src/(key+'.csv'))
    cuts = pd.DataFrame(tables['cutoffs'])
    early = cells(cuts[cuts.boundary=='common'])
    stop = cells(cuts[cuts.boundary=='own_crossing'])
    exposure = cells(read('exposure_summary'))
    np.testing.assert_array_equal(early.matches,exposure.early_matches)
    np.testing.assert_array_equal(stop.matches,exposure.choice_matches)
    np.testing.assert_array_equal(stop.paths,exposure.resolved)
    win=read('windows')
    d=cells(win[win.window=='first35'])[['images','no_input','unique_target','unique_rival','tied',
        'target_minus_best','target_minus_avg','target_lead_ms','total_events','target_share_active_pct']]
    d.columns=['early_'+name if name!='images' else name for name in d]
    np.testing.assert_array_equal(d.early_tied*10,exposure.early_tie_all)
    np.testing.assert_array_equal(d.early_no_input*10,exposure.early_zero_all)
    d=d.join(exposure[['paths','resolved','timeout','median_crossing_ms','mean_exposure_pct',
                       'early_match_pct','choice_match_pct']])
    intervals=read('exposure_intervals')
    for key in ('mean_exposure_pct','choice_match_pct'):
        bounds=cells(intervals[intervals.metric==key])[['lower95','upper95']]
        d=d.join(bounds.add_prefix(key+'_'))
    d=d.join(cells(pd.DataFrame(tables.pop('accuracy'))))
    ref=cells(pd.read_csv(PREVIOUS/'files/vision_cells.csv'))
    for col in ['human_accuracy_pct','wang_accuracy_pct','wang_minus_human_pp']:
        np.testing.assert_allclose(d[col],ref[col],atol=1e-8,rtol=0)
    np.testing.assert_array_equal(d.timeout,ref.timeout_count)
    assert not d.isna().any().any() and (d.paths==360).all() and (d.images==36).all()
    tables['transfer_cells']=d.reset_index().to_dict('records')
    save(out,tables)
    print('Verified all 35 conditions against A37 and both A38 exposure summaries.')


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--assets',required=True,type=Path)
    cli.add_argument('--data-dir',required=True,type=Path)
    cli.add_argument('--source',required=True,type=Path,help='Tables from transfer.py and exposure.py')
    cli.add_argument('--out',required=True,type=Path)
    args = cli.parse_args()
    tables = defaultdict(list)
    for task in ['3class','4class']:
        compare(task,args.assets,args.data_dir,tables)
    combine(args.source,args.out,tables)
