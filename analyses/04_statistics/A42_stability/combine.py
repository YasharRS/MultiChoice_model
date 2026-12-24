"""Join the 35 matched conditions and summarize sensitivity without a composite score."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CAT = HERE.parents[1]
KEY = ['task','category','replacement_pct']
METRICS = ['accuracy_pct','departure_ms','confidence']


def check(x,y):
    np.testing.assert_allclose(x,y,atol=1e-7,rtol=0)


def make(src,out):
    def table(name):
        return pd.read_csv(src/(name+'.csv'))
    def index(df):
        d = df.astype({'replacement_pct':int}).set_index(KEY).sort_index()
        assert d.index.is_unique and len(d)==35
        return d
    a = index(pd.read_csv(CAT/'01_behavior/A40_fit/files/fit_cells.csv'))
    grid = a[['paths','timeouts','C1_coverage_pct']].copy()
    trials = table('readout_cells')
    local = trials[trials.scope=='local']
    groups = local.groupby(KEY)
    assert (groups.size()==11).all()
    reps = table('repeats_cells')
    sam = table('sampling_cells')
    visual = table('visual_deletions')
    v = index(visual.query('category!="all" and horizon=="crossing" and deletion=="sites"'))
    edits = table('visual_sweep').query('category!="all" and horizon=="crossing" and parameter=="delay_ms"')
    grid['input_match_pct'] = v.baseline_match_pct
    grid['max_site_change_pp'] = v.max_abs_match_pp
    grid['any_site_changed_pct'] = v.any_changed_pct
    for delay,key in [(5,'delay5_match_delta_pp'),(16.7,'delay16_7_match_delta_pp')]:
        grid[key] = index(edits[edits.value==delay]).match_delta_pp
    grid['max_changed_paths'] = groups.changed.max()
    grid['max_switched_paths'] = groups.switched.max()
    grid['max_timeout_change'] = (local.set_index(KEY).timeouts-local.set_index(KEY).index.map(
        a.timeouts)).abs().groupby(level=KEY).max()
    rows = []
    for metric in METRICS:
        gap = a[metric+'_gap']
        sample = index(sam[sam.metric==metric])
        subset = reps[reps.metric==metric]
        half = index(subset[subset.repeats==5])
        nine = index(subset[subset.repeats==9])
        check(sample.gap,gap)
        check(half.full_gap,gap)
        col = metric+'_gap'
        test = local.set_index(KEY)[col]
        original = test.index.map(gap)
        same = ((test*np.asarray(original)>0)&(test.abs()>1e-9)).groupby(level=KEY).sum()
        assert (abs(gap)>1e-9).all()
        span = groups[metric+'_shift'].agg(['min','max']).abs().max(axis=1)
        view = pd.DataFrame(dict(gap=gap,half_min=half.gap_min,half_max=half.gap_max,
            half_stable=half.same_sign_all,nine_stable=nine.same_sign_all,people_rms=sample.people_rms,
            objects_rms=sample.objects_rms,repeats_rms=sample.repeats_rms,
            crossed_low=sample.crossed_lo95,crossed_high=sample.crossed_hi95,
            crossed_same_sign_pct=sample.crossed_same_sign_pct,local_min=groups[col].min(),
            local_max=groups[col].max(),local_max_shift=span,local_same_sign=same,
            largest_source=sample.largest_source))
        grid = grid.join(view.add_prefix(metric+'_'),validate='one_to_one')
        for task,f in view.groupby(level='task'):
            i = f.local_max_shift.idxmax()
            rows.append(dict(task=task,metric=metric,conditions=len(f),half_stable=f.half_stable.sum(),
                nine_stable=f.nine_stable.sum(),local_stable=(f.local_same_sign==11).sum(),
                local_and_half=((f.local_same_sign==11)&f.half_stable).sum(),
                crossed_interval_excludes_zero=(f.crossed_low*f.crossed_high>0).sum(),
                largest_people=(f.largest_source=='people').sum(),largest_objects=(f.largest_source=='objects').sum(),
                largest_repeats=(f.largest_source=='repeats').sum(),max_local_shift=f.local_max_shift.max(),
                max_category=i[1],max_replacement_pct=i[2]))
    assert not grid.isna().any().any()
    out.mkdir(exist_ok=True,parents=True)
    for name,v in [('stability_cells',grid.reset_index()),('stability_summary',pd.DataFrame(rows))]:
        v.to_csv(out/(name+'.csv'),index=False,lineterminator='\n',float_format='%.12g')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=HERE/'files')
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('Enable assertions.')
    make(args.source,args.out)
