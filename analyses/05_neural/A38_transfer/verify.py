"""Verify the public A38 tables without trial records or release downloads."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd


def check(source):
    def read(name):
        return pd.read_csv(source/(name+'.csv'),dtype={'replacement_pct':str})
    def same(a,b,atol=1e-8):
        np.testing.assert_allclose(a,b,atol=atol,rtol=0)
    keys = ['task','category','replacement_pct']
    def indexed(d):
        result=d.set_index(keys).sort_index()
        assert result.index.is_unique
        return result
    cells = indexed(read('transfer_cells'))
    assert len(cells)==35 and not cells.isna().any().any()
    same(cells.images,36)
    same(cells.paths,360)
    same(cells.resolved+cells.timeout,cells.paths)
    same(cells.wang_accuracy_pct-cells.human_accuracy_pct,cells.wang_minus_human_pp)
    audit = read('rate_checks')
    same(audit.rate_values.sum(),1350000)
    same(audit.batches.sum(),110)
    same(audit.changed_active_leaders,0)
    assert (audit.max_abs_error_hz<=audit.tolerance_hz).all()
    bins = read('timecourse')
    t = bins[bins.category!='all'].copy()
    options = read('option_bins')
    assert len(t)==1050 and len(options)==3750
    same(t.target_unique+t.rival_unique+t.tied+t.silent,t.images)
    same(t.target_hz+t.average_rival_hz*(t.task.str[0].astype(int)-1),t.total_hz)
    assert (t.strongest_rival_hz>=t.average_rival_hz-1e-8).all()
    summed = options.groupby(keys+['bin']).rate_hz.sum().sort_index()
    rate = t.set_index(keys+['bin']).total_hz.sort_index()
    assert rate.index.is_unique
    pd.testing.assert_index_equal(summed.index,rate.index)
    same(summed,rate)
    w = read('windows')
    same(w.unique_target+w.unique_rival+w.no_input+w.tied,w.images)
    same(w.target_lead_ms+w.rival_lead_ms+w.tie_ms+w.silent_ms,w.end_ms-w.start_ms)
    assert (w.target_minus_best<=w.target_minus_avg+1e-8).all()
    assert (w.best_rival_events<=w.sum_of_binwise_best+1e-8).all()
    whole = indexed(w[w.window=='whole'])
    parts = w[w.window.str.startswith('segment')].groupby(keys)
    for name in ['target_events','total_events','target_lead_ms','silent_ms']:
        same(parts[name].sum().reindex(whole.index),whole[name])
    # Independently integrate the published steps over the two key windows.
    for name,end in [('first35',101.7),('whole',566.7)]:
        ref = indexed(w[(w.category!='all')&(w.window==name)])
        t['seconds']=(np.minimum(t.end_ms,end)-t.start_ms).clip(lower=0)/1000
        for series,col in [('target_hz','target_events'),('total_hz','total_events'),
                           ('strongest_rival_hz','sum_of_binwise_best')]:
            x=t.assign(events=t.seconds*t[series]).groupby(keys).events.sum()
            same(x.reindex(ref.index),ref[col])
        opt=options.assign(seconds=(np.minimum(options.end_ms,end)-options.start_ms).clip(lower=0)/1000)
        actual=opt.assign(events=opt.seconds*opt.rate_hz).groupby(keys+['option']).events.sum()
        targets=read('option_windows')
        expected=targets[targets.window==name].set_index(keys+['option']).mean_events
        same(actual.reindex(expected.index),expected)
    changes = read('leader_changes')
    same(changes.agree+changes.changed,changes.both_unique)
    same(changes.target_to_rival+changes.rival_to_target+changes.rival_to_other,changes.changed)
    s = read('shape')
    same(s.rival_top95+s.target_top95,s.top95)
    assert ((s.top99<=s.top95)&(s.top95<=s.active_bins)&(s.active_bins<=s.image_bins)).all()
    choice = indexed(read('exposure_summary'))
    same(choice.resolved,choice.correct+choice.error)
    same(choice.resolved+choice.timeout,choice.paths)
    same(choice.loc[cells.index,'early_zero_all'],10*cells.early_no_input)
    same(choice.loc[cells.index,'early_tie_all'],10*cells.early_tied)
    for name in ['exposure_transitions','exposure_timing','exposure_outcomes']:
        groups = read(name).groupby(keys)
        for numerator,field in [('n','resolved'),('choice_matches','choice_matches'),('early_matches','early_matches')]:
            same(groups[numerator].sum().reindex(choice.index),choice[field])
    cuts=read('cutoffs')
    same(cuts.before_or_at_crossing,cuts.paths)
    same(indexed(cuts[cuts.boundary=='common']).matches,choice.early_matches)
    same(indexed(cuts[cuts.boundary=='own_crossing']).matches,choice.choice_matches)
    assoc=read('rival_association')
    assert len(assoc)==160 and (assoc.defined_draws==10000).all()
    assert assoc.r.abs().le(1).all()
    for task,n in [('3class',1080),('4class',2160)]:
        d=read('rival_bins')
        same(d[d.task==task].groupby(['through_ms','adjustment']).n_pairs.sum(),n)
    print('Verified the 35-condition grid, rate integrals, leader counts, cutoffs and response denominators.')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=Path(__file__).resolve().parent/'files')
    check(parser.parse_args().source)
