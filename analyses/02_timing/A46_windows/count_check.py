"""Run this file with -B. Compare fixed-Hz and matched-count cutoffs on R10.

No fitting. Each task retains its own original rate and gap cutoffs in counts
in the matched-count condition. Only aggregate diagnostics are retained.
"""
from pathlib import Path
from dataclasses import replace
import tempfile
import numpy as np
import pandas as pd
import replay_windows as base

def configurations(task):
    original = next(base.original_rules(task))
    size = 120*int(task[0])
    yield original
    for window in (20, 50, 100, 156, 195, 234):
        if window == original.window_ms:
            continue
        hz = replace(original, window_ms=window, name=f'hz_{window}', family='window', scope='exploratory')
        yield hz
        factor = original.window_ms/window
        counts = replace(hz, name=f'count_{window}', threshold_hz=original.threshold_hz*factor,
                         gap_hz=original.gap_hz*factor, family='equal_counts')
        assert counts.limits(size) == original.limits(size)
        yield counts

def run(assets, out):
    rows,checks = [],[]
    previous = pd.read_csv(out/'summary.csv')
    with (tempfile.TemporaryDirectory() as tmp,
          base.patch.object(base.rc, "rules", configurations),
          base.patch.object(base.validate, "rules", configurations)):
        for task in ('3class','4class'):
            base.rc.run(task, assets, Path(tmp))
            with np.load(Path(tmp)/(task+'.npz')) as z:
                n = len(z['image'])
                arr = z['result'][:,:,:n]
            c0,t0 = arr[0,:2]
            for i,(cfg,row) in enumerate(zip(configurations(task),base.score(task,Path(tmp),configurations),strict=True)):
                c,t = arr[i,:2]
                min_top,min_gap = cfg.limits(120*int(task[0]))
                row.update(test=cfg.family, threshold_hz=cfg.threshold_hz, gap_hz=cfg.gap_hz,
                           min_top_spikes=min_top,min_gap_spikes=min_gap,
                           same_time_and_choice_including_timeouts=int(((c==c0)&(t==t0)).sum()),
                           responses=int((t>=0).sum()),before_full_history=int(((t>=0)&(t<cfg.window_ms*10-1)).sum()),
                           before_nominal_ms=int(((t>=0)&(t<cfg.window_ms*10)).sum()))
                if cfg.family=='equal_counts':
                    before = (t0>=0)&(t0<min(cfg.window_ms,next(base.original_rules(task)).window_ms)*10)
                    np.testing.assert_array_equal(c[before],c0[before])
                    np.testing.assert_array_equal(t[before],t0[before])
                else:
                    prev = previous[(previous.task==task)&(previous.decision_window_ms==cfg.window_ms)]
                    if len(prev):
                        for key in ['changed_pct','accuracy_mae_pp','confidence_mae_points','departure_mae_ms','timeouts']:
                            np.testing.assert_allclose(row[key],prev.iloc[0][key],rtol=0,atol=1e-7)
                rows.append(row)
            checks.append(base.validate.check(task,assets,Path(tmp)))
            print(checks[-1],flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(out/'count_check.csv',index=False,float_format='%.10g')
    pd.DataFrame(checks).to_csv(out/'count_validation.csv',index=False)
    print(table[['task','test','decision_window_ms','min_top_spikes','min_gap_spikes','changed_pct',
                 'timeouts','control_repeats_passing','accuracy_mae_pp','departure_mae_ms','confidence_mae_points',
                 'mean_abs_paired_time_shift_ms','before_full_history']].round(3).to_string(index=False))

if __name__=='__main__':
    args = base.arguments(__doc__)
    run(args.assets, args.out)
