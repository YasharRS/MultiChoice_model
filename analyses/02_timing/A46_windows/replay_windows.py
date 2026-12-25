"""Exploratory replay. Change decision window only. Run with the project Python, -B."""
import argparse, sys, json, tempfile
from unittest.mock import patch
from dataclasses import replace, asdict
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit

A42 = Path(__file__).resolve().parents[2] / "04_statistics/A42_stability"
sys.path.insert(0, str(A42))
import replay_counts as rc
import readouts as ro
import validate_readers as validate
original_rules = rc.rules

def variants(task):
    native = next(original_rules(task))
    yield native
    for width in (20,50,100,195):
        if width != native.window_ms:
            yield replace(native, window_ms=width, name=f"w{width}", family="window", scope="exploratory")

def score(task,cache,settings=variants):
    k = int(task[0])
    ref = rc.RELEASE / "reference"
    with np.load(ref / "aggregate_reference.npz") as z:
        cats,y,pct,mask = [z[task+'__'+key] for key in ('classes','labels','noise','confidence_C1_mask')]
    proto = json.loads((rc.RELEASE/task/'protocol.json').read_text())
    offset = 1000*proto['DT_offset_s' if k==3 else 'fixed_DT_offset_s']
    mp = json.loads((ref/'frozen_confidence_maps.json').read_text())[task]
    fit = pd.read_csv(ro.FIT/'fit_cells.csv').query("task==@task").set_index(["category","replacement_pct"])
    idx = pd.MultiIndex.from_product([cats,ro.LEVELS])
    fit = fit.loc[idx]
    humans = fit[[m+'_human' for m in ro.METRICS]].to_numpy()
    with np.load(cache/(task+'.npz')) as z:
        result,img,rep = z['result'],z['image'],z['repeat']
        assert json.loads(str(z['settings'])) == [asdict(r) for r in settings(task)]
    cell = (y*5+np.searchsorted(ro.LEVELS,pct))[img]
    assert (np.bincount(cell)==360).all()
    n = len(img)
    c0,t0,_,_ = result[0,:,:n]
    for r,raw in zip(settings(task), result, strict=True):
        c,t,pre,g = raw[:,:n]
        decided = c>=0
        common = decided & (c0>=0)
        score = 100*expit(mp['intercept']+mp['slope']*np.log1p(np.where((g>0)&mask[img],g,np.nan)))
        table = np.column_stack([100.*(c==y[img]),np.where(decided,t/10-50+offset,np.nan),score])
        means = np.array([np.nanmean(table[cell==i],axis=0) for i in range(k*5)])
        assert np.isfinite(means).all()
        mae = abs(means-humans).mean(0)
        valid = np.isfinite(score)
        coverage = 100*np.bincount(rep[valid],minlength=10)/mask.sum()
        checks = ro.controls(task,raw[:,n:],asdict(r))
        row = dict(task=task,decision_window_ms=r.window_ms,original=r.name=='original',
                   paths=n,changed_pct=100*(c!=c0).mean(),timeouts=int((~decided).sum()),
                   before_sensory_input=int((decided & (t<667)).sum()),pre_data=int(pre.sum()),
                   control_repeats_passing=int(checks['control_pass_repeats']),
                   background_choices_of_200=int(checks['background_choices']),
                   preferred_correct_of_200=int(checks['preferred_correct']),
                   mean_abs_paired_time_shift_ms=np.mean(abs(t[common]-t0[common]))/10,
                   accuracy_mae_pp=mae[0],departure_mae_ms=mae[1],confidence_mae_points=mae[2],
                   C1_coverage_pct=coverage.mean(),C1_repeats_ge95pct=int((coverage>=95).sum()))
        if row['original']:
            np.testing.assert_allclose(means,fit[[m+'_wang' for m in ro.METRICS]].to_numpy(),atol=1e-7,rtol=0)
            summary = pd.read_csv(A42/'files/readout_summary.csv').query("task==@task and name=='original'").iloc[0]
            np.testing.assert_allclose(mae,[summary[m+'_mae'] for m in ro.METRICS],atol=1e-7,rtol=0)
            assert row['timeouts']==summary.timeouts and row['control_repeats_passing']==summary.control_pass_repeats
        yield row

def arguments(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--assets", required=True, type=Path, help="Root of the R10 raw release")
    parser.add_argument("--out", required=True, type=Path, help="Aggregate output directory")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Enable assertions for the archived-reader checks.")
    args.out.mkdir(parents=True, exist_ok=True)
    return args


if __name__=='__main__':
    args = arguments(__doc__)
    rows, validation = [], []
    with (tempfile.TemporaryDirectory() as scratch,
          patch.object(rc, "rules", variants), patch.object(validate, "rules", variants)):
        for task in ('3class','4class'):
            rc.run(task, args.assets, Path(scratch))
            rows.extend(score(task, Path(scratch)))
            validation.append(validate.check(task, args.assets, Path(scratch)))
            print(validation[-1],flush=True)
    df = pd.DataFrame(rows).sort_values(['task','decision_window_ms'])
    print(df.round(4).to_string(index=False))
    df.to_csv(args.out/'summary.csv',index=False,float_format='%.10g')
    pd.DataFrame(validation).to_csv(args.out/'validation.csv',index=False)
