"""A44. Compare two fixed decision systems against the same human responses.

Inputs are authorized screened trials and original A17 evaluation trajectories.
Export aggregate results only. No selection, calibration or simulation.
"""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CAT = HERE.parents[1]
A17 = CAT / '05_neural/A17_accumulator/files'
sys.path.insert(0, str(CAT / '01_behavior'))
from A40_fit import fit, images

LEVELS = np.array([68, 74, 80, 86, 92])
METRICS = ['brier', 'slowing_ms', 'width_ms']
NAMES = ['Human', 'Wang', 'Accumulator']
DRAWS = 50000
ALPHA = 0.05
SEED = 440317


def save(tables, out):
    out.mkdir(exist_ok=True, parents=True)
    for name, rows in tables.items():
        pd.DataFrame(rows).to_csv(out / (name + '.csv'), index=False,
                                  float_format='%.12g', lineterminator='\n')


def load(data_dir, archive, k):
    task = str(k) + 'class'
    cats, grid, src, _, h, w, hc, wc, *_ = fit.data(data_dir, task)
    names, cell, obj, _, _, df, model, prob = images.load(data_dir, task)
    assert np.array_equal(names, cats) and len(src) == k * 180
    assert np.array_equal(cell[grid], np.broadcast_to(np.arange(5*k).reshape(k,5,1), grid.shape))
    idx = df.vision_sample_index.to_numpy()
    person = pd.factorize(df.subject_id, sort=True)[0]
    assert np.array_equal(hc[person, idx], df.choice_vision)
    fit.same(model[:,:,1].T, w[:,:,1])
    fit.same(np.stack([(wc == j).mean(0) for j in [*range(k), -1]], 1), prob)
    conflict = np.unique(person[df.metadata_source_conflict])
    registry = CAT.parent / 'publication/wang_simple/reference.json'
    ref = json.loads(registry.read_text(encoding='utf-8'))['tasks'][str(k)]
    with np.load(archive / f'{k}_evaluation.npz') as data:
        paths = data['paths']
    assert paths.shape == (10, len(src)+40, 3)
    digest = sha256(paths.astype('<i4', copy=False).tobytes(order='C')).hexdigest()
    assert digest == ref['evaluation_paths_sha256'], 'Not the A17 evaluation paths'
    ac, tick, _ = paths[:, :len(src)].transpose(2, 0, 1)
    assert np.array_equal(ac >= 0, tick >= 0) and ac.min() == -1 and ac.max() < k
    at = np.where(tick >= 0, tick/10 - 50 + ref['parameters']['offset_ms'], np.nan)
    times = [h[:,:,1], w[:,:,1], at]
    choices = [hc, wc, ac]
    for t, ch in zip(times, choices):
        assert np.array_equal(np.isfinite(t), ch >= 0)
    return cats, grid, obj, choices, times, conflict


def individual_brier(human, model, k):
    """Human trial loss against empirical named-option and timeout probabilities."""
    q = np.stack([(model == j).mean(0) for j in [*range(k), -1]])
    loss = 1 + (q*q).sum(0) - 2*q[human, np.arange(human.shape[1])]
    return np.where(human >= 0, loss, np.nan)


def sampling(obj, grid, draws, people=20):
    # Row zero always reproduces the observed sample. Resample each category's
    # objects once per draw and keep all their views across all five levels.
    rng = np.random.default_rng(SEED + len(grid))
    def draw(n):
        x = rng.multinomial(n, np.ones(n)/n, size=draws)
        return np.vstack([np.ones((1,n)), x])
    weights = np.zeros((draws+1, obj.max()+1))
    for group in grid:
        ids = np.unique(obj[group])
        weights[:,ids] = draw(len(ids))
    assert (weights.sum(1) == weights.shape[1]).all()
    return weights, [draw(n) for n in (people, 10, 10)]


def batches(n, size=384):
    for start in range(0, n, size):
        yield slice(start, min(start+size, n))


def loss_scores(obj, choices, weights, units, k):
    """Brier for human responses, equal weight per sampled image.

    Corrected values subtract the estimated finite-repeat contribution. The
    empirical 10-repeat score is the primary statistic. Do not renormalize away
    omission mass.
    """
    h, w, a = choices
    values = np.empty((len(weights), 2, 2))
    codes = [*range(k), -1]
    indicators = [[(ch == label).astype(float) for label in codes] for ch in choices]
    present = (h >= 0).astype(float)
    for part in batches(len(weights)):
        image_w = weights[part][:,obj]
        image_w /= image_w.sum(1,keepdims=True)
        den = units[0][part] @ present
        assert (den > 0).all()
        human = [(units[0][part] @ z)/den for z in indicators[0]]
        for j in (1,2):
            norm = np.zeros_like(den)
            dot = np.zeros_like(den)
            repeat = units[j][part]/10
            for z, hprob in zip(indicators[j], human):
                pred = repeat @ z
                norm += pred * pred
                dot += hprob * pred
            raw = np.sum(image_w*(1 + norm - 2*dot), axis=1)
            values[part,j-1,0] = raw
            values[part,j-1,1] = raw - np.sum(image_w*(1-norm),axis=1)/9
    return values


def slowing(t, obj, grid, weights, unit_w):
    """Average signed endpoint change over categories. Pool responses within cells."""
    total = np.zeros(len(weights))
    for category in grid:
        for j in (0,4):
            idx = category[j]
            group, ids = np.unique(obj[idx], return_inverse=True)
            membership = np.eye(len(group))[ids]
            s = np.nan_to_num(t[:,idx]) @ membership
            n = np.isfinite(t[:,idx]).astype(float) @ membership
            def pooled(z):
                return np.einsum('ij,ij->i', unit_w @ z, weights[:,group])
            top, bottom = pooled(s), pooled(n)
            mean = np.divide(top, bottom, out=np.full_like(top,np.nan), where=bottom>0)
            total += (1 if j else -1)*mean
    return total/len(grid)


def weighted_width(values, ids, weight):
    """Linear P90 minus P10 of a sorted sample with integer object multiplicities."""
    cum = np.cumsum(weight[:,ids], axis=1, dtype=np.int32)
    n = cum[:,-1].copy()
    assert np.all(n > 0)
    # Numerical rank is zero based. Add row offsets to use one searchsorted.
    stride = int(n.max())+1
    shift = np.arange(len(n), dtype=np.int32)*stride
    cum += shift[:,None]
    def quantile(q):
        rank = (n-1)*q
        lo = np.floor(rank).astype(int)
        hi = np.ceil(rank).astype(int)
        def pick(index):
            found = np.searchsorted(cum.ravel(), shift+index, side='right')
            return values[found % len(values)]
        return pick(lo) + (rank-lo)*(pick(hi)-pick(lo))
    return quantile(.90)-quantile(.10)


def width(t, correct, obj, weights, unit_w):
    widths = np.empty_like(unit_w)
    counts = weights.astype(np.int32)
    for j, row in enumerate(t):
        idx = np.flatnonzero(correct[j])
        idx = idx[np.argsort(row[idx])]
        values, ids = row[idx], obj[idx]
        for part in batches(len(counts), 1024):
            widths[part,j] = weighted_width(values, ids, counts[part])
        # Independent literal expansion for two draws and the original sample.
        for i in (0,1,len(counts)-1):
            v = np.repeat(values, counts[i,ids])
            fit.same(widths[i,j], np.diff(np.percentile(v, [10,90]))[0])
    return np.sum(widths*unit_w,axis=1)/unit_w.shape[1]


def advantage(values):
    human, wang, simple = values.T
    return abs(simple-human)-abs(wang-human)


def interval(draws):
    good = draws[np.isfinite(draws)]
    assert len(good) >= 0.99*len(draws)
    lo, hi = np.quantile(good, [ALPHA/2,1-ALPHA/2])
    return dict(valid_draws=len(good), low95=lo, high95=hi)


def assess(table, task, key, values, draws):
    h, w, a = values[0]
    gap = advantage(values)
    ok = gap[1:][np.isfinite(gap[1:])]
    margin = ALPHA/(2*6)
    lo, hi = np.quantile(ok, [margin,1-margin])
    table.append(dict(task=task, metric=key, unit='Brier' if key=='brier' else 'ms',
                      human=np.nan if key=='brier' else h, wang=w, accumulator=a,
                      wang_error=abs(w-h), accumulator_error=abs(a-h), advantage=gap[0],
                      draws=draws, **interval(gap[1:]), bonf_low=lo, bonf_high=hi,
                      direction='Wang' if lo>0 else ('Accumulator' if hi<0 else 'Uncertain')))


def point_sensitivity(result, task, metric, version, n, vals):
    h, w, a = vals
    result.append(dict(task=task, metric=metric, scenario=version, images=n,
                       human=np.nan if metric=='brier' else h, wang=w, accumulator=a,
                       advantage=abs(a-h)-abs(w-h)))


def shared_images(grid, choices, times, task, table):
    # Time means weight images equally within cell. Keep a common set of images
    # with a departure in both models. Do not pair stochastic repeats by index.
    target = np.empty(choices[0].shape[1],int)
    target[grid] = np.arange(len(grid))[:,None,None]
    use = np.logical_and.reduce([np.isfinite(t).any(0) for t in times])
    shared_correct = np.logical_and.reduce([(ch==target).any(0) for ch in choices])
    changes, widths = [], []
    for t, ch in zip(times, choices):
        cell = np.array([[np.nanmean(t[:,idx[use[idx]]],axis=0).mean()
                          for idx in block] for block in grid])
        changes.append((cell[:,-1]-cell[:,0]).mean())
        v = np.where(shared_correct & (ch==target), t, np.nan)
        widths.append(np.diff(np.nanpercentile(v,[10,90],axis=1),axis=0).mean())
    point_sensitivity(table,task,'slowing_ms','shared_resolved_images_equal',use.sum(),changes)
    point_sensitivity(table,task,'width_ms','shared_correct_images',shared_correct.sum(),widths)


def task_summary(data_dir, archive, k, out, draws):
    task = str(k)+'class'
    cats, grid, obj, choices, times, conflict = load(data_dir,archive,k)
    print(task, 'checked choices, image keys, offsets and A17 path digest', flush=True)
    wt, units = sampling(obj, grid, draws)
    truth = np.empty(len(obj), int)
    truth[grid] = np.arange(k)[:,None,None]
    b = loss_scores(obj, choices, wt, units, k)
    losses = [individual_brier(choices[0],m,k) for m in choices[1:]]
    for j, loss in enumerate(losses):
        fit.same(np.nanmean(loss,axis=0).mean(),b[0,j,0])
    for label, vals in [('ten_repeats',b[:,:,0]),('repeat_correction',b[:,:,1])]:
        out['brier_checks'].append(dict(task=task, scenario=label, wang=vals[0,0],
            accumulator=vals[0,1], advantage=vals[0,1]-vals[0,0],
            **interval(vals[1:,1]-vals[1:,0])))
    if len(conflict):
        reduced = [np.delete(choices[0],conflict,axis=0),*choices[1:]]
        rw, ru = sampling(obj,grid,draws,people=len(reduced[0]))
        rb = loss_scores(obj,reduced,rw,ru,k)[:,:,0]
        out['brier_checks'].append(dict(task=task,scenario='without_conflicting_schedule',
            wang=rb[0,0],accumulator=rb[0,1],advantage=rb[0,1]-rb[0,0],
            **interval(rb[1:,1]-rb[1:,0])))
    print(task, 'choice scores ready',flush=True)
    slow, spread = [], []
    for ch, t, group in zip(choices,times,units):
        slow.append(slowing(t,obj,grid,wt,group))
        spread.append(width(t,ch==truth,obj,wt,group))
    vals = [np.column_stack([np.zeros(len(b)),b[:,:,0]]), np.array(slow).T, np.array(spread).T]
    ref = pd.read_csv(A17/'comparison.csv').query('k == @k').set_index('model').loc[NAMES]
    for v, col, metric in zip(vals, ['image_Brier','D_hard_minus_easy_ms','correct_width_ms'], METRICS):
        start = int(metric=='brier')
        fit.same(v[0,start:],ref[col].to_numpy()[start:])
        assess(out['primary'],task,metric,v,draws)
    for j, ch in enumerate(choices):
        assert (ch>=0).sum()==ref.resolved.iloc[j]
    for c, group in enumerate(grid):
        for level, idx in zip(LEVELS,group):
            record = dict(task=task,category=cats[c],replacement_pct=level)
            for j, (ch,t) in enumerate(zip(choices,times)):
                prefix = ['human','wang','accumulator'][j]+'_'
                record[prefix+'resolved'] = (ch[:,idx]>=0).sum()
                record[prefix+'time_ms'] = np.nanmean(t[:,idx])
                if j:
                    record[prefix+'brier'] = np.nanmean(losses[j-1][:,idx],axis=0).mean()
                    record[prefix+'timeouts'] = (ch[:,idx]==-1).sum()
            record['advantage'] = record['accumulator_brier'] - record['wang_brier']
            out['cells'].append(record)
    shared_images(grid,choices,times,task,out['timing_checks'])
    print(task, 'all native A17 statistics reproduced', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',required=True,type=Path)
    parser.add_argument('--accumulator',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--draws',default=DRAWS,type=int)
    args = parser.parse_args()
    if not __debug__ or args.draws < 2:
        raise ValueError('Enable assertions and supply at least two bootstrap draws.')
    tables = defaultdict(list)
    for k in [3,4]:
        task_summary(args.data_dir,args.accumulator,k,tables,args.draws)
    save(tables,args.out)
