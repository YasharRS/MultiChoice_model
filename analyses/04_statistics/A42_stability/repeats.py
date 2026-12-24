"""Exact sensitivity to the number and identity of the ten recorded R10 repeats."""
from collections import defaultdict
from importlib import import_module
from math import comb
from pathlib import Path
import argparse
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
fit = import_module('01_behavior.A40_fit.fit')
R = 10
BITS = 1 << np.arange(R)
MASK = (np.arange(1, 1 << R)[:, None] & BITS) != 0
SIZE = MASK.sum(1)
EPS = 1e-9


def reference(task, name):
    t = pd.read_csv(fit.HERE/'files'/(name+'.csv'))
    return t[t.task == task].reset_index(drop=True)


def ranks(x, y):
    """Row-wise Spearman correlation, averaging tied ranks."""
    def norm(z):
        r = rankdata(z, axis=-1)
        d = r-r.mean(-1, keepdims=True)
        return d/np.linalg.norm(d, axis=-1, keepdims=True)
    return (norm(x)*norm(y)).sum(-1)


def signs(gap):
    return np.where(abs(gap) < EPS, 0, np.sign(gap))


def bounds(key, values):
    return {key+'_min': np.min(values), key+'_mean': np.mean(values), key+'_max': np.max(values)}


def subset(rows, counts):
    """Pooled centers. No per-repeat averaging of time or confidence."""
    def take(x):
        return (MASK@x.reshape(R, -1)).reshape(len(MASK), *x.shape[1:])
    den = take(counts)
    assert (den > 0).all()
    return take(rows)/den, den


def panels(task, cats, grid, h, w, mask, ref, protocol, out):
    k = len(cats)
    human = fit.centers(*fit.stats(h, grid, human=True))
    summed, counts = fit.stats(w, grid)
    values, support = subset(summed, counts)
    # Cross-check every subset size at one selection by pooling raw paths directly.
    for n in range(1, R+1):
        pick = np.flatnonzero(SIZE == n)
        assert len(pick) == comb(R, n)
        example = pick[len(pick)//2]
        raw = w[MASK[example]][:, grid.reshape(-1, 36)]
        fit.same(values[example], np.nanmean(raw, axis=(0, 2)))
    mask_count = int(mask.sum())
    coverage = counts[:, :, 2].sum(1)/mask_count
    assert mask_count == ref['C1_images']
    assert np.isfinite(w[:, :, 1]).sum() == ref['response_paths']
    if k == 3:
        guard = protocol['acceptance']['reader_C1_min_coverage_each_repeat']
        assert guard == .95
        np.testing.assert_array_equal(np.flatnonzero(coverage < guard), [ref['failed_repeat_0']])
        fit.same(coverage[ref['failed_repeat_0']], ref['failed_C1_coverage'])
    else:
        assert (coverage >= .95).all()
    cells = reference(task, 'fit_cells').set_index(['category', 'replacement_pct'])
    order = [(c, p) for c in cats for p in fit.LEVELS]
    cells = cells.loc[order]
    summary = reference(task, 'fit_summary').set_index('metric')
    profiles = reference(task, 'profiles')
    changes = reference(task, 'changes').query('category == "all"').set_index('metric')
    singles = reference(task, 'sensitivity').set_index('repeat').loc[1:R]
    fit.same(singles.coverage_pct, 100*coverage)
    fit.same(singles.decisions, counts[:, :, 1].sum(1))
    alone = BITS-1
    drop = len(MASK)-BITS-1
    np.testing.assert_array_equal(MASK[drop], ~MASK[alone])

    for j, metric in enumerate(fit.LABELS):
        meta = dict(task=task, metric=metric, unit=fit.UNIT[j])
        x, y = values[:, :, j], human[:, j]
        gap = x-y
        err = abs(gap).mean(1)
        ref_mae = err[-1]
        bias = gap.mean(1)
        margin = ref['margins_accuracy_pp_D_ms_C'][j]
        corr = ranks(x, y)
        level = x.reshape(-1, k, 5).mean(1)
        target = y.reshape(k, 5).mean(0)
        delta = level[:, -1]-level[:, 0]
        shift = delta-(target[-1]-target[0])
        row = summary.loc[metric]
        fit.same(cells[metric+'_wang'], x[-1])
        fit.same(cells[metric+'_human'], y)
        fit.same([ref_mae, margin, corr[-1]], [row.mae, row.margin, row.spearman])
        fit.same(err[alone], singles[['accuracy_mae_pp', 'departure_mae_ms', 'confidence_mae'][j]])
        profile = profiles[profiles.metric == metric].set_index('replacement_pct').loc[list(fit.LEVELS)]
        fit.same(profile.wang, level[-1])
        fit.same(profile.human, target)
        fit.same(shift[-1], changes.loc[metric, 'gap_change'])
        for i, (s, d) in enumerate(zip(alone, drop)):
            out['repeats_drop'].append(dict(**meta, repeat=i+1,
                paths=w.shape[1], resolved=counts[i, :, 1].sum(), c1_paths=mask_count,
                c1_defined=counts[i, :, 2].sum(), c1_pct=100*coverage[i],
                pooled_c1_pct_without=100*coverage[MASK[d]].mean(),
                min_repeat_c1_pct_without=100*coverage[MASK[d]].min(),
                alone_mae=err[s], full_mae=ref_mae, without_mae=err[d], mae_shift=err[d]-ref_mae,
                bias_shift=bias[d]-bias[-1], endpoint_shift=delta[d]-delta[-1],
                largest_cell_shift=abs(x[d]-x[-1]).max(),
                changed_cell_signs=(signs(gap[d]) != signs(gap[-1])).sum()))

        for n in range(1, R+1):
            ix = np.flatnonzero(SIZE == n)
            base = dict(**meta, repeats=n, subsets=len(ix))
            den = support[ix, :, j]
            v, g = x[ix], gap[ix]
            positive, zero, negative = [(signs(g) == sign).sum(0) for sign in [1, 0, -1]]
            stable = (signs(g) == signs(gap[-1])).all(0)
            assert np.all(positive+zero+negative == len(ix))
            for z, (cat, pct) in enumerate(order):
                out['repeats_cells'].append(dict(**base, category=cat, replacement_pct=pct,
                    human=y[z], full=x[-1, z], full_gap=gap[-1, z],
                    min_support=den[:, z].min(), max_support=den[:, z].max(),
                    **bounds('wang', v[:, z]), **bounds('gap', g[:, z]),
                    sd_across_subsets=v[:, z].std(), positive=positive[z], tied=zero[z],
                    negative=negative[z], same_sign_all=stable[z]))
            for z, pct in enumerate(fit.LEVELS):
                diff = level[ix, z]-target[z]
                out['repeats_levels'].append(dict(**base, replacement_pct=pct, human=target[z],
                    full=level[-1, z], full_gap=level[-1, z]-target[z],
                    **bounds('wang', level[ix, z]), **bounds('gap', diff),
                    **bounds('category_mae', abs(g[:, z::5]).mean(1)),
                    positive=(signs(diff) > 0).sum(), negative=(signs(diff) < 0).sum(),
                    tied=(signs(diff) == 0).sum()))
            extra = {}
            if n < R:
                other = len(MASK)-ix-2
                np.testing.assert_array_equal(MASK[other], ~MASK[ix])
                # At n=5 the symmetric summaries count each unordered split twice.
                extra = dict(disjoint_pairs=len(ix)//2 if n == 5 else len(ix),
                    **bounds('disjoint_distance', abs(v-x[other]).mean(1)),
                    **bounds('disjoint_rho', ranks(v, x[other])),
                    **bounds('disjoint_mae_difference', abs(err[ix]-err[other])),
                    disjoint_changed_signs_mean=(signs(g) != signs(gap[other])).sum(1).mean())
            out['repeats_summary'].append(dict(**base, cells=len(y), min_support=den.min(),
                undefined_cells=(den == 0).sum(), full_mae=ref_mae, margin=margin,
                below_margin=(err[ix] < margin).sum(), **bounds('mae', err[ix]),
                **bounds('bias', bias[ix]), **bounds('human_rho', corr[ix]),
                **bounds('change', delta[ix]), **bounds('change_gap', shift[ix]),
                **bounds('distance_to_full', abs(v-x[-1]).mean(1)),
                **bounds('rho_to_full', ranks(v, x[-1])), stable_sign_cells=stable.sum(),
                **extra))


def choices(task, grid, human, wang, out):
    """Image-weighted Brier for the subset, bias correction and assignment control."""
    k = len(grid)
    m = human.shape[1]
    # A human omission has already been screened out. A model timeout occupies
    # its own coordinate, which is the final row of the identity matrix.
    h = np.stack([(human == i).sum(0) for i in range(k+1)], axis=1)
    h = h/h.sum(1, keepdims=True)
    assert (h[:, -1] == 0).all()
    centroid = np.empty_like(h)
    for ix in grid.reshape(-1, 36):
        centroid[ix] = h[ix].mean(0)
    q = np.eye(k+1)[wang]
    pred = (MASK@q.reshape(R, -1)).reshape(len(MASK), m, k+1)/SIZE[:, None, None]
    fit.same(pred.sum(2), 1.)
    spread = (1-(pred**2).sum(2)).mean(1)
    def score(target):
        return 2-spread-2*np.einsum('bij,ij->b', pred, target)/m
    raw = score(h)
    paired = raw-score(centroid)
    corrected = raw-np.divide(spread, SIZE-1, out=np.full_like(raw, np.nan), where=SIZE > 1)
    uniform = 1-1/k
    actual = reference(task, 'images_choices').query('category=="all" and replacement_pct=="all"').iloc[0]
    fit.same([raw[-1], corrected[-1], paired[-1], uniform], [actual.wang_brier, actual.corrected_wang_brier,
             actual.wang_brier-actual.random_expected_brier, actual.uniform_brier])
    for n in range(1, R+1):
        ix = np.flatnonzero(SIZE == n)
        excess = (R-n)*spread[-1]/((R-1)*n)
        fit.same(raw[ix].mean(), raw[-1]+excess)
        fit.same(paired[ix].mean(), paired[-1])
        kwargs = {}
        if n > 1:
            fit.same(corrected[ix].mean(), corrected[-1])
            kwargs = bounds('corrected', corrected[ix])
        out['repeats_brier'].append(dict(task=task, repeats=n, subsets=len(ix), images=m,
            **bounds('brier', raw[ix]), full_brier=raw[-1], mean_excess_vs_full=excess,
            uniform=uniform, beats_uniform=(raw[ix] < uniform).sum(),
            **bounds('minus_permutation', paired[ix]), beats_permutation=(paired[ix] < 0).sum(),
            **kwargs))


def main(folder, out):
    if not __debug__:
        raise RuntimeError('Enable assertions for the source and subset checks.')
    tables = defaultdict(list)
    for task in ['3class', '4class']:
        cats, grid, _, mask, h, w, human, wang, ref, protocol = fit.data(folder, task)
        panels(task, cats, grid, h, w, mask, ref, protocol, tables)
        choices(task, grid, human, wang, tables)
        print(task, 'verified all 1,023 subsets, A40 estimates and Brier identities.')
    fit.save(tables, out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    main(args.data_dir, args.out)
