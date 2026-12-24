"""Compare selective population counts across R10 repeats of identical images."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


R = 10
LEFT, RIGHT = np.triu_indices(R, 1)
MS = np.arange(667, 1018, 10) / 10
N_BOOT = 10_000


def pct(num, den):
    return 100 * num / den if den else np.nan


def load(cache, k, pool):
    """Arrange image x repeat and restore integer counts to retain exact ties."""
    with np.load(cache / f'{k}class.npz', allow_pickle=False) as d:
        order = np.lexsort((d['repeat'], d['image'])).reshape(-1, R)
        m = k * 180
        np.testing.assert_array_equal(d['image'][order], np.arange(m)[:, None].repeat(R, 1))
        np.testing.assert_array_equal(d['repeat'][order], np.tile(np.arange(R), (m, 1)))
        label, level, choice, clock = (d[x][order] for x in ('label', 'noise', 'choice', 'commit_ms'))
        assert (label == label[:, :1]).all() and (level == level[:, :1]).all()
        assert ((choice >= -1) & (choice < k)).all()
        np.testing.assert_array_equal(choice >= 0, np.isfinite(clock))
        assert np.nanmin(clock) > MS.max()
        ticks = np.where(np.isin(np.rint(d['time'] * 10), np.rint(MS * 10)))[0]
        np.testing.assert_allclose(d['time'][ticks], MS, atol=1e-8, rtol=0)
        raw = d['position'][:, ticks] * (d['total_hz'][:, ticks, None] * pool * .05)
        assert np.isfinite(raw).all() and np.min(raw) >= 0
        np.testing.assert_allclose(raw, np.rint(raw), atol=1e-7, rtol=0)
        if 'fixed' in d.files:
            np.testing.assert_array_equal(np.rint(raw), d['fixed'][:, ticks])
        spikes = np.rint(raw).astype(np.int32)[order]
        categories = d['classes'].astype(str)
        assert len(categories) == k
    return label[:, 0], level[:, 0], categories, choice, clock, spikes


def groups(label, level, categories):
    """Every different-image contrast stays within a target and replacement cell."""
    all_rows = np.arange(len(level))
    yield 'all', 'all', all_rows
    np.testing.assert_array_equal(np.unique(level), [68, 74, 80, 86, 92])
    for value in np.unique(level):
        yield 'all', int(value), all_rows[level == value]
        for j, name in enumerate(categories):
            rows = all_rows[(label == j) & (level == value)]
            assert len(rows) == 36
            yield name, int(value), rows


def coverage(choice, clock, label, level, categories):
    a, b = choice[:, LEFT], choice[:, RIGHT]
    resolved = (a >= 0) & (b >= 0)
    different = resolved & (a != b)
    same = resolved & ~different
    # R10 crossings are recorded on the 0.1 ms grid.
    tick = np.rint(clock * 10)
    timed = same & (tick[:, LEFT] != tick[:, RIGHT])
    one_correct = different & ((a == label[:, None]) | (b == label[:, None]))
    cross = np.zeros(different.shape + (2,), dtype=np.int32)
    for cat, _, ids in groups(label, level, categories):
        if cat == 'all':
            continue
        # For i in repeat r, compare with all j != i in repeat s in the same cell.
        x = a[ids, None, :]
        z = b[None, ids, :]
        eligible = (x >= 0) & (z >= 0) & ~np.eye(len(ids), dtype=bool)[:, :, None]
        cross[ids, :, 0] = eligible.sum(1)
        cross[ids, :, 1] = (eligible & (x != z)).sum(1)

    def summarize(ids):
        def count(mask):
            return int(mask[ids].sum())
        n, both, diff = len(ids) * len(LEFT), count(resolved), count(different)
        other_n, other_diff = cross[ids].sum(axis=(0, 1))
        missing = count((a < 0) & (b < 0))
        assert both == count(same) + diff
        assert n == both + missing + count((a < 0) ^ (b < 0))
        assert diff == count(one_correct) + count(different & ~one_correct)
        return dict(images=len(ids), pairs=n, both_unresolved=missing,
                    one_unresolved=n - missing - both, both_resolved=both,
                    same_choice=count(same), same_choice_time_ties=count(same & ~timed),
                    timing_pairs=count(timed), different_choices=diff,
                    correct_error=count(one_correct), two_errors=diff-count(one_correct),
                    images_different_choices=int(different[ids].any(axis=1).sum()),
                    images_no_resolved_pair=int((~resolved[ids].any(axis=1)).sum()),
                    same_image_disagreement_pct=pct(diff, both),
                    other_image_pairs=n * 35, other_image_resolved=other_n,
                    other_image_different_choices=other_diff,
                    other_image_disagreement_pct=pct(other_diff, other_n))
    return different, timed, tick, summarize


def differences(kind, eligible, tick, choice, spikes):
    """Return one signed difference per eligible image, repeat pair and time."""
    row, pair = np.where(eligible)
    i, j = LEFT[pair], RIGHT[pair]
    a, b = choice[row, i], choice[row, j]
    x, z = spikes[row, i], spikes[row, j]
    idx = np.arange(len(row))
    if kind == 'choice':
        assert (a != b).all()
        # The same two named alternatives in both repeats.
        delta = (x[idx, :, a] - x[idx, :, b]) - (z[idx, :, a] - z[idx, :, b])
    else:
        assert (a == b).all()
        def margin(s):
            rivals = np.arange(s.shape[-1]) != a[:, None, None]
            return s[idx, :, a] - np.where(rivals, s, -1).max(-1)
        faster = np.where(tick[row, i] < tick[row, j], 1, -1)
        delta = (margin(x) - margin(z)) * faster[:, None]
    return row, pair, delta


def scores(rows, delta, pool, ids, times):
    keep = np.isin(rows, ids)
    selected = delta[keep][:, times]
    counts = np.bincount(rows[keep])
    n = len(selected)
    per_pair = 1 / counts[rows[keep]]
    for t, data in zip(times, selected.T):
        high, ties, low = (int(mask.sum()) for mask in (data > 0, data == 0, data < 0))
        assert high + ties + low == n
        per_image = np.average(.5 + .5 * np.sign(data), weights=per_pair) if n else np.nan
        yield dict(time_ms=MS[t], images=int((counts > 0).sum()), pairs=n,
                   concordant=high, tied=ties, discordant=low,
                   concordance_pct=pct(high + .5 * ties, n),
                   excluding_ties_pct=pct(high, n - ties),
                   equal_image_pct=100 * per_image,
                   mean_margin_difference_hz=data.mean() / (pool * .05) if n else np.nan)


def uncertainty(pair, delta, weights):
    """Resample entire repeats together. Identical copies are never eligible."""
    numer = np.zeros((len(LEFT), len(MS)), dtype=np.int64)
    np.add.at(numer, pair, np.sign(delta) + 1)
    denom = np.bincount(pair, minlength=len(LEFT))
    totals = weights @ denom
    ok = totals > 0
    pct_draw = 50 * (weights[ok] @ numer) / totals[ok, None]
    lo, hi = np.percentile(pct_draw, [2.5, 97.5], axis=0)
    dlo, dhi = np.percentile(pct_draw - pct_draw[:, :1], [2.5, 97.5], axis=0)
    return [dict(lower95=lo[t], upper95=hi[t], change_lower95=dlo[t],
                 change_upper95=dhi[t], valid_draws=int(ok.sum())) for t in range(len(MS))]


def run(cache, out):
    if not __debug__:
        raise ValueError('Enable assertions to check the R10 cache.')
    counts, cells, trace = [], [], []
    for k, pool in ((3, 360), (4, 480)):
        task = f'{k}class'
        label, level, names, choice, clock, spikes = load(cache, k, pool)
        different, timed, tick, summarize = coverage(choice, clock, label, level, names)
        parts = list(groups(label, level, names))
        for cat, value, ids in parts:
            counts.append(dict(task=task, category=cat, replacement_pct=value, **summarize(ids)))
        draw = np.random.default_rng(39060 + k).multinomial(R, np.full(R, 1/R), size=N_BOOT)
        weights = draw[:, LEFT] * draw[:, RIGHT]
        for kind, mask in [('choice', different), ('timing', timed)]:
            row, pair, delta = differences(kind, mask, tick, choice, spikes)
            for cat, value, ids in parts:
                for stats in scores(row, delta, pool, ids, [0, 24, 35]):
                    cells.append(dict(task=task, category=cat, replacement_pct=value,
                                      contrast=kind, **stats))
            band = uncertainty(pair, delta, weights)
            values = list(scores(row, delta, pool, parts[0][2], range(len(MS))))
            for rec, ci in zip(values, band):
                change = rec['concordance_pct'] - values[0]['concordance_pct']
                trace.append(dict(task=task, contrast=kind, **rec, **ci, change_pp=change))
    out.mkdir(parents=True, exist_ok=True)
    for stem, table in [('coverage', counts), ('cells', cells), ('trace', trace)]:
        pd.DataFrame(table).to_csv(out / f'repeats_{stem}.csv', index=False,
                                   float_format='%.12g', lineterminator='\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run(args.cache, args.out)
