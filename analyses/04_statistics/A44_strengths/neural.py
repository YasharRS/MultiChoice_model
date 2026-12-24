"""Early competition under crossed object and whole-repeat resampling."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ANALYSES = HERE.parents[1]
RELEASE = ANALYSES.parent / 'publication/r10'
sys.path.insert(0, str(ANALYSES / '05_neural'))
from A39_wang import repeats as a39

N = a39.N_BOOT
PAIR_COUNT = len(a39.LEFT)
SAMPLES = len(a39.MS)


def checked_objects(cache, k, label, level, classes, choice, clock):
    """Assert the complete mapping of archive, cache and object clusters."""
    task = f'{k}class'
    with np.load(RELEASE / 'reference/aggregate_reference.npz') as z:
        for key, expected in [('classes', classes), ('labels', label), ('noise', level)]:
            np.testing.assert_array_equal(z[task+'__'+key], expected)
        obj = np.array([s.split('-')[0] for s in z[task+'__source_id']])
    with np.load(cache / (task+'.npz')) as z:
        np.testing.assert_array_equal(obj[z['image']], z['object'])
    with np.load(RELEASE / task / 'expected.npz') as z:
        i = z['image_indices_0']
        j = z['repeat' if k == 3 else 'repeat_ids']
        assert len(set(zip(i, j))) == choice.size
        np.testing.assert_array_equal(choice[i, j], z['choice'])
        np.testing.assert_allclose(clock[i, j], z['crossing_time_ms'], rtol=0, atol=1e-7)
    names, ids = np.unique(obj, return_inverse=True)
    assert len(names) == {3: 29, 4: 39}[k]
    strata = [np.unique(ids[label == j]) for j in range(k)]
    np.testing.assert_array_equal(np.sort(np.concatenate(strata)), np.arange(len(names)))
    for pct in np.unique(level):
        np.testing.assert_array_equal(np.bincount(ids[level == pct]), np.bincount(ids) // 5)
    return ids, strata


def weights(k, strata):
    """Use A39's whole repeats and independent, category-stratified objects."""
    rng = np.random.default_rng(39060 + k)
    r = a39.R
    rep = rng.multinomial(r, np.full(r, 1 / r), size=N)
    pair = rep[:, a39.LEFT] * rep[:, a39.RIGHT]
    # Two copies of a single repeat are identical, so they cannot diverge.
    np.testing.assert_array_equal(pair.sum(1), (r*r - (rep*rep).sum(1)) // 2)
    obj = np.zeros((N, sum(map(len, strata))))
    rng = np.random.default_rng(44090 + k)
    for group in strata:
        n = len(group)
        obj[:, group] = rng.multinomial(n, np.full(n, 1 / n), size=N)
        assert np.all(obj[:, group].sum(1) == n)
    return obj, pair.astype(float)


def ratio(sums):
    # Last channel counts eligible pairs. Previous channels contain twice the score.
    den = sums[:, -1:]
    return 50 * sums[den[:, 0] > 0, :-1] / den[den[:, 0] > 0]


def intervals(series):
    lower, upper = np.percentile(series, [2.5, 97.5], axis=0)
    lo, hi = np.percentile(series - series[:, :1], [2.5, 97.5], axis=0)
    return dict(lower95=lower, upper95=upper, change_lower95=lo, change_upper95=hi)


def resample(obj, pair, delta, wo, wr):
    """Cache sufficient counts by physical object and unordered repeat pair."""
    count = np.zeros((wo.shape[1], PAIR_COUNT, SAMPLES + 1))
    points = 1 + np.sign(delta)
    np.add.at(count[:, :, :-1], (obj, pair), points)
    np.add.at(count[:, :, -1], (obj, pair), 1)
    np.testing.assert_array_equal(count.sum((0, 1)), np.r_[points.sum(0), len(pair)])
    repeat_only = ratio(wr @ count.sum(0))
    object_only = ratio(wo @ count.sum(1))
    total = np.empty((N, SAMPLES + 1))
    for i in range(0, N, 256):
        batch = slice(i, i + 256)
        product = wo[batch, :, None] * wr[batch, None, :]
        total[batch] = product.reshape(len(product), -1) @ count.reshape(-1, SAMPLES + 1)
    # Compare batched arithmetic against direct pair multiplicities, including ties.
    for i in [0, 1, 99, N - 1]:
        w = wo[i, obj] * wr[i, pair]
        np.testing.assert_array_equal(total[i], np.r_[w @ points, w.sum()])
    omit = ratio(count.sum((0, 1)) - count.sum(1))
    assert len(omit) == wo.shape[1]
    return repeat_only, object_only, ratio(total), omit


def contrast(task, kind, rows, pairs, delta, ids, wo, wr, archive):
    obj = ids[rows]
    twice = 1 + np.sign(delta)
    raw = 50 * twice.mean(0)
    ref = archive[(archive.task == task) & (archive.contrast == kind)]
    assert (ref.pairs == len(rows)).all()
    np.testing.assert_allclose(ref.time_ms, a39.MS)
    np.testing.assert_allclose(ref.concordance_pct, raw, rtol=0, atol=1e-8)
    for name, val in [('discordant', 0), ('tied', 1), ('concordant', 2)]:
        np.testing.assert_array_equal(ref[name], (twice == val).sum(0))
    rep, objects, joint, omitted = resample(obj, pairs, delta, wo, wr)
    repeat_ci = intervals(rep)
    assert (ref.valid_draws == len(rep)).all()
    for name, v in repeat_ci.items():
        np.testing.assert_allclose(ref[name], v, rtol=0, atol=1e-8)
    joint_ci = intervals(joint)
    info = dict(task=task, contrast=kind, images=len(np.unique(rows)), objects=len(np.unique(obj)),
                pairs=len(rows), draws=N, valid_draws=len(joint))
    trace = pd.DataFrame(dict(**info, time_ms=a39.MS, concordance_pct=raw,
                              change_pp=raw-raw[0], **joint_ci))
    stats = dict(**info, start_pct=raw[0], end_pct=raw[-1], change_pp=raw[-1]-raw[0],
                 **{name: v[-1] for name, v in joint_ci.items()})
    for name, res in [('repeats', rep), ('objects', objects)]:
        stats[name+'_valid_draws'] = len(res)
        stats[name+'_change_lower95'], stats[name+'_change_upper95'] = np.percentile(
            res[:, -1] - res[:, 0], [2.5, 97.5])
    for name, key in [('equal_image', rows), ('equal_object', obj)]:
        score = 50 * np.average(twice, axis=0, weights=1 / np.bincount(key)[key])
        if name == 'equal_image':
            np.testing.assert_allclose(score, ref.equal_image_pct, rtol=0, atol=1e-8)
        stats[name+'_change_pp'] = score[-1] - score[0]
    # Preserve paired support for both endpoints in the tie-exclusion sensitivity.
    strict = ((delta[:, 0] != 0) & (delta[:, -1] != 0))
    stats['untied_pairs'] = strict.sum()
    stats['untied_change_pp'] = 50 * (twice[strict, -1] - twice[strict, 0]).mean()
    drop = omitted[:, -1] - omitted[:, 0]
    stats.update(omit_object_min_pp=drop.min(), omit_object_max_pp=drop.max(),
                 end_positive=(delta[:, -1] > 0).sum(), end_tied=(delta[:, -1] == 0).sum(),
                 end_negative=(delta[:, -1] < 0).sum())
    return stats, trace


def main(cache, out):
    if not __debug__:
        raise ValueError('Run without optimization to enable all release checks.')
    archive = pd.read_csv(Path(a39.__file__).parent / 'files/repeats_trace.csv')
    summary, traces = [], []
    for k in (3, 4):
        label, level, names, choice, clock, spikes = a39.load(cache, k, 120*k)
        ids, strata = checked_objects(cache, k, label, level, names, choice, clock)
        wo, wr = weights(k, strata)
        diff, timed, tick, _ = a39.coverage(choice, clock, label, level, names)
        for kind, mask in [('choice', diff), ('timing', timed)]:
            rows, pairs, delta = a39.differences(kind, mask, tick, choice, spikes)
            stats, trace = contrast(f'{k}class', kind, rows, pairs, delta, ids, wo, wr, archive)
            summary.append(stats)
            traces.append(trace)
    out.mkdir(exist_ok=True, parents=True)
    for stem, table in [('neural', pd.DataFrame(summary)), ('neural_trace', pd.concat(traces))]:
        table.to_csv(out/(stem+'.csv'), index=False, float_format='%.12g', lineterminator='\n')
    print('Matched every A39 time point and repeat interval. Verified crossed weights.')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--cache', type=Path, required=True)
    cli.add_argument('--out', type=Path, required=True)
    args = cli.parse_args()
    main(args.cache, args.out)
