"""Paired post-choice leadership on fixed R10 paths, with crossed uncertainty."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RELEASE = HERE.parents[2] / 'publication' / 'r10'
FILES = HERE / 'files'
STATES = {'target': 'target_leads', 'chosen': 'choice_leads',
          'other': 'other_leads', 'tie': 'ties'}
DELAYS = (50, 100)
DRAWS = 50_000


def load(cache, task, k):
    """Check A39 observations against the archived object and choice indexes."""
    with np.load(cache / f'{task}.npz') as z:
        d = {key: z[key] for key in ('object', 'label', 'noise', 'image', 'repeat', 'choice',
                                     'commit_ms', 'rel_ms', 'event', 'extra_dose')}
    i, r = d['image'], d['repeat']
    n = k * 180
    np.testing.assert_array_equal(np.sort(10 * i + r), np.arange(10 * n))
    np.testing.assert_array_equal(np.unique(r), np.arange(10))
    with np.load(RELEASE / 'reference/aggregate_reference.npz') as ref:
        names = [s.split('-')[0] for s in ref[task + '__source_id']]
        np.testing.assert_array_equal(d['object'], np.array(names)[i])
        np.testing.assert_array_equal(d['label'], ref[task + '__labels'][i])
        np.testing.assert_array_equal(d['noise'], ref[task + '__noise'][i])
    with np.load(RELEASE / task / 'expected.npz') as ref:
        key = 10 * ref['image_indices_0'] + ref['repeat' if k == 3 else 'repeat_ids']
        np.testing.assert_array_equal(np.sort(key), np.arange(10 * n))
        rows = np.argsort(10 * i + r)[key]
        np.testing.assert_array_equal(d['choice'][rows], ref['choice'])
        np.testing.assert_allclose(d['commit_ms'][rows], ref['crossing_time_ms'],
                                   atol=1e-7, rtol=0, equal_nan=True)
    clock = d['commit_ms'][d['choice'] >= 0]
    assert clock.min() >= 50 and clock.max() + 100 <= 2999.9
    np.testing.assert_array_equal(d['rel_ms'], np.arange(-50, 101))
    np.testing.assert_array_equal(d['event'].shape, (n * 10, 151, k))
    np.testing.assert_array_equal(d['extra_dose'].shape, (n * 10, 2, k))
    return d


def leaders(d):
    """Trailing 50 ms of integer spike counts. Retain exact ties."""
    counts = d['event'][:, [50, 100, 150]]
    top = counts.max(axis=-1, keepdims=True)
    pool = np.where((counts == top).sum(-1) == 1, counts.argmax(-1), -1)
    y, c = d['label'], d['choice']
    error = (c >= 0) & (c != y)
    eligible = error & (pool[:, 0] == c)
    follow = pool[:, 1:]
    flags = np.stack([follow == y[:, None], follow == c[:, None],
                      (follow >= 0) & (follow != c[:, None]) & (follow != y[:, None]),
                      follow < 0], axis=2)
    np.testing.assert_array_equal(flags[eligible].sum(2), 1)
    return error, eligible, flags, (error & (pool[:, 2] == y)).sum()


def check_inputs(task, d, eligible, flags):
    """Reconstruct both delays and all five input strata at every level."""
    inputs = pd.read_csv(FILES / 'error_input.csv', dtype={'replacement_pct': str})
    inputs = inputs[inputs.task == task].set_index(['replacement_pct', 'delay_ms', 'input_leader'])
    assert inputs.index.is_unique and len(inputs) == 60
    for j, ms in enumerate(DELAYS):
        dose = d['extra_dose'][:, j]
        mass = dose.sum(1)
        gap = np.diff(np.sort(dose, axis=1)[:, -2:], axis=1).ravel()
        best = dose.argmax(1)
        group = np.select([mass == 0, gap <= 1e-12 * mass, best == d['label'],
                           best == d['choice']], ['silent', 'tie', 'target', 'chosen'], 'other')
        for level in ('all', '68', '74', '80', '86', '92'):
            base = eligible if level == 'all' else eligible & (d['noise'] == int(level))
            target = set(d['image'][base & (group == 'target')])
            rest = set(d['image'][base & (group != 'target')])
            for g in ('silent', 'tie', 'target', 'chosen', 'other'):
                mask = base & (group == g)
                row = inputs.loc[(level, ms, g)]
                assert mask.sum() == row.paths
                assert len(set(d['image'][mask])) == row.images
                assert (len(target), len(rest), len(target & rest)) == (
                    row.target_input_images, row.remaining_images, row.shared_images)
                np.testing.assert_array_equal(flags[mask, j].sum(0), row[list(STATES.values())])


def crossed(k, d, eligible, flags):
    """Resample complete source objects by category and repeats across the task."""
    names, obj = np.unique(d['object'], return_inverse=True)
    repeat = d['repeat']
    assert len(names) == {3: 29, 4: 39}[k]
    strata = [np.unique(obj[d['label'] == c]) for c in range(k)]
    np.testing.assert_array_equal(np.sort(np.concatenate(strata)), np.arange(len(names)))
    for value in (68, 74, 80, 86, 92):
        np.testing.assert_array_equal(5 * np.bincount(obj[d['noise'] == value]), np.bincount(obj))
    # Sufficient statistics retain the same eligible paths at both follow-ups.
    x = np.column_stack([np.ones(eligible.sum()), flags[eligible].reshape(-1, 8)])
    cells = np.zeros((len(names), 10, x.shape[1]))
    np.add.at(cells, (obj[eligible], repeat[eligible]), x)
    np.testing.assert_array_equal(cells.sum((0, 1)), x.sum(0))
    rng = np.random.default_rng(390300 + k)
    objects = np.zeros((DRAWS, len(names)))
    for group in strata:
        count = len(group)
        objects[:, group] = rng.multinomial(count, np.full(count, 1 / count), size=DRAWS)
    repeats = rng.multinomial(10, np.full(10, .1), size=DRAWS)
    sums = np.einsum('di,dj,ijk->dk', objects, repeats, cells, optimize=True)
    for b in (0, 1, 100, DRAWS - 1):
        weight = objects[b, obj[eligible]] * repeats[b, repeat[eligible]]
        np.testing.assert_array_equal(weight @ x, sums[b])
    assert sums[:, 0].min() > 0
    boot = 100 * sums[:, 1:].reshape(DRAWS, 2, 4) / sums[:, :1, None]
    np.testing.assert_allclose(boot.sum(2), 100)
    return boot


def compute(cache, k):
    task = f'{k}class'
    d = load(cache, task, k)
    error, eligible, flags, all_target = leaders(d)
    base = pd.read_csv(FILES / 'followup.csv')
    ref = base[(base.task == task) & (base.outcome == 'error') &
               (base.replacement_pct == 'all') & (base.category == 'all')]
    assert len(ref) == 1 and ref.iloc[0].target_leads_plus100 == all_target
    check_inputs(task, d, eligible, flags)
    valid = flags[eligible]
    counts = valid.sum(0)
    boot = crossed(k, d, eligible, flags)
    print(f'{task}: {error.sum()} errors, {eligible.sum()} with chosen pool leading, '
          f'{all_target} target leads at +100 ms across all errors.')
    lo, hi = np.quantile(boot, [.025, .975], axis=0)
    delta = boot[:, 1, 0] - boot[:, 0, 0]
    # Only the two target-lead changes form the Bonferroni family.
    lower, upper = np.quantile(delta, [.0125, .9875])
    for s, state in enumerate(STATES):
        row = dict(task=task, state=state, errors=error.sum(), eligible=eligible.sum(),
                   images=len(set(d['image'][eligible])), objects=len(set(d['object'][eligible])))
        for j, ms in enumerate(DELAYS):
            n = counts[j, s]
            row[f'n{ms}'] = n
            row[f'pct{ms}'] = 100 * n / eligible.sum()
            # No interval for an unobserved state. Resampling cannot generate it.
            row[f'lo{ms}'] = lo[j, s] if n else np.nan
            row[f'hi{ms}'] = hi[j, s] if n else np.nan
        a, b = valid[:, 0, s], valid[:, 1, s]
        row['gained'] = (~a & b).sum()
        row['lost'] = (a & ~b).sum()
        row['change_pp'] = 100 * (row['gained'] - row['lost']) / eligible.sum()
        row['lo_bonf'] = lower if state == 'target' else np.nan
        row['hi_bonf'] = upper if state == 'target' else np.nan
        yield row


def audit(frame):
    """Check reported denominators and point estimates from public tables alone."""
    inputs = pd.read_csv(FILES / 'error_input.csv')
    follow = pd.read_csv(FILES / 'followup.csv')
    assert len(frame) == 8
    for task in ('3class', '4class'):
        tab = frame[frame.task == task].set_index('state').loc[list(STATES)]
        baseline = follow[(follow.task == task) & (follow.replacement_pct == 'all')
                          & (follow.category == 'all') & (follow.outcome == 'error')]
        assert len(baseline) == 1
        base = baseline.iloc[0]
        assert (tab.errors == base.paths).all()
        assert (tab.eligible == base.choice_leads_at_choice).all()
        assert tab.loc['target', 'n100'] == base.chosen_then_target
        for ms in DELAYS:
            rows = inputs[(inputs.task == task) & (inputs.replacement_pct == 'all')
                          & (inputs.delay_ms == ms)]
            assert len(rows) == 5 and rows.paths.sum() == base.choice_leads_at_choice
            assert (rows.target_input_images + rows.remaining_images - rows.shared_images
                    == tab.images.iloc[0]).all()
            if ms == 100:
                target = rows[rows.input_leader == 'target'].iloc[0]
                assert target.target_leads == base.chosen_then_target_new_target_input
            n = tab[f'n{ms}']
            np.testing.assert_array_equal(n, rows[list(STATES.values())].sum(axis=0))
            assert n.sum() == base.choice_leads_at_choice
            np.testing.assert_allclose(tab[f'pct{ms}'], 100 * n / tab.eligible, rtol=0, atol=1e-9)
            lo, hi = tab[f'lo{ms}'], tab[f'hi{ms}']
            assert (lo.isna() == (n == 0)).all() and (hi.isna() == (n == 0)).all()
            assert ((0 <= lo[n > 0]) & (lo[n > 0] <= hi[n > 0]) & (hi[n > 0] <= 100)).all()
        np.testing.assert_array_equal(tab.n100 - tab.n50, tab.gained - tab.lost)
        np.testing.assert_allclose(tab.pct100 - tab.pct50, tab.change_pp, rtol=0, atol=1e-9)
        assert (tab.gained <= tab.n100).all() and (tab.lost <= tab.n50).all()
        bounds = tab[['lo_bonf', 'hi_bonf']]
        assert bounds.drop('target').isna().all().all()
        assert -100 <= bounds.loc['target', 'lo_bonf'] <= bounds.loc['target', 'hi_bonf'] <= 100
        item = tab.loc['target']
        print(f'{task}: target {item.pct50:.2f}% to {item.pct100:.2f}%, '
              f'{item.change_pp:+.2f} pp [{item.lo_bonf:.2f}, {item.hi_bonf:.2f}].')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Use Python without -O to keep checks active.')
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cache', type=Path, help='A39 path cache produced by extract.py')
    ap.add_argument('--out', type=Path, help='Write a rebuilt CSV in this directory')
    args = ap.parse_args()
    destination = FILES / 'postchoice_stats.csv'
    if args.out and not args.cache:
        ap.error('--out needs --cache')
    if args.cache:
        estimates = pd.DataFrame([row for k in (3, 4) for row in compute(args.cache, k)])
        audit(estimates)
        if args.out:
            args.out.mkdir(parents=True, exist_ok=True)
            destination = args.out / destination.name
            estimates.to_csv(destination, index=False, float_format='%.12g', lineterminator='\n')
        pd.testing.assert_frame_equal(estimates, pd.read_csv(destination), rtol=0, atol=1e-9)
        print('Verified path-based estimates and crossed bootstrap intervals.')
    else:
        audit(pd.read_csv(destination))
        print('Verified public aggregate counts and percentages only.')
