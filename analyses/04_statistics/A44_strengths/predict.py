"""Early features and human behavior. Refit the A41 ridge probe under object deletions."""
import argparse
import importlib
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import t

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
a41 = importlib.import_module("05_neural.A41_origins.contributions.predict")
MODEL = ("condition", "visual", "input", "wang")
RMSE = [name + "_rmse" for name in MODEL]
EFFECT = ("visual", "input_increment", "upstream", "wang_increment", "full")
SPLITS = 100


def estimate(blocks, y, cell, obj, fold, weight, density=None):
    """One out-of-fold prediction per image per model, using identical fold assignments."""
    xy = np.column_stack([y] + blocks)
    block = np.repeat(np.arange(5), [x.shape[1] for x in blocks])
    assert np.isfinite(xy).all() and weight.min() > 0
    pred = np.full((len(y), len(MODEL)), np.nan)
    # Combine the training statistics for all cells in one matrix product.
    indicators = np.eye(cell.max() + 1)[cell].T
    for held in np.unique(fold):
        test = fold == held
        train = ~test
        assert not np.intersect1d(obj[test], obj[train]).size
        tw = weight * train
        cm = indicators * tw
        assert cm.sum(axis=1).min() > 0
        cm /= cm.sum(axis=1, keepdims=True)
        baseline = (cm @ xy)[cell]
        r = xy - baseline
        if density is not None:
            # A41 encoded-control check. Residualize both target and predictors.
            d = density - (cm @ density)[cell]
            coef = np.linalg.lstsq(d[train, None] * np.sqrt(tw[train, None]),
                                   r[train] * np.sqrt(tw[train, None]), rcond=None)[0]
            fit_d = d[:, None] @ coef
            baseline += fit_d
            r -= fit_d
        pred[test, 0] = baseline[test, 0]
        scale = np.sqrt((tw @ np.square(r[:, 1:])) / tw.sum())
        live = scale > 1e-9
        labels = block[live]
        x = r[:, 1:][:, live] / scale[live]
        x /= np.sqrt(np.bincount(labels)[labels])
        wx = tw[:, None] * x
        gram = x.T @ wx + (0.1 * tw.sum()) * np.eye(x.shape[1])
        xy_train = wx.T @ r[:, 0]
        for j, stop in enumerate((3, 4, 5), 1):
            p = int((labels < stop).sum())
            beta = np.linalg.solve(gram[:p, :p], xy_train[:p])
            pred[test, j] = pred[test, 0] + x[test, :p] @ beta
    assert np.isfinite(pred).all()
    return pred


def gains(mse):
    """All changes in squared prediction error share the condition-only denominator."""
    b, v, i, w = mse
    assert b > 0
    return 100 * np.array([b-v, v-i, b-i, i-w, b-w]) / b


def partitions(cell, obj, seed):
    """Spread the objects of each category over five test folds."""
    rng = np.random.default_rng(seed)
    groups = [np.unique(obj[cell // 5 == c]) for c in np.unique(cell // 5)]
    assert min(map(len, groups)) >= 5
    for _ in range(SPLITS):
        slot = np.full(obj.max() + 1, -1)
        for group in groups:
            slot[rng.permutation(group)] = rng.permutation(5)[np.arange(len(group)) % 5]
        assert slot.min() >= 0
        yield slot[obj]


def jackknife(x, y, cell, obj):
    """Delete an identity before refitting all remaining held-out-object folds."""
    variance = np.zeros(len(EFFECT))
    deletions = []
    for c in np.unique(cell // 5):
        group = np.unique(obj[cell // 5 == c])
        n = len(group)
        rows = []
        for drop in group:
            keep = obj != drop
            w = np.where(cell[keep] // 5 == c, n / (n-1), 1.)
            p = estimate([a[keep] for a in x], y[keep], cell[keep], obj[keep], obj[keep], w)
            rows.append(gains(np.average((p - y[keep, None])**2, axis=0, weights=w)))
        res = np.asarray(rows)
        variance += (n-1) / n * np.square(res - res.mean(axis=0)).sum(axis=0)
        deletions.extend(rows)
    assert len(deletions) == len(np.unique(obj))
    return np.sqrt(variance), np.array(deletions)


def run(out):
    if not __debug__:
        raise RuntimeError("Enable assertions for all checks.")
    summary, cells, sensitivity = [], [], []
    original = pd.read_csv(a41.OUT / 'sensitivity.csv')
    for k in (3, 4):
        task = f'{k}class'
        names, c, g, mask, y, alt, early, _ = a41.data(k)
        with np.load(a41.L / f'{task}_latencies.npz') as data:
            density = data['inputs'][:, 1].astype(float)
        for m, endpoint in enumerate(a41.ENDS):
            keep = mask if m == 2 else np.ones(len(c), bool)
            x = [block[keep] for block in early]
            cell, obj, target = c[keep], g[keep], y[keep, m]
            assert np.array_equal(np.unique(obj), np.unique(g))
            w = np.ones(len(target))
            checks = [('main', target, None), ('encoded_control', target, density[keep])]
            if k == 3:
                checks.append(('drop_conflict', alt[keep, m], None))
            for label, truth, control in checks:
                p = estimate(x, truth, cell, obj, obj, w, control)
                err = (p - truth[:, None])**2
                mse = err.mean(axis=0)
                effects = gains(mse)
                ref = original.query('task == @task and endpoint == @endpoint and run == @label and block == "Wang"')
                assert len(ref) == 1 and ref.iloc[0].images == len(target)
                r = ref.iloc[0]
                np.testing.assert_allclose([*np.sqrt(mse[[0, 2, 3]]), *effects[[3, 4]]],
                    [r.base_rmse, r.without_rmse, r.full_rmse, r.unique_gain, r.full_gain],
                    rtol=1e-7, atol=1e-7)
                sensitivity.append(dict(task=task, endpoint=endpoint, variant=label, images=len(target),
                                        **dict(zip(EFFECT, effects))))
                if label == 'main':
                    main, errors, point, rmse = p, err, effects, np.sqrt(mse)
            # Validate the A41 implementation and ensure changes to test labels stay local.
            reference = a41.fit(x, target, cell, obj, 0.1, 'object')
            np.testing.assert_allclose(main[:, [0, 2, 3]], reference[:, [0, 6, 1]], atol=1e-8, rtol=0)
            test = obj == 0
            altered = estimate(x, target + 50 * test, cell, obj, obj, w)
            np.testing.assert_allclose(altered[test], main[test], atol=1e-9, rtol=0)
            for j in range(k * 5):
                who = cell == j
                ms = errors[who].mean(axis=0)
                cells.append(dict(task=task, category=names[j//5], replacement_pct=a41.LEVELS[j%5],
                                  endpoint=endpoint, images=int(who.sum()), objects=len(np.unique(obj[who])),
                                  **dict(zip(RMSE, np.sqrt(ms))), **dict(zip(EFFECT, gains(ms)))))
            se, deleted = jackknife(x, target, cell, obj)
            dof = len(np.unique(obj)) - k
            critical = t.ppf(.975, dof)
            repeated = []
            for fold in partitions(cell, obj, 44190+k):
                p = estimate(x, target, cell, obj, fold, w)
                repeated.append(gains(((p - target[:, None])**2).mean(axis=0)))
            for j, contrast in enumerate(EFFECT):
                vals = np.array(repeated)[:, j]
                a, b, d = np.quantile(vals, [.025, .5, .975])
                summary.append(dict(task=task, endpoint=endpoint, contrast=contrast, images=len(obj),
                                    objects=len(np.unique(obj)), **dict(zip(RMSE, rmse)),
                                    gain_pct=point[j], jackknife_se=se[j], df=dof,
                                    lo95=point[j]-critical*se[j], hi95=point[j]+critical*se[j],
                                    deletion_min=deleted[:, j].min(), deletion_max=deleted[:, j].max(),
                                    fivefold_splits=len(vals), fivefold_positive=int((vals > 0).sum()),
                                    fivefold_p025=a, fivefold_median=b, fivefold_p975=d))
            print(task, endpoint, 'verified nested predictions and refits', flush=True)
    assert len(summary) == 30 and len(cells) == 105 and len(sensitivity) == 15
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in [('summary', summary), ('cells', cells), ('sensitivity', sensitivity)]:
        pd.DataFrame(rows).to_csv(out / f'predict_{name}.csv', index=False, float_format='%.12g',
                                  lineterminator='\n')


def verify(folder):
    """Check aggregate results against cell-level losses and A41 without private records."""
    if not __debug__:
        raise RuntimeError("Enable assertions for all checks.")
    s = pd.read_csv(folder / "predict_summary.csv")
    d = pd.read_csv(folder / "predict_cells.csv")
    v = pd.read_csv(folder / "predict_sensitivity.csv")
    source = pd.read_csv(a41.OUT / "summary.csv").query("block == 'Wang'")
    assert len(s) == 30 and len(d) == 105 and len(v) == 15
    assert not d.duplicated(["task", "endpoint", "category", "replacement_pct"]).any()
    assert d.objects.min() >= 6 and len(source) == 6
    assert ((s.fivefold_positive >= 0) & (s.fivefold_positive <= SPLITS)).all()
    assert (s.fivefold_splits == SPLITS).all() and (s.jackknife_se > 0).all()
    assert (s.fivefold_p025 <= s.fivefold_median).all() and (s.fivefold_median <= s.fivefold_p975).all()
    assert (s.deletion_min <= s.deletion_max).all()
    width = t.ppf(.975, s.df) * s.jackknife_se
    np.testing.assert_allclose(s.lo95, s.gain_pct - width, atol=1e-8)
    np.testing.assert_allclose(s.hi95, s.gain_pct + width, atol=1e-8)
    for r in source.itertuples():
        task, ep = r.task, r.endpoint
        rows = d.query("task == @task and endpoint == @ep")
        stats = s.query("task == @task and endpoint == @ep").set_index('contrast').loc[list(EFFECT)]
        control = v.query("task == @task and endpoint == @ep and variant == 'main'")
        assert len(rows) == int(task[0]) * 5 and rows.images.sum() == r.images and len(control) == 1
        mse = np.average(rows[RMSE] ** 2, axis=0, weights=rows.images)
        np.testing.assert_allclose(np.sqrt(mse)[[0, 2, 3]], [r.base_rmse, r.without_rmse, r.full_rmse])
        np.testing.assert_allclose(gains(mse)[[3, 4]], [r.unique_gain, r.full_gain], atol=1e-7)
        np.testing.assert_allclose(stats.gain_pct, gains(mse), atol=1e-7)
        np.testing.assert_allclose(control[list(EFFECT)].to_numpy()[0], gains(mse), atol=1e-7)
        np.testing.assert_allclose(stats[RMSE], np.tile(np.sqrt(mse), (len(EFFECT), 1)))
    print("Verified 105 prediction cells, 30 gain estimates and six A41 comparisons.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--out', type=Path, help='Rebuild from A41 caches and authorized human data.')
    mode.add_argument('--verify', type=Path, help='Check an aggregate output directory offline.')
    args = parser.parse_args()
    if args.out:
        run(args.out)
    verify(args.out or args.verify)
