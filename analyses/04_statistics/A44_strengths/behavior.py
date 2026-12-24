"""Compare frozen R10 with human category and observer references on the full grid."""
import argparse
from importlib import import_module
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CAT = HERE.parents[1]
sys.path.insert(0, str(CAT))
directions = import_module("01_behavior.A43_synthesis.directions")
sampling = directions.a42
fit = sampling.fit
A40 = CAT / "01_behavior/A40_fit/files"
TASKS = ("3class", "4class")
OUTCOMES = ("accuracy_pct", "departure_ms", "confidence")
UNITS = ("pp", "ms", "points")
N = 5000


def interval(v):
    """The leading row is the observed design. Remaining rows are resamples."""
    x = v[1:]
    valid = np.isfinite(x)
    lo, hi = np.quantile(x[valid], [0.025, 0.975])
    return int(valid.sum()), lo, hi


def correlation(x, y):
    # All arrays entering this operation have zero grand mean within a draw.
    axes = (1, 2)
    return sampling.divide((x*y).sum(axes), np.sqrt((x*x).sum(axes) * (y*y).sum(axes)))


def benchmark(task, h, w):
    """Shapes are (observed + draws, category, replacement, measure)."""
    k = h.shape[1]
    ref = (h.sum(1, keepdims=True) - h) / (k-1)
    hw = np.abs(h-w).mean((1, 2))
    hr = np.abs(h-ref).mean((1, 2))
    u, v = [z - z.mean(1, keepdims=True) for z in (h, w)]
    fit.same(hr, k/(k-1)*np.abs(u).mean((1, 2)))
    a, b = [z - z.mean(2, keepdims=True) for z in (u, v)]
    for z in (a, b):
        for axis in (1, 2):
            m = z.mean(axis)
            fit.same(m[np.isfinite(m)], 0)
    result = {}
    for name, values in [
        ("mae_gain", hr-hw),
        ("raw_r", correlation(*[z-z.mean((1, 2), keepdims=True) for z in (h, w)])),
        ("level_removed_r", correlation(u, v)),
        ("interaction_r", correlation(a, b)),
    ]:
        for j, measure in enumerate(OUTCOMES):
            row = result.setdefault(measure, dict(task=task, metric=measure, unit=UNITS[j],
                                    cells=k*5, wang_mae=hw[0, j], other_categories_mae=hr[0, j]))
            n, lo, hi = interval(values[:, j])
            row.update({name: values[0, j], name+"_draws": n,
                        name+"_lo95": lo, name+"_hi95": hi})
    return list(result.values())


def weights(grid, src):
    """Match A43 sampling and prepend one row of unweighted observations."""
    keys, ids = np.unique([s.split("-")[0] for s in src], return_inverse=True)
    groups = [np.unique(ids[block[0]]) for block in grid]
    np.testing.assert_array_equal(np.sort(np.concatenate(groups)), np.arange(len(keys)))
    rng = np.random.default_rng(675360 + len(grid))

    def draw(n):
        return np.vstack((np.ones(n), rng.multinomial(n, np.ones(n)/n, size=N)))

    objects = np.empty((N+1, len(keys)))
    for group in groups:
        objects[:, group] = draw(len(group))
    return ids, objects, draw(20), draw(10)


def profiles(x, m, people):
    """Target-wise errors with all copies of each target excluded from its peers."""
    weight = people[:, :, None, None]
    total = people.sum(1)[:, None]
    assert (people < total).all()
    # Missing data on an unselected identity must have zero weight.
    x = np.where(weight > 0, x, 0.)
    combined = (weight*x).sum(1, keepdims=True)
    peers = (combined - weight*x) / (total - people)[:, :, None, None]
    # Equal weight across cells. Rows with a missing contributing cell stay undefined.
    wang = np.abs(x-m[:, None]).mean(2)
    other = np.abs(x-peers).mean(2)
    gain = other-wang

    def average(z):
        return (z*people[:, :, None]).sum(1)/total

    return average(wang), average(other), average(gain), gain[0]


def check_one_draw(h, w, grid, ids, obj, people, repeats, centered, scored):
    """Independently reconstruct a joint draw by repeating actual rows."""
    targets = np.repeat(np.arange(len(h)), people.astype(int))
    paths = np.repeat(np.arange(len(w)), repeats.astype(int))
    human, wang = [], []
    for images in grid.reshape(-1, 36):
        sample = np.repeat(images, obj[ids[images]].astype(int))
        human.append(np.nanmean(h[targets][:, sample], axis=1))
        wang.append(np.nanmean(w[paths][:, sample], axis=(0, 1)))
    x, m = np.stack(human, axis=1), np.stack(wang)
    if centered:
        x -= x.mean(1, keepdims=True)
        m -= m.mean(0)
    other = np.stack([x[targets != index].mean(0) for index in targets])
    wang_error = abs(x-m).mean((0, 1))
    peer_error = abs(x-other).mean((0, 1))
    for arr, expected in zip(scored[:3], (wang_error, peer_error, peer_error-wang_error)):
        fit.same(arr[1], expected)


def unit_sums(summary, grid_ids, weights):
    """Collapse view-weighted sums and counts while keeping categories separate."""
    output = []
    for z in summary:
        blocks = []
        for group in grid_ids:
            block = weights[:, group] @ z[group].reshape(len(group), -1)
            blocks.append(block.reshape(len(weights), z.shape[1], 5, 3))
        output.append(np.concatenate(blocks, axis=2))
    return output


def observer_comparison(task, data_dir, draws_h, draws_w):
    cats, grid, src, _, h, w, *_ = fit.data(data_dir, task)
    ids, objs, people, repeats = weights(grid, src)
    grid_ids = [np.unique(ids[g[0]]) for g in grid]
    hp = sampling.summaries(h, grid, ids, objs.shape[1])
    wp = sampling.summaries(w, grid, ids, objs.shape[1])
    # Work in small batches to keep the participant by condition profiles local.
    parts = {(mode, centering): [] for mode in ("objects", "crossed")
             for centering in ("raw", "centered")}
    for start in range(0, N+1, 200):
        idx = slice(start, start+200)
        ow = objs[idx]

        h_sum, h_n = unit_sums(hp, grid_ids, ow)
        w_sum, w_n = unit_sums(wp, grid_ids, ow)
        observed = sampling.divide(h_sum, h_n)
        for mode in ("objects", "crossed"):
            pw, rw = people[idx], repeats[idx]
            if mode == "objects":
                pw, rw = np.ones_like(pw), np.ones_like(rw)

            def pool(s, n, unit_weights):
                def aggregate(v):
                    return np.einsum("bu,bucd->bcd", unit_weights, v)
                return sampling.divide(aggregate(s), aggregate(n))

            estimated = pool(w_sum, w_n, rw)
            if mode == "crossed":
                # Reconstruct every A43 draw including equal weighting for confidence.
                s, n = h_sum.copy(), h_n.copy()
                s[..., 2] /= np.maximum(n[..., 2], 1)
                n[..., 2] = n[..., 2] > 0
                shape = (len(ow), len(cats), 5, 3)
                fit.same(pool(s, n, pw).reshape(shape), draws_h[idx])
                fit.same(estimated.reshape(shape), draws_w[idx])

            for centering in ("raw", "centered"):
                x, y = observed, estimated
                if centering == "centered":
                    x = x - x.mean(2, keepdims=True)
                    y = y - y.mean(1, keepdims=True)
                estimates = profiles(x, y, pw)
                if start == 0 and mode == "crossed":
                    check_one_draw(h, w, grid, ids, ow[1], pw[1], rw[1],
                                   centering == "centered", estimates)
                parts[mode, centering].append(estimates)

    output = []
    for centering in ("raw", "centered"):
        w0, p0, delta, target_gain = parts["crossed", centering][0]
        for j, metric in enumerate(OUTCOMES):
            gain = target_gain[:, j]
            row = dict(task=task, metric=metric, unit=UNITS[j], profile=centering,
                       cells=len(cats)*5, people=20, wang_mae=w0[0, j], peer_mae=p0[0, j],
                       mae_gain=delta[0, j], wang_lower=int((gain > 1e-10).sum()),
                       peer_lower=int((gain < -1e-10).sum()))
            for mode in ("objects", "crossed"):
                v = np.concatenate([chunk[2][:, j] for chunk in parts[mode, centering]])
                fit.same(v[0], row["mae_gain"])
                assert len(v) == N+1
                n, lo, hi = interval(v)
                row.update({mode+"_draws": n, mode+"_lo95": lo, mode+"_hi95": hi})
            output.append(row)
    return output


def check(out):
    """Rebuild observed correlations and check errors against public A40 tables."""
    cells = pd.read_csv(A40/"fit_cells.csv").sort_values(["task", "category", "replacement_pct"])
    old = pd.read_csv(A40/"benchmarks.csv").set_index(["task", "metric", "predictor"])
    people = pd.read_csv(A40/"participants_profiles.csv")
    observed = people[people.support=="available"].set_index(["task", "metric", "analysis"])
    summary = pd.read_csv(out/"behavior_benchmark.csv").set_index(["task", "metric"])
    peer = pd.read_csv(out/"behavior_profiles.csv").set_index(["task", "metric", "profile"])
    assert len(summary)==6 and len(peer)==12
    for frame in (summary, peer):
        assert frame.index.is_unique and np.isfinite(frame.select_dtypes(include="number").values).all()
        for key in frame.columns:
            if key.endswith("_draws"):
                stem = key.removesuffix("_draws")
                assert frame[key].between(1, N).all()
                assert (frame[stem+"_lo95"] <= frame[stem+"_hi95"]).all()
    for task in TASKS:
        t = cells[cells.task==task]
        for metric in OUTCOMES:
            row = summary.loc[task, metric]
            for name, key in (("wang", "wang_mae"), ("other_categories", "other_categories_mae")):
                fit.same(row[key], old.loc[(task, metric, name), "mae"])
            fit.same(row.mae_gain, row.other_categories_mae-row.wang_mae)
            z = np.stack([t[metric+"_"+source].to_numpy().reshape(-1, 5)
                          for source in ("human", "wang")])
            for key, axis in (("raw_r", None), ("level_removed_r", 1), ("interaction_r", 2)):
                if axis is not None:
                    z -= z.mean(axis, keepdims=True)
                fit.same(np.corrcoef(z.reshape(2, -1))[0, 1], row[key])
            for profile in ("raw", "centered"):
                r = peer.loc[task, metric, profile]
                a = observed.loc[task, metric.split("_")[0], profile]
                fit.same([r.wang_mae, r.peer_mae, r.mae_gain, r.wang_lower, r.peer_lower],
                         [a.wang_mae, a.lopo_mae, -a.difference, a.wang_lower_count, a.lopo_lower_count])
                fit.same(r.peer_mae-r.wang_mae, r.mae_gain)
    print("Verified 6 benchmark contrasts, 18 correlations and 12 observer comparisons.")


def main(args):
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    if args.check:
        check(args.out)
        return
    if not args.data_dir:
        raise ValueError("Pass --data-dir with authorized screened records or use --check.")
    b, p = [], []
    for task in TASKS:
        _, h, w = directions.samples(task, args.data_dir)
        b.extend(benchmark(task, h, w))
        p.extend(observer_comparison(task, args.data_dir, h, w))
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("benchmark", b), ("profiles", p)):
        pd.DataFrame(rows).to_csv(args.out/("behavior_"+name+".csv"), index=False,
                                  float_format="%.12g", lineterminator="\n")
    check(args.out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--out", type=Path, default=HERE/"files")
    main(parser.parse_args())
