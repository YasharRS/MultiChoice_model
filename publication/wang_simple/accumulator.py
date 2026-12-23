"""Independent first-passage decision rule on archived sensory rates."""

import json

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, softmax

from .files import PUB, writecsv

SEED = 42037
REPS = 10
BOUNDS = [
    0.025,
    0.05,
    0.1,
    0.15,
    0.2,
    0.3,
    0.4,
    0.5,
    0.65,
    0.8,
    1,
    1.25,
    1.5,
    2,
    2.5,
    3,
    4,
    5,
    6,
    8,
    10,
    12,
    16,
    20,
    25,
    30,
]
GATE_BINS = [0, 1, 2, 3, 4, 6, 9, 12]


def task(k, assets):
    """Reconstruct the inputs and check them against every stored R10 batch."""
    name = f"{k}class"
    p = json.loads((PUB / name / "protocol.json").read_bytes())
    with np.load(PUB / "reference/aggregate_reference.npz") as z:
        ref = {v.split("__")[1]: z[v] for v in z.files if v.startswith(name + "__")}
    ref["k"] = k
    ref["n"] = n = 180 * k
    ref["N"] = k * 120
    ref["cell"] = cell = 5 * ref["labels"].astype(int) + (ref["noise"].astype(int) - 68) // 6
    assert np.all(np.bincount(cell) == 36)
    ref["target"] = np.stack(
        [ref["human_accuracy"] * 100, ref["human_DT_s"] * 1000, ref["human_confidence"]]
    )
    ref["offset"] = p.get("DT_offset_s", p.get("fixed_DT_offset_s")) * 1000
    ref["sigmoid"] = [p["confidence_mapping"][key] for key in ("intercept", "slope")]
    ref["margins"] = (
        np.array([p["acceptance"][x] for x in ("choice_MAE_pp", "DT_MAE_ms")])
        if k == 3
        else np.array([p["policy"][x] for x in ("choice_MAE_pp_max", "DT_MAE_ms_max")])
    )
    with np.load(assets / name / "input_capsule.npz") as f:
        for key in ("source_id", "classes"):
            np.testing.assert_array_equal(ref[key], f[key])
        events = f["unit_first_event_by_bin"]
        edges = ref["edges"] = f["output_tick_edges"].astype(int)
        gain = float(f["task_output_unit_gain"]) * p["mu0"]
        assert events.shape == (n, 30, k) and int(f["native_pool_size"]) == ref["N"]
        assert edges[0] == 667 and edges[-1] == 5667 and np.all(edges[3:] - edges[:-3] == 500)
        signal = (
            events.sum(2, keepdims=True) * gain * softmax(events.cumsum(1).astype(float), axis=2)
        )
        calculated = signal / (np.diff(edges)[None, :, None] / 10000)
    rates = np.zeros_like(calculated)
    controls = np.empty((REPS, 40, 30, k))
    seen = np.zeros((REPS, n), int)
    ctrl = np.zeros(REPS, int)
    batches = sorted((assets / name / "raw").glob("r??_b??.npz"))
    for path in batches:
        with np.load(path, allow_pickle=False) as z:
            rep = int(z["repeat"])
            ph = z["phase"]
            use = ph == "data"
            img = z["image_indices_0"][use].astype(int)
            np.add.at(seen[rep], img, 1)
            r = z["input_bin_rates_hz"]
            assert np.array_equal(z["input_rate_tick_edges"], edges)
            assert int(z["pool_size"]) == ref["N"]
            np.testing.assert_allclose(calculated[img], r[use], rtol=0, atol=1e-11)
            if rep == 0:
                rates[img] = r[use]
            else:
                np.testing.assert_array_equal(rates[img], r[use])
            if (ph == "preferred").any():
                controls[rep] = np.concatenate((r[ph == "background"], r[ph == "preferred"]))
                ctrl[rep] += 1
    assert np.all(seen == 1) and np.all(ctrl == 1) and len(batches) == (50 if k == 3 else 60)
    assert not controls[:, :20].any() and np.all(
        np.sort(controls[:, 20:], -1) == [40] * (k - 1) + [240]
    )
    assert rates.min() >= 0 and rates.max() < 10000
    ref.update(rates=rates, controls=controls, batches=len(batches))
    return ref


def cumulative_draw(rates, edges, N, rng):
    # Trials by stimulus ticks by alternatives. Independent Bernoulli trials
    # of the 0.1-ms sensory PoissonGroup are summed across each pool.
    p = np.repeat(rates / 10000, np.diff(edges), axis=1)
    return np.cumsum(rng.binomial(N, p), axis=1, dtype=np.int32)


def pass_times(counts, gate_ticks, thresholds, start):
    """Find the earliest eligible count lead. A timeout yields (-1, -1, 0)."""
    # ticks are right boundaries. No pre-input evidence. Stop at first passage.
    leaders = counts.argmax(2)
    top = np.sort(counts, axis=2)
    gap = top[:, :, -1] - top[:, :, -2]
    rows = np.arange(len(counts))[:, None]
    results = []
    for gate in gate_ticks:
        first = max(gate - start - 1, 0)
        peak = np.maximum.accumulate(gap[:, first:], axis=1)
        index = np.array([row.searchsorted(thresholds, side="left") for row in peak]) + first
        responded = index < counts.shape[1]
        idx = np.minimum(index, counts.shape[1] - 1)
        chosen = leaders[rows, idx]
        win = counts[rows, idx] - np.where(
            (idx >= 500)[:, :, None], counts[rows, np.maximum(idx - 500, 0)], 0
        )
        a, b = np.indices(idx.shape)
        best = win[a, b, chosen].copy()
        win[a, b, chosen] = -1
        diff = best - win.max(2)
        assert np.all(
            gap[rows, idx][responded] >= np.broadcast_to(thresholds, idx.shape)[responded]
        )
        results.append(
            np.stack(
                [
                    np.where(responded, chosen, -1),
                    np.where(responded, idx + start + 1, -1),
                    np.where(responded, diff, 0),
                ],
                axis=2,
            )
        )
    return np.concatenate(results, axis=1).astype(np.int32)


def generate(task, stage, params=None):
    """Return an array indexed by rule, repeat, trial and (choice, tick, gap)."""
    k, n, N = task["k"], task["n"], task["N"]
    edges = task["edges"]
    if params is None:
        gates = edges[GATE_BINS]
        bounds = np.unique(np.rint(N * np.array(BOUNDS)).astype(int))
    else:
        gates = [params["gate_tick"]]
        bounds = np.array([params["count_bound"]])
    settings = np.array([(g, b) for g in gates for b in bounds])
    out = np.empty((len(settings), REPS, n + 40, 3), dtype=np.int32)
    for rep in range(REPS):
        rng = np.random.default_rng([SEED, k, stage, rep])
        drive = np.concatenate((task["rates"], task["controls"][rep]))
        for j in range(0, len(drive), 48):
            draws = cumulative_draw(drive[j : j + 48], edges, N, rng)
            block = pass_times(draws, gates, bounds, edges[0])
            out[:, rep, j : j + len(block)] = block.transpose(1, 0, 2)
        if rep in (0, 4, 9):
            print("k", k, "stage", stage, "repeat", rep + 1, "done", flush=True)
    return settings, out


def group(x, cell):
    # nanmean over observations within a class × degradation cell.
    g = np.broadcast_to(cell, x.shape)
    valid = np.isfinite(x)
    den = np.bincount(g[valid], minlength=int(cell.max() + 1))
    num = np.bincount(g[valid], weights=x[valid], minlength=len(den))
    return np.divide(num, den, where=den > 0, out=np.full_like(num, np.nan))


def interpret(t, arr):
    choice, tick, margin = arr[:, : t["n"]].transpose(2, 0, 1)
    lat = np.where(tick >= 0, tick / 10 - 50, np.nan)
    gap = np.where(margin > 0, margin / (0.05 * t["N"]), np.nan)
    mask = np.isfinite(gap) & t["confidence_C1_mask"]
    assert np.array_equal(choice >= 0, tick >= 0) and not np.any(mask & (choice < 0))
    return choice, lat, gap, mask


def guard(t, arr):
    ch, _, _, mask = interpret(t, arr)
    a = ch == t["labels"]
    n = t["n"]
    bg = arr[:, n : n + 20, 0] >= 0
    pref = arr[:, n + 20 :, 0]
    pref_y = t["controls"][:, 20:].sum(2).argmax(2)
    classes = np.arange(t["k"])
    available = np.eye(t["k"] * 5, dtype=int)[t["cell"]]
    ok = ((ch >= 0).mean(1) >= 0.95) & (mask.sum(1) >= 0.95 * t["confidence_C1_mask"].sum())
    ok &= (bg.sum(1) <= 1) & ((pref >= 0).mean(1) >= 0.5) & ((pref == pref_y).mean(1) > 1 / t["k"])
    ok &= (a.mean(1) > 1 / t["k"]) & ((mask @ available) > 0).all(1)
    for c in classes:
        ok &= (a[:, t["labels"] == c]).any(1) & ((pref == c) & (pref_y == c)).any(1)
    return {
        "technical_pass": bool(ok.all()),
        "repeats_passed": int(ok.sum()),
        "responses": int((ch >= 0).sum()),
        "min_responses": int((ch >= 0).sum(1).min()),
        "valid_C1": int(mask.sum()),
        "min_C1": int(mask.sum(1).min()),
        "max_background": int(bg.sum(1).max()),
        "min_preferred_correct": int((pref == pref_y).sum(1).min()),
    }


def calibrate(t, settings, dev, out):
    """Fit the simple model on development draws only, using aggregate targets."""
    records = []
    cell = t["cell"]
    truth = t["target"]
    for i, ((gate, bound), arr) in enumerate(zip(settings, dev)):
        ch, lat, _, _ = interpret(t, arr)
        ma = np.mean(abs(group((ch == t["labels"]) * 100.0, cell) - truth[0]))
        resid = truth[1] - group(lat, cell)
        off = max(0.0, float(np.nanmedian(resid)))
        md = np.mean(abs(resid - off))
        loss = np.array([ma, md]) / t["margins"]
        records.append(
            dict(
                idx=i,
                gate_tick=int(gate),
                count_bound=int(bound),
                offset_ms=off,
                accuracy_MAE_pp=float(ma),
                D_MAE_ms=float(md),
                worst=float(loss.max()),
                total=float(loss.sum()),
                **guard(t, arr),
            )
        )
    writecsv(out / f"{t['k']}_calibration.csv", records)
    admissible = [r for r in records if r["technical_pass"] and np.isfinite(r["worst"])]
    assert admissible
    best = min(admissible, key=lambda r: (r["worst"], r["total"], r["idx"]))
    _, _, gap, mask = interpret(t, dev[best["idx"]])
    x = np.log1p(gap[mask])
    categories = np.broadcast_to(cell, mask.shape)[mask]
    nobs = np.bincount(categories)

    def objective(v):
        c = 100 * expit(v[0] + v[1] * x)
        return float(np.abs(np.bincount(categories, weights=c) / nobs - truth[2]).mean())

    fits = [
        minimize(
            objective,
            x0=x0,
            method="Powell",
            bounds=[(-12, 12), (0, 20)],
            options={"xtol": 1e-8, "ftol": 1e-9},
        )
        for x0 in [(0.0, 1.0), (0.0, 0.25), (-1.0, 0.5)]
    ]
    bestfit = min((a for a in fits if a.success), key=lambda a: a.fun)
    return dict(
        **best,
        C_MAE=float(bestfit.fun),
        sigmoid=bestfit.x.tolist(),
        candidates=len(settings),
        admissible=len(admissible),
        development_seed_family=[SEED, t["k"], 1],
    )
