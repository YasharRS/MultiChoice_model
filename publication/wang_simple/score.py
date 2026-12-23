"""Scoring, optional individual-data analyses and crossed bootstrap."""

import csv

import numpy as np
from scipy.special import expit
from scipy.stats import rankdata

from .accumulator import group, guard, interpret
from .files import PUB


def load_humans(t, folder):
    k, n = t["k"], t["n"]
    file = folder / f"behavioral_{k}class_DT3_C1.csv"
    with file.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    ids = sorted({r["subject_id"] for r in rows})
    assert len(ids) == 20
    assert len(rows) == {3: 10785, 4: 14324}[k], "Expected screened DT3+C1 rows"
    ch, D, C = np.full((3, 20, n), np.nan)
    for row in rows:
        i, j = ids.index(row["subject_id"]), int(row["vision_sample_index"])
        assert 0 <= j < n
        assert np.isnan(ch[i, j]) and row["source_id"] == t["source_id"][j]
        assert round(float(row["noise_level"]) * 100) == t["noise"][j]
        assert int(row["true_label_vision"]) == t["labels"][j]
        assert row["valid_choice"] == row["valid_DT"] == "True"
        assert (row["valid_C"] == "True") == t["confidence_C1_mask"][j]
        ch[i, j] = int(row["choice_vision"])
        assert 0 <= ch[i, j] < k
        assert (ch[i, j] == t["labels"][j]) == (row["correct"] == "True")
        D[i, j] = 1000 * float(row["decision_time_s"])
        assert np.isfinite(D[i, j]) and D[i, j] >= 0
        if row["valid_C"] == "True":
            C[i, j] = float(row["confidence_0_100"])
            assert 0 <= C[i, j] <= 100
    assert np.isfinite(ch).sum() == len(rows)
    return ch, D, C


def load_r10(t):
    k = t["k"]
    with np.load(PUB / f"{k}class/expected.npz") as f:
        rep = f["repeat" if k == 3 else "repeat_ids"].astype(int)
        img = f["image_indices_0"].astype(int)
        ix = np.lexsort((img, rep))
        np.testing.assert_array_equal((rep * t["n"] + img)[ix], np.arange(10 * t["n"]))

        def mat(key):
            return f[key][ix].reshape(10, -1)

        ch = mat("choice")
        D = mat("crossing_time_ms") - 50 + t["offset"]
        np.testing.assert_allclose(D, mat("neural_latency_ms") + t["offset"], rtol=0, atol=1e-7)
        assert np.array_equal(np.isfinite(D), ch >= 0)
        C = np.where(t["confidence_C1_mask"], mat("confidence_fixed50"), np.nan)
        np.testing.assert_array_equal(np.isfinite(C), mat("confidence_valid_C1"))
        results = (ch, D, C)
        targets = np.stack(
            [f["cell_accuracy_percent"], 1000 * f["cell_DT_s"], f["cell_confidence"]]
        )
        np.testing.assert_allclose(metrics(t, results)[0], targets, rtol=0, atol=1e-7)
    return results


def baseline(t, par, paths):
    choice, lat, gap, valid = interpret(t, paths)

    def compute(off, ab):
        return (
            choice,
            lat + off,
            np.where(valid, 100 * expit(ab[0] + ab[1] * np.log1p(gap)), np.nan),
        )

    return (
        compute(par["offset_ms"], par["sigmoid"]),
        compute(t["offset"], t["sigmoid"]),
        guard(t, paths),
    )


def metrics(t, result, human=False):
    ch, D, C = result
    acc = np.where(np.isfinite(ch), 100.0 * (ch == t["labels"]), np.nan)
    cell = t["cell"]
    confidence = np.mean([group(z, cell) for z in C], 0) if human else group(C, cell)
    return np.stack([group(acc, cell), group(D, cell), confidence]), (acc, D, C)


def au(y, C):
    ok = np.isfinite(C)
    correct = y[ok] > 0
    n = correct.sum()
    return float((rankdata(C[ok])[correct].sum() - n * (n + 1) / 2) / (n * (ok.sum() - n)))


def probs(ch, k):
    return (
        np.stack([np.mean(ch == i, axis=0) for i in [*range(k), -1]], axis=1)
        / np.mean(np.isfinite(ch), 0)[:, None]
    )


def brier(ch, h, k):
    pred = probs(ch, k)
    np.testing.assert_allclose(pred.sum(1), 1)
    return np.mean(1 + np.sum(pred**2 - 2 * pred * probs(h, k), axis=1))


def calc(t, name, result, h):
    """Calculate per-condition errors and diagnostics on the original supports."""
    human = name == "Human"
    m, (a, D, C) = metrics(t, result, human)
    if human:
        np.testing.assert_allclose(m, t["target"], rtol=0, atol=1e-8)
    assert np.isfinite(m).all()
    vals = m.mean(1)
    error = np.zeros(3) if human else np.abs(m - t["target"]).mean(1)
    q = np.nanpercentile(np.where(a == 100, D, np.nan), [10, 90], axis=1)
    au2 = np.mean([au(x, y) for x, y in zip(a, C)])
    return {
        "k": t["k"],
        "model": name,
        "accuracy_pct": vals[0],
        "departure_ms": vals[1],
        "confidence_100": vals[2],
        "accuracy_MAE_pp": error[0],
        "departure_MAE_ms": error[1],
        "confidence_MAE": error[2],
        "resolved": np.isfinite(D).sum(),
        "trials": np.isfinite(a).sum(),
        "C1_defined": np.isfinite(C).sum(),
        "C1_total": np.sum(np.isfinite(a) & t["confidence_C1_mask"]),
        "AUROC2": au2,
        "correct_width_ms": np.mean(q[1] - q[0]),
        "D_hard_minus_easy_ms": (m[1, 4::5] - m[1, ::5]).mean(),
        "image_Brier": "" if human or h is None else brier(result[0], h, t["k"]),
    }


def support(t, r, s):
    # Intersection by image and repeat index only, no shared random numbers assumed.
    mask_d = np.isfinite(r[1]) & np.isfinite(s[1])
    mask_c = np.isfinite(r[2]) & np.isfinite(s[2])
    rows = []
    for label, x in [("Wang", r), ("Accumulator", s)]:
        departure = group(np.where(mask_d, x[1], np.nan), t["cell"])
        confidence = group(np.where(mask_c, x[2], np.nan), t["cell"])
        rows.append(
            {
                "k": t["k"],
                "model": label,
                "common_D": mask_d.sum(),
                "common_C": mask_c.sum(),
                "D_MAE": np.abs(departure - t["target"][1]).mean(),
                "C_MAE": np.abs(confidence - t["target"][2]).mean(),
            }
        )
    return rows


def bootstrap(t, h, w, s, draws=3000):
    # Same human and object resamples for the two fitted models.
    # Independent replicate resamples since the sensory draws are different.
    rng = np.random.default_rng(62191 + t["k"])
    obj = np.array([v.split("-")[0] for v in t["source_id"]])
    idx = np.argsort(t["cell"]).reshape(-1, 36)
    assert np.all(t["cell"][idx] == np.arange(5 * t["k"])[:, None])

    def resample(n):
        return rng.multinomial(n, np.ones(n) / n, size=draws)

    wt = np.zeros((draws, t["n"]))
    for j in range(t["k"]):
        take = t["labels"] == j
        objs, ind = np.unique(obj[take], return_inverse=True)
        wt[:, take] = resample(len(objs))[:, ind]

    def pool(x, ww, balance=False):
        result = np.empty((draws, len(idx)))
        for j, ii in enumerate(idx):
            weights = wt[:, ii]
            v = x[:, ii].T
            num = weights @ np.nan_to_num(v)
            den = weights @ np.isfinite(v).astype(float)
            if balance:
                num = np.divide(num, den, where=den > 0, out=np.zeros_like(num))
                den = den > 0
            denom = (den * ww).sum(1)
            result[:, j] = np.divide(
                (num * ww).sum(1), denom, out=np.full(draws, np.nan), where=denom > 0
            )
        return result

    views = []
    for j, model in enumerate((h, w, s)):
        w0 = resample(len(model[0]))
        vals = metrics(t, model, j == 0)[1]
        views.append(np.stack([pool(x, w0, j == 0 and e == 2) for e, x in enumerate(vals)], axis=1))
    delta = (abs(views[2] - views[0]) - abs(views[1] - views[0])).mean(2)
    simple_error = np.abs(metrics(t, s)[0] - t["target"]).mean(1)
    wang_error = np.abs(metrics(t, w)[0] - t["target"]).mean(1)
    observed = simple_error - wang_error
    rows = []
    for j, m in enumerate(["accuracy_MAE_pp", "departure_MAE_ms", "confidence_MAE"]):
        lo, hi = np.nanpercentile(delta[:, j], [2.5, 97.5])
        rows.append(
            {
                "k": t["k"],
                "error": m,
                "accumulator_minus_Wang": observed[j],
                "lower95": lo,
                "upper95": hi,
                "n_finite": int(np.isfinite(delta[:, j]).sum()),
                "n_draws": draws,
            }
        )
    return rows
