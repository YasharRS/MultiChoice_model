"""Independent first-passage check by direct threshold crossings."""

import numpy as np


def slow(counts, start, gate, bound):
    # Direct loop, no running maximum or searchsorted.
    for i, z in enumerate(counts):
        if start + i + 1 < gate:
            continue
        order = np.argsort(z)
        win = order[-1]
        if z[win] - z[order[-2]] >= bound:
            recent = z - counts[i - 500] if i >= 500 else z
            gap = recent[win] - max(np.delete(recent, win))
            return [win, start + i + 1, gap]
    return [-1, -1, 0]


def verify(t, par, saved):
    """Regenerate all evaluation paths with a different search and batch size."""
    k, n = t["k"], t["n"]
    g, b = par["gate_tick"], par["count_bound"]
    verified = 0
    for r in range(10):
        rng = np.random.default_rng([42037, k, 2, r])
        rates = np.concatenate((t["rates"], t["controls"][r]))
        edges = t["edges"]
        for j in range(0, len(rates), 31):
            x = rates[j : j + 31]
            idx = np.searchsorted(edges[1:], np.arange(667, 5667), side="right")
            draws = rng.binomial(120 * k, x[:, idx] / 10000.0)
            sums = np.cumsum(draws, axis=1)
            sorted_values = np.partition(sums, k - 2, axis=2)
            stop = sorted_values[:, :, -1] - sorted_values[:, :, -2] >= b
            stop[:, : max(g - 668, 0)] = False
            loc = stop.argmax(1)
            sel = np.arange(len(x))
            chosen = sums[sel, loc].argmax(1)
            cnt = sums[sel, loc] - np.where(
                (loc >= 500)[:, None], sums[sel, np.maximum(loc - 500, 0)], 0
            )
            win = cnt[sel, chosen].copy()
            cnt[sel, chosen] = -1
            output = np.column_stack([chosen, loc + 668, win - cnt.max(1)])
            output[~stop.any(1)] = [-1, -1, 0]
            np.testing.assert_array_equal(saved[r, j : j + len(x)], output)
            if j == 0:
                for ii in [0, 2, 8, 17]:
                    np.testing.assert_array_equal(output[ii], slow(sums[ii], 667, g, b))
            verified += len(x)
    assert verified == (n + 40) * 10
    return verified
