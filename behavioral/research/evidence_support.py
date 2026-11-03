"""Descriptive support of frozen class evidence, without a new choice decoder."""
import numpy as np


def time_average(evidence, elapsed_s, *, window_ms=1000.):
    """Average raw evidence seen before a native latency, using actual tick bins.

    Latency is seconds from sensory onset. No future bin contributes. After
    offset, the integrated drive is divided by the whole observed interval,
    including the post-offset zero drive. Zero elapsed time returns zeros.
    """
    e = np.asarray(evidence, float)
    t = np.asarray(elapsed_s, float)
    if (e.ndim < 2 or e.shape[-2] != 30 or not np.isfinite(e).all() or (e < 0).any()
            or not np.isfinite(t).all() or (t < 0).any() or not np.isfinite(window_ms) or window_ms <= 0):
        raise ValueError('Finite nonnegative ordered evidence and elapsed times required')
    edges = np.rint(np.linspace(50., 50.+window_ms, 31)/.1)*.0001-.05
    duration = np.maximum(0., np.minimum(t[..., None], edges[1:])-edges[:-1])
    integral = np.sum(e*duration[..., None], axis=-2)
    return np.divide(integral, t[..., None], out=np.zeros_like(integral), where=t[..., None] > 0)


def support(evidence, target, weights, rows_by_image, *, window_ms=1000.):
    """Human-choice-weighted evidence support; unresolved native paths stay out
    of latency summaries and retain an explicit denominator.
    """
    e, w = np.asarray(evidence, float), np.asarray(weights, float)
    if e.ndim != 3 or w.shape != (len(e),) or len(rows_by_image) != len(e) or (w < 0).any() or not w.sum() > 0:
        raise ValueError('Aligned images and positive human response mass required')
    k = e.shape[-1]
    if not 0 <= target < k:
        raise ValueError('Target class index differs')
    w = w/w.sum()
    full = time_average(e, np.full(len(e), window_ms/1000), window_ms=window_ms)
    competitors = np.max(np.delete(full, target, axis=1), axis=1)
    positive = np.any(e[:, :, target] > 0., axis=1)
    leader = full[:, target] > competitors
    tied_leader = (full[:, target] == competitors) & (full[:, target] > 0)
    prefix_sums = dict(weight=0., positive=0., leader=0., target=0., strongest_other=0.)
    choices, unresolved = 0., 0.
    for i, rows in enumerate(rows_by_image):
        if len(rows) != 3 or {r['repeat'] for r in rows} != {0, 1, 2}:
            raise ValueError('Actual R3 rows required for each image')
        for row in rows:
            mass = float(w[i]/3)
            if row['choice'] < 0:
                unresolved += mass
                continue
            choices += mass*float(row['choice'] == target)
            latency = float(row['L_s'])
            if not np.isfinite(latency) or latency < 0:
                raise ValueError('Unique native choice lacks a valid latency')
            before = time_average(e[i], latency, window_ms=window_ms)
            other = float(np.max(np.delete(before, target)))
            prefix_sums['weight'] += mass
            prefix_sums['positive'] += mass*float(before[target] > 0.)
            prefix_sums['leader'] += mass*float(before[target] > other)
            prefix_sums['target'] += mass*float(before[target])
            prefix_sums['strongest_other'] += mass*other
    denominator = prefix_sums['weight']
    return dict(images=len(e), positive_human_mass_images=int(np.count_nonzero(w)),
                full_window_target_positive_fraction=float(w@positive),
                full_window_target_unique_leader_fraction=float(w@leader),
                full_window_target_tied_leader_fraction=float(w@tied_leader),
                full_window_target_mean=float(w@full[:, target]),
                full_window_strongest_other_mean=float(w@competitors),
                human_response_conditioned_native_target_frequency=float(choices),
                human_response_conditioned_native_unresolved_fraction=float(unresolved),
                unique_native_mass_for_prefix=float(denominator),
                before_native_decision={n: float(prefix_sums[n]/denominator) if denominator > 0 else None
                                        for n in ('positive', 'leader', 'target', 'strongest_other')},
                latency_reference='Native neural seconds from sensory onset; not human DT or RT',
                averaging='Weights are ownTRAIN human choices of this target, not new Wang inputs')
