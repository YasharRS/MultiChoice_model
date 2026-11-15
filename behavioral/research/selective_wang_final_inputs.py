"""Original-training visual selection and independent calibration for selective Wang."""

from collections import deque
from dataclasses import dataclass

import numpy as np

from . import selective_conv3_pools as pools
from .selective_wang_calibration import fit_bounded_calibration, schedule_with_gaussian


VISUAL_SIZES = (16, 32, 64, 128)
NOMINAL_POOL_HZ = 80.0
# Balanced coverage of the three input choices, with a separate matched zero-noise control.
INPUT_DESIGNS = (
    (.5, .8, 2.), (.5, 1., 4.), (.5, 1.2, 8.),
    (1., .8, 8.), (1., 1., 2.), (1., 1.2, 4.), (1., 1., 4.),
)


@dataclass(frozen=True)
class VisualRanks:
    margin: tuple[tuple[int, ...], ...]
    stable: tuple[tuple[int, ...], ...]


def visual_ranks(fired, exposure, labels, units, prior_pools):
    """Rank from exact visual-training first-spike counts, balanced across noise."""
    fired, exposure, labels, units = map(np.asarray, (fired, exposure, labels, units))
    classes = len(prior_pools)
    if (classes not in (3, 4) or fired.shape != (*exposure.shape, len(units))
            or exposure.ndim != 2 or labels.shape != (len(exposure),)
            or units.ndim != 1 or not np.array_equal(np.unique(labels), np.arange(classes))
            or not np.array_equal(np.unique(units), units) or (units < 0).any()
            or (units >= pools.NEURONS).any() or (fired < 0).any() or (exposure < 0).any()
            or np.any(fired > exposure[..., None])):
        raise ValueError("Invalid exact spatial Conv3 training counts or class provenance")
    observed = np.stack([fired[labels == k].sum(axis=0, dtype=np.int64) for k in range(classes)])
    trials = np.stack([exposure[labels == k].sum(axis=0, dtype=np.int64) for k in range(classes)])
    if (trials <= 0).any():
        raise ValueError("Each class and training noise must have observed images")
    mean = (observed / trials[..., None]).mean(axis=1)
    margin_order, stable_order = [], []
    for label, prior in enumerate(prior_pools):
        prior = np.asarray(prior)
        if (prior.ndim != 1 or not len(prior) or len(np.unique(prior)) != len(prior)
                or not np.isin(prior, units).all()):
            raise ValueError("Missing or duplicate prior-pool spatial neuron IDs")
        columns = np.searchsorted(units, prior)
        contenders = [k for k in range(classes) if k != label]
        own = mean[label, columns]
        margin = own - mean[contenders][:, columns].max(axis=0)
        eligible = np.flatnonzero(margin > 0)
        if not len(eligible):
            raise ValueError(f"Original visual training yielded no selective neuron for class {label}")
        bootstrap = []
        # Each row represents all augmented views of one physical object.
        for row, category in enumerate(labels):
            remaining = trials[category] - exposure[row]
            if (remaining <= 0).any():
                raise ValueError("Stable ranking needs at least two physical objects per class and noise")
            left_out = mean[:, columns].copy()
            left_out[category] = ((observed[category][:, columns] - fired[row][:, columns])
                                  / remaining[:, None]).mean(axis=0)
            bootstrap.append(left_out[label] - left_out[contenders].max(axis=0))
        stability = np.percentile(bootstrap, 10, axis=0)
        margin_index = np.lexsort((prior[eligible], -own[eligible], -margin[eligible]))
        stable_index = np.lexsort((prior[eligible], -own[eligible], -margin[eligible], -stability[eligible]))
        margin_order.append(tuple(map(int, prior[eligible[margin_index]])))
        stable_order.append(tuple(map(int, prior[eligible[stable_index]])))
    return VisualRanks(tuple(margin_order), tuple(stable_order))


def initial_memberships(ranks):
    """Return up to four predetermined spatial combinations."""
    result = {}
    for size in VISUAL_SIZES:
        membership = tuple(tuple(sorted(order[:size])) for order in ranks.margin)
        result.setdefault(membership, f"visual-{size}")
    return result


def _channel_diverse(order, size):
    queues = {}
    for neuron in order:
        queues.setdefault(neuron // 225, deque()).append(neuron)
    channels = deque(queues.values())
    chosen = []
    while len(chosen) < size:
        channel = channels.popleft()
        chosen.append(channel.popleft())
        if channel:
            channels.append(channel)
    return tuple(sorted(chosen))


def visual_refinements(ranks, finalists, previously_seen):
    """One stability and one channel diversity alternative for each of two finalists."""
    if len(finalists) > 2:
        raise ValueError("Only the top two initial visual supports can be refined")
    seen = set(previously_seen)
    result = {}
    for previous in finalists:
        sizes = [len(members) for members in previous]
        variants = {
            "visual-stability": tuple(tuple(sorted(order[:size])) for order, size in zip(ranks.stable, sizes, strict=True)),
            "visual-diversity": tuple(_channel_diverse(order, size) for order, size in zip(ranks.margin, sizes, strict=True)),
        }
        for kind, membership in variants.items():
            if membership not in seen:
                seen.add(membership)
                result[membership] = kind
    return result


def normalized_inputs(first_bin, membership, labels, noise, development_ids):
    """Calibrate independently of t11/W0 to a predeclared target in Hz."""
    counts = pools.spike_counts(first_bin, membership)
    nominal = np.full(counts.shape, NOMINAL_POOL_HZ, dtype=np.float64)
    calibration = fit_bounded_calibration(counts, nominal, labels, noise, development_ids, tuple(map(len, membership)))
    raw = pools.apply_pool_calibration(counts, calibration, normalized=False)
    balanced = pools.apply_pool_calibration(counts, calibration, normalized=True)
    return counts, calibration, raw, balanced


def rate_schedule(raw, balanced, design, seed, ids):
    strength, gain, sigma = design
    if not 0. < strength <= 1.:
        raise ValueError("A selective input needs nonzero pool-specific normalization")
    scope = np.zeros_like(raw)
    # The full array shape makes Gaussian draws stable across paired arms and image subsets.
    scope[ids] = (1. - strength) * raw[ids] + strength * balanced[ids]
    return schedule_with_gaussian(scope, gain, sigma, seed)


def expansion_sizes(ranks):
    largest = max(map(len, ranks.margin))
    return tuple(1 << power for power in range(4, max(4, (largest - 1).bit_length()) + 1))


def guided_memberships(first_bin, ranks, labels, noise, development_ids, human, size, incumbent, seen):
    """Allow every originally selective candidate and use noisy behavior to guide proposals."""
    k = len(ranks.margin)
    ids, _, weights = pools._training_cells(labels, noise, development_ids, len(first_bin), k)
    choices = pools._training_choices(human, ids, len(first_bin), k)
    ranking = ranks.margin
    selected_columns = sorted({neuron for order in ranking for neuron in order})
    firing = np.column_stack([first_bin[ids, neuron] != 0 for neuron in selected_columns])
    fire = dict(zip(selected_columns, firing.T, strict=True))
    activity = [np.column_stack([fire[neuron] for neuron in order]) for order in ranking]
    start = pools._top_pools(ranking, size)
    totals = pools._initial_totals(start, fire)
    gradient = pools._loss_gradient(totals, weights, choices, pools._proxy(totals, weights, choices)[1])
    guided = []
    for label, order in enumerate(ranking):
        influence = pools._move_gradient(gradient[:, label], order, activity[label])
        guided.append(tuple(sorted(order, key=influence.__getitem__)))
    starts = [start, pools._top_pools(guided, size)]
    starts.extend(pools._top_pools(pools._blend_ranks(ranking, guided, weight), size) for weight in (1, 3))
    if incumbent:
        starts.extend(pools._warm_pools(order, incumbent, size) for order in (ranking, guided))
    device = pools.scoring_device()
    batch = None if device == "cpu" else pools._BatchedProxy(weights, choices, device)
    proposals = {}
    for start in dict.fromkeys(starts):
        if any(len(members) < pools.MIN_POOL_SIZE for members in start):
            # Preserve a genuinely small eligible pool in this case.
            membership, score = start, pools._proxy(pools._initial_totals(start, fire), weights, choices)
        else:
            membership, score = pools._improve(start, ranking, fire, weights, choices, batch, activity=activity)
        if membership not in seen:
            proposals[membership] = score[0]
    return dict(sorted(proposals.items(), key=lambda item: (item[1], item[0])))
