"""Select fixed Conv3 neuron memberships and compile first spikes to Wang Hz."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp


GEOMETRY = (400, 15, 15)
NEURONS = 90_000
BINS = 30
PRIOR_SIZE = 3_600
START_SIZES = (16, 32, 64)
SHORTLIST_SIZE = 128
MIN_POOL_SIZE = 8
MAX_SENSITIVITY = 20.
MAX_RATE_HZ = 10_000.
LOSS_TOLERANCE = 1e-12


@dataclass(frozen=True)
class PoolCandidate:
    pools: tuple[tuple[int, ...], ...]
    visual_starts: tuple[int, ...]
    human_starts: tuple[int, ...]
    proxy_loss: float | None
    proxy_sensitivity: float | None


@dataclass(frozen=True)
class PoolCalibration:
    mean_counts: tuple[float, ...]
    reference_total_hz: float
    normalized_factors: tuple[float, ...]
    raw_factor: float


def coordinate(neuron_id):
    """Return the zero-based channel, row and column of a flat neuron ID."""
    return tuple(int(value) for value in np.unravel_index(neuron_id, GEOMETRY))


def _first_bin_matrix(first_bin):
    first_bin = np.asarray(first_bin)
    if first_bin.ndim != 2 or first_bin.shape[1] != NEURONS or first_bin.dtype != np.uint8:
        raise ValueError("Expected uint8 first bins with 90,000 spatial neurons per image")
    return first_bin


def _members(pool):
    ids = np.asarray(pool)
    if (ids.ndim != 1 or not len(ids) or not np.issubdtype(ids.dtype, np.integer)
            or np.any((ids < 0) | (ids >= NEURONS)) or len(set(ids)) != len(ids)):
        raise ValueError("Expected unique flat physical neuron IDs in each pool")
    return ids.astype(np.intp, copy=False)


def _training_cells(labels, noise, train, n_images, classes):
    train, labels, noise = np.asarray(train), np.asarray(labels), np.asarray(noise)
    if (train.ndim != 1 or not len(train) or not np.issubdtype(train.dtype, np.integer)
            or len(np.unique(train)) != len(train) or np.any((train < 0) | (train >= n_images))
            or labels.shape != (n_images,) or noise.shape != (n_images,)):
        raise ValueError("Expected aligned image labels/noise and distinct training indices")
    train_labels, train_noise = labels[train], noise[train]
    if (not np.array_equal(np.unique(train_labels), np.arange(classes))
            or not np.isfinite(train_noise).all()):
        raise ValueError("Training rows must cover each class and have finite noise levels")
    levels = np.unique(train_noise)
    cells = [tuple(np.flatnonzero((train_labels == label) & (train_noise == level)) for level in levels)
             for label in range(classes)]
    weights = np.empty(len(train), dtype=float)
    for class_cells in cells:
        for cell in class_cells:
            if not len(cell):
                raise ValueError("Training rows must cover each class-by-noise cell")
            weights[cell] = 1. / (classes * len(levels) * len(cell))
    return train, cells, weights


def _shortlists(first_bin, train, cells, prior_pools, *, limit=SHORTLIST_SIZE):
    ids = np.unique(np.concatenate(prior_pools))
    active = first_bin[np.ix_(train, ids)]
    if (active > BINS).any():
        raise ValueError("First bins must be 0 for silence or 1–30 for a spike")
    active = active > 0
    # A true first spike per image divided by a common 30-bin window gives rate.
    # The common factor cancels in the eligibility and ranking comparisons.
    means = np.array([[active[cell].mean(axis=0) for cell in class_cells]
                      for class_cells in cells]).mean(axis=1)
    shortlisted = []
    for label, prior in enumerate(prior_pools):
        prior_indices = np.searchsorted(ids, prior)
        own = means[label, prior_indices]
        competitor = np.delete(means[:, prior_indices], label, axis=0).max(axis=0)
        margin = own - competitor
        order = np.lexsort((prior, -own, -margin))
        selected = prior[order[margin[order] > 0][:limit]]
        if len(selected) < MIN_POOL_SIZE:
            raise ValueError(f"Class {label} has only {len(selected)} selective training neurons")
        shortlisted.append(tuple(map(int, selected)))
    lookup = {int(neuron): index for index, neuron in enumerate(ids)}
    fire = {neuron: active[:, lookup[neuron]].astype(np.int16)
            for shortlist in shortlisted for neuron in shortlist}
    return shortlisted, fire


def _proxy(totals, weights, target):
    """Fit a common bounded inverse temperature for weighted choice cross-entropy."""
    features = totals / (weights @ totals)
    expected_target = np.sum(features * target, axis=1)

    def derivative(beta):
        logits = beta * features
        relative = np.exp(logits - logits.max(axis=1, keepdims=True))
        expected_model = (relative * features).sum(axis=1) / relative.sum(axis=1)
        return weights @ (expected_model - expected_target)

    if weights @ (features.mean(axis=1) - expected_target) >= 0:
        beta = 0.
    elif derivative(MAX_SENSITIVITY) <= 0:
        beta = MAX_SENSITIVITY
    else:
        beta = brentq(derivative, 0., MAX_SENSITIVITY, xtol=1e-7)
    loss = weights @ (logsumexp(beta * features, axis=1) - beta * expected_target)
    return float(loss), float(beta)


def scoring_device(device="auto"):
    """Resolve an optional CUDA device without making Torch a CPU dependency."""
    if device == "cpu":
        return device
    if device != "auto" and device != "cuda" and not device.startswith("cuda:"):
        raise ValueError("Expected auto, cpu, cuda or cuda:<device index>")
    try:
        import torch
    except (ImportError, OSError):
        if device == "auto":
            return "cpu"
        raise
    if not torch.cuda.is_available():
        if device == "auto":
            return "cpu"
        raise RuntimeError("CUDA was requested but is not available to Torch")
    return "cuda" if device == "auto" else device


class _BatchedProxy:
    """Optimize each proposed pool's choice loss concurrently in float64."""

    def __init__(self, weights, target, device):
        import torch

        self.torch = torch
        self.device = device
        self.weights = self._tensor(weights)
        self.target = self._tensor(target)

    def _tensor(self, value):
        return self.torch.as_tensor(value, dtype=self.torch.float64, device=self.device)

    def __call__(self, totals):
        torch = self.torch
        totals = self._tensor(totals)
        features = totals / (totals * self.weights[None, :, None]).sum(dim=1, keepdim=True)
        target_feature = (features * self.target).sum(dim=2)

        def derivative(beta):
            logits = beta[:, None, None] * features
            probability = torch.softmax(logits, dim=2)
            return ((probability * features).sum(dim=2) - target_feature) @ self.weights

        lower = torch.zeros(len(totals), dtype=torch.float64, device=self.device)
        upper = torch.full_like(lower, MAX_SENSITIVITY)
        left_edge = ((features.mean(dim=2) - target_feature) @ self.weights) >= 0
        right_edge = derivative(upper) <= 0
        # The derivative is monotone. This interval is narrower than the
        # scalar solver's 1e-7 tolerance after 29 bisections.
        for _ in range(29):
            mid = (lower + upper) / 2
            positive = derivative(mid) > 0
            lower = torch.where(positive, lower, mid)
            upper = torch.where(positive, mid, upper)
        beta = torch.where(left_edge, 0., torch.where(right_edge, MAX_SENSITIVITY, (lower + upper) / 2))
        loss = (torch.logsumexp(beta[:, None, None] * features, dim=2)
                - beta[:, None] * target_feature) @ self.weights
        return torch.stack((loss, beta), dim=1).cpu().numpy()


def _initial_totals(pools, fire):
    return np.column_stack([sum(fire[neuron] for neuron in pool) for pool in pools])


def _update_counts(column, fire, added, removed):
    if added >= 0:
        column += fire[added]
    if removed >= 0:
        column -= fire[removed]


def _move_key(move):
    score, added, removed = move
    return score[0], added, removed


def _shortlist_moves(moves, exact):
    ranked = sorted(moves, key=_move_key)
    if exact is not None and len(ranked) > 8:
        cutoff = ranked[7][0][0]
        if ranked[8][0][0] - cutoff <= LOSS_TOLERANCE:
            ranked = sorted(
                (exact(added, removed) if abs(score[0] - cutoff) <= LOSS_TOLERANCE
                 else (score, added, removed) for score, added, removed in ranked),
                key=_move_key,
            )
    return ranked[:8]


def _loss_gradient(totals, weights, target, beta):
    means = weights @ totals
    features = totals / means
    # At the uniform optimum there is no local gradient at beta=0. Probe
    # directions at beta=1, then re-fit the true bounded proxy for each move.
    beta = beta or 1.
    logits = beta * features
    probability = np.exp(logits - logsumexp(logits, axis=1, keepdims=True))
    error = (probability - target) * weights[:, None]
    return beta * (error - weights[:, None] * (error * features).sum(axis=0)) / means


def _move_gradient(gradient, neurons, activity):
    return dict(zip(neurons, np.einsum("i,ij->j", gradient, activity), strict=True))


def _improve(start, shortlist, fire, weights, target, batch_proxy=None, *, activity=None):
    pools = [set(pool) for pool in start]
    totals = _initial_totals(start, fire)
    score = _proxy(totals, weights, target)

    for _ in range(2):
        for label, members in enumerate(pools):
            def exact(added, removed):
                proposal = totals.copy()
                _update_counts(proposal[:, label], fire, added, removed)
                return _proxy(proposal, weights, target), added, removed

            def evaluate(pairs):
                if batch_proxy is None or not pairs:
                    return [exact(*pair) for pair in pairs]
                proposals = np.broadcast_to(totals, (len(pairs), *totals.shape)).copy()
                for proposal, (added, removed) in zip(proposals, pairs, strict=True):
                    _update_counts(proposal[:, label], fire, added, removed)
                return [(tuple(result.tolist()), *pair)
                        for result, pair in zip(batch_proxy(proposals), pairs, strict=True)]

            available = [neuron for neuron in shortlist[label] if neuron not in members]
            included = sorted(members)
            if activity is not None:
                gradient = _loss_gradient(totals, weights, target, score[1])[:, label]
                estimated = _move_gradient(gradient, shortlist[label], activity[label])
                # Every eligible neuron is scored before limiting exact local
                # evaluations. This avoids a Cartesian search over large pools.
                available = sorted(available, key=lambda n: (estimated[n], n))[:8]
                included = sorted(included, key=lambda n: (-estimated[n], n))[:8]
            add_pairs = [(neuron, -1) for neuron in available]
            remove_pairs = [(-1, neuron) for neuron in included]
            singles = evaluate(add_pairs + remove_pairs)
            additions, removals = singles[:len(add_pairs)], singles[len(add_pairs):]
            refine = exact if batch_proxy is not None else None
            top_additions = _shortlist_moves(additions, refine)
            top_removals = _shortlist_moves(removals, refine)
            moves = additions.copy()
            if len(members) > MIN_POOL_SIZE:
                moves.extend(removals)
            moves.extend(evaluate([(added, removed) for _, added, _ in top_additions
                                   for _, _, removed in top_removals]))
            if not moves:
                continue
            if batch_proxy is not None:
                best_loss = min(move[0][0] for move in moves)
                # Refit finalists with the scalar solver to make nearly tied
                # choices and saved coefficients agree across devices.
                moves = [exact(added, removed) for result, added, removed in moves
                         if result[0] <= best_loss + LOSS_TOLERANCE]
            proposal, added, removed = min(moves, key=_move_key)
            if proposal[0] >= score[0] - LOSS_TOLERANCE:
                continue
            _update_counts(totals[:, label], fire, added, removed)
            if added >= 0:
                members.add(added)
            if removed >= 0:
                members.remove(removed)
            score = proposal
    return tuple(tuple(sorted(pool)) for pool in pools), score


def _selection_inputs(first_bin, labels, noise, train, prior_pools):
    first_bin = _first_bin_matrix(first_bin)
    prior_pools = tuple(_members(pool) for pool in prior_pools)
    classes = len(prior_pools)
    if classes not in (3, 4) or any(len(pool) != PRIOR_SIZE for pool in prior_pools):
        raise ValueError("Expected the existing 3,600-neuron prior pool for every class")
    train, cells, weights = _training_cells(labels, noise, train, len(first_bin), classes)
    return first_bin, prior_pools, train, cells, weights


def _training_choices(human_choice, train, images, classes):
    choices = np.asarray(human_choice)
    if choices.shape != (images, classes):
        raise ValueError("Expected per-image human choice proportions in class order")
    target = np.asarray(choices[train], dtype=float)
    if (not np.isfinite(target).all() or (target < 0).any()
            or not np.allclose(target.sum(axis=1), 1., rtol=0., atol=1e-9)):
        raise ValueError("Training human choices must be complete probability vectors")
    return target


def _top_pools(shortlist, size):
    return tuple(tuple(sorted(pool[:size])) for pool in shortlist)


def build_pool_candidates(first_bin, labels, noise, train, prior_pools, human_choice, *, device="auto"):
    """Return the original bounded visual starts and supervised proposals."""
    first_bin, prior_pools, train, cells, weights = _selection_inputs(first_bin, labels, noise, train, prior_pools)
    target = _training_choices(human_choice, train, len(first_bin), len(prior_pools))
    shortlist, fire = _shortlists(first_bin, train, cells, prior_pools)
    device = scoring_device(device)
    batch_proxy = None if device == "cpu" else _BatchedProxy(weights, target, device)

    candidates = {}
    for size in START_SIZES:
        start = _top_pools(shortlist, size)
        if start not in candidates:
            candidates[start] = ([], [], _proxy(_initial_totals(start, fire), weights, target))
        candidates[start][0].append(size)
        human, score = _improve(start, shortlist, fire, weights, target, batch_proxy)
        if human not in candidates:
            candidates[human] = ([], [], score)
        candidates[human][1].append(size)
    return [PoolCandidate(pools, tuple(visual), tuple(human), *score)
            for pools, (visual, human, score) in candidates.items()]


def visual_pool_candidates(first_bin, labels, noise, train, prior_pools):
    """Select the bounded visual-only starts from spikes and true labels."""
    first_bin, prior_pools, train, cells, _ = _selection_inputs(first_bin, labels, noise, train, prior_pools)
    shortlist, _ = _shortlists(first_bin, train, cells, prior_pools)
    grouped = {}
    for size in START_SIZES:
        grouped.setdefault(_top_pools(shortlist, size), []).append(size)
    return [PoolCandidate(pool, tuple(sizes), (), None, None) for pool, sizes in grouped.items()]


def expanded_sizes(first_bin, labels, noise, train, prior_pools):
    """Return all doubling targets, ending at the first that covers the largest eligible pool."""
    first_bin, prior_pools, train, cells, _ = _selection_inputs(first_bin, labels, noise, train, prior_pools)
    shortlist, _ = _shortlists(first_bin, train, cells, prior_pools, limit=None)
    largest = max(map(len, shortlist))
    return tuple(1 << power for power in range(4, max(4, (largest - 1).bit_length()) + 1))


def _canonical_pools(candidate):
    if isinstance(candidate, PoolCandidate):
        return candidate.pools
    return tuple(tuple(sorted(map(int, pool))) for pool in candidate)


def _warm_pools(ranking, incumbent, size):
    result = []
    for ranked, old in zip(ranking, incumbent, strict=True):
        members = set(old)
        preferred = sorted(ranked, key=lambda neuron: neuron not in members)
        result.append(tuple(sorted(preferred[:size])))
    return tuple(result)


def _blend_ranks(visual, guided, weight):
    combined = []
    for by_vision, by_choices in zip(visual, guided, strict=True):
        human_order = {neuron: index for index, neuron in enumerate(by_choices)}
        ranking = sorted(enumerate(by_vision), key=lambda pair: (pair[0] + weight * human_order[pair[1]], pair[0]))
        combined.append(tuple(neuron for _, neuron in ranking))
    return tuple(combined)


def expanded_pool_candidates(first_bin, labels, noise, train, prior_pools, human_choice, *,
                             incumbent=None, size, device="auto", seen=()):
    """Propose up to six supervised expansions from the full eligible training pools."""
    if type(size) is not int or size < 16 or size & (size - 1):
        raise ValueError("Expanded pool size must be a power of two starting at 16")
    first_bin, prior_pools, train, cells, weights = _selection_inputs(first_bin, labels, noise, train, prior_pools)
    target = _training_choices(human_choice, train, len(first_bin), len(prior_pools))
    shortlist, fire = _shortlists(first_bin, train, cells, prior_pools, limit=None)
    activity = [np.column_stack([fire[neuron] for neuron in pool]) for pool in shortlist]
    start = _top_pools(shortlist, size)
    totals = _initial_totals(start, fire)
    gradient = _loss_gradient(totals, weights, target, _proxy(totals, weights, target)[1])
    guided = []
    for label, ranked in enumerate(shortlist):
        estimated = _move_gradient(gradient[:, label], ranked, activity[label])
        guided.append(tuple(sorted(ranked, key=estimated.__getitem__)))
    starts = [start, _top_pools(guided, size), _top_pools(_blend_ranks(shortlist, guided, 1), size),
              _top_pools(_blend_ranks(shortlist, guided, 3), size)]
    if incumbent is not None:
        incumbent = _canonical_pools(incumbent)
        if (len(incumbent) != len(shortlist)
                or any(len(old) < MIN_POOL_SIZE or not set(old).issubset(ranked)
                       for old, ranked in zip(incumbent, shortlist, strict=True))):
            raise ValueError("The incumbent must contain valid selective members in every class")
        starts.extend((_warm_pools(shortlist, incumbent, size), _warm_pools(guided, incumbent, size)))

    device = scoring_device(device)
    batch_proxy = None if device == "cpu" else _BatchedProxy(weights, target, device)
    seen = {_canonical_pools(previous) for previous in seen}
    proposals = []
    for start in dict.fromkeys(starts):
        membership, score = _improve(start, shortlist, fire, weights, target, batch_proxy, activity=activity)
        if membership not in seen:
            proposals.append(PoolCandidate(membership, (), (size,), *score))
            seen.add(membership)
    return sorted(proposals, key=lambda p: (p.proxy_loss, p.pools))


def spike_counts(first_bin, pools):
    """Count selected first events in the original bins, with silence at index 0."""
    first_bin = _first_bin_matrix(first_bin)
    pools = tuple(_members(pool) for pool in pools)
    if len(pools) not in (3, 4) or any(len(pool) > PRIOR_SIZE for pool in pools):
        raise ValueError("Expected three or four physical pools within the prior size")
    count = []
    offsets = np.arange(len(first_bin), dtype=np.int64)[:, None] * (BINS + 1)
    for pool in pools:
        bins = first_bin[:, pool]
        if (bins > BINS).any():
            raise ValueError("First bins must be 0 for silence or 1–30 for a spike")
        histogram = np.bincount((bins + offsets).ravel(), minlength=len(bins) * (BINS + 1))
        count.append(histogram.reshape(len(bins), BINS + 1)[:, 1:])
    return np.stack(count, axis=2).astype(np.uint16)


def _validated_counts(counts):
    counts = np.asarray(counts)
    if (counts.ndim != 3 or counts.shape[1] != BINS or counts.shape[2] not in (3, 4)
            or not np.issubdtype(counts.dtype, np.integer) or (counts < 0).any()):
        raise ValueError("Expected nonnegative integer counts in image, bin, class order")
    return counts


def fit_pool_calibration(counts, reference_hz, labels, noise, train):
    """Match both input arms to the same balanced mean total drive on TRAIN."""
    counts = _validated_counts(counts)
    reference_hz = np.asarray(reference_hz)
    if reference_hz.shape != counts.shape:
        raise ValueError("Expected the reference input on identical image, bin and class axes")
    train, _, weights = _training_cells(labels, noise, train, len(counts), counts.shape[2])
    reference = reference_hz[train]
    if (not np.isfinite(reference).all() or (reference < 0).any() or (reference > MAX_RATE_HZ).any()):
        raise ValueError("Reference training schedules are outside the native Hz domain")
    mean_counts = weights @ counts[train].mean(axis=1)
    reference_mean = float(np.sum(weights @ reference.mean(axis=1)))
    if not reference_mean > 0 or (mean_counts <= 0).any():
        raise ValueError("Reference total and every pool's training count must be positive")
    factors = reference_mean / (counts.shape[2] * mean_counts)
    return PoolCalibration(tuple(mean_counts.tolist()), reference_mean, tuple(factors.tolist()),
                           reference_mean / float(mean_counts.sum()))


def apply_pool_calibration(counts, calibration, *, normalized):
    """Transform new counts without labels or re-estimating the training factors.

    The native caller checks the physical ceiling after selecting the phase's
    rows and applying its gain. This prevents held peaks affecting selection.
    """
    counts = _validated_counts(counts)
    factors = np.asarray(calibration.normalized_factors, dtype=float)
    if factors.shape != (counts.shape[2],):
        raise ValueError("Calibration must match the class dimension")
    factors = factors if normalized else calibration.raw_factor
    if not np.isfinite(factors).all() or np.any(factors <= 0):
        raise ValueError("Calibration factors must be finite and positive")
    rate = counts * factors
    if not np.isfinite(rate).all():
        raise ValueError("Calibrated schedules must be finite")
    return rate
