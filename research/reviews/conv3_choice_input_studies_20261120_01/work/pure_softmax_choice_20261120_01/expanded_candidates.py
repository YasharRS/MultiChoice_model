"""Keep human-choice selective neurons globally OR at any known noise level.

Noise is used only for candidate qualification on the requested fit images.
The resulting unit-weight option pools are fixed and require no noise argument
at inference. This family contains all original weighted reference supports.
"""
import numpy as np


def prepare(binary, target, noise):
    n, k = target.shape
    np.testing.assert_allclose(target.sum(1), 1., atol=1e-12, rtol=0)
    global_mean = target.T @ binary / target.sum(0)[:, None]
    means = [(-1, global_mean)]
    for level in np.unique(noise):
        use = noise == level
        mass = target[use].sum(0)
        assert (mass > 0).all()
        means.append((round(float(level)*100), target[use].T @ binary[use] / mass[:, None]))
    varied = (binary.sum(0) > 0) & (binary.sum(0) < n)
    ids, features, margins, qualifying_level = [], [], [], []
    for c in range(k):
        all_margin = np.stack([matrix[c]-np.delete(matrix, c, axis=0).max(0)
                               for _, matrix in means])
        best = all_margin.max(0)
        keep = np.flatnonzero(varied & (best > 1e-12))
        ids.append(keep)
        features.append(np.ascontiguousarray(binary[:, keep].T, dtype=float))
        margins.append(best[keep])
        qualifying_level.append(np.asarray([level for level, _ in means])[all_margin[:, keep].argmax(0)])
    return dict(ids=ids, x=features, margins=margins, qualifying_noise_percent=qualifying_level,
                conditional_means=global_mean, target=np.asarray(target, float), n=n, k=k,
                scanned=binary.shape[1])


def expanded_starts(p, weighted_groups, pearson_groups, strict_softmax_groups, standard_starts):
    # Broad uniform starts and three randomized starts are supplemented by
    # the converged stricter model and stochastic rounding of existing weights.
    seeds = [(name, support) for name, support in standard_starts(p, weighted_groups, pearson_groups)
             if name not in ("previous_weighted_eligible_support", "previous_Pearson_pure_support")]
    where = [{int(v): i for i, v in enumerate(ids)} for ids in p["ids"]]
    strict = [{where[c][int(v)] for v in group["neuron_ids_0"]}
              for c, group in enumerate(strict_softmax_groups)]
    seeds.append(("converged_strict_global_Softmax", strict))
    for seed in (3112026, 3112027, 3112028):
        rng = np.random.default_rng(seed)
        support = []
        for c, group in enumerate(weighted_groups):
            weights = np.asarray(group["weights"])
            ids = np.asarray(group["neuron_ids_0"])
            chosen = rng.random(len(ids)) < np.minimum(weights, 1.)
            if not chosen.any():
                chosen[int(np.argmax(weights))] = True
            support.append({where[c][int(v)] for v in ids[chosen]})
        seeds.append((f"rounded_weighted_reference_{seed}", support))
    return seeds
