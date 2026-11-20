"""Select physical Conv3 pools for unit-weight, zero-bias Softmax choice fits.

The optimized quantity is human-choice cross entropy, with temperature exactly
one. Every selected physical neuron contributes one first event, without pool
normalization. All additions, eligible removals, and one-for-one swaps are
evaluated exactly at each local search endpoint. The combinatorial global
optimum is not asserted.
"""
import os
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import time
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

TOL = 1e-10
MAX_TOTAL = 4096
EXP_ADD = np.expm1(1.)
EXP_REMOVE = np.expm1(-1.)


def prepare(binary, target):
    n, k = target.shape
    np.testing.assert_allclose(target.sum(1), 1., rtol=0, atol=1e-12)
    mean = target.T @ binary / target.sum(0)[:, None]
    varied = (binary.sum(0) > 0) & (binary.sum(0) < n)
    ids, features, margins = [], [], []
    for c in range(k):
        margin = mean[c]-np.delete(mean, c, axis=0).max(0)
        keep = np.flatnonzero(varied & (margin > 1e-12))
        ids.append(keep)
        features.append(np.ascontiguousarray(binary[:, keep].T, dtype=np.float64))
        margins.append(margin[keep])
    return dict(ids=ids, x=features, margins=margins, conditional_means=mean,
                target=np.asarray(target, float), n=n, k=k, scanned=binary.shape[1])


def cross_entropy(score, target):
    return float(np.mean(logsumexp(score, axis=1)-(score*target).sum(1)))


def state(p, supports):
    score = np.column_stack([p["x"][c][sorted(v)].sum(0, dtype=np.int64)
                             if v else np.zeros(p["n"], dtype=np.int64)
                             for c, v in enumerate(supports)])
    return dict(score=score, probability=softmax(score, axis=1),
                loss=cross_entropy(score, p["target"]), supports=[set(v) for v in supports])


def marginal_deltas(p, st):
    # If a binary feature adds one to option c, the log-normalizer changes
    # by log(1 + p_c*(exp(1)-1)); a removal uses exp(-1)-1 instead.
    additions, removals = [], []
    for c, x in enumerate(p["x"]):
        pc, hc = st["probability"][:, c], p["target"][:, c]
        additions.append((x @ (np.log1p(EXP_ADD*pc)-hc))/p["n"])
        removals.append((x @ (np.log1p(EXP_REMOVE*pc)+hc))/p["n"])
    return additions, removals


def best_single(p, st, deltas=None):
    additions, removals = marginal_deltas(p, st) if deltas is None else deltas
    best = None
    total = sum(map(len, st["supports"]))
    for c in range(p["k"]):
        mask = np.zeros(len(p["ids"][c]), dtype=bool)
        mask[list(st["supports"][c])] = True
        if total < MAX_TOTAL:
            changes = additions[c].copy()
            changes[mask] = np.inf
            j = int(np.argmin(changes))
            move = (float(changes[j]), "add", c, j)
            if best is None or move[0] < best[0]:
                best = move
        if len(st["supports"][c]) > 1:
            changes = removals[c].copy()
            changes[~mask] = np.inf
            j = int(np.argmin(changes))
            move = (float(changes[j]), "remove", c, j)
            if best is None or move[0] <= best[0]:
                best = move
    return best


def best_swap(p, st, deltas=None):
    """Batch exact costs for every selected removal and unselected addition.

    Changes to the addition cost after removal are nonzero only on rows where
    the removed neuron fired. Matrix products evaluate every eligible pair,
    including swaps between response options. At least one neuron remains in
    every option pool.
    """
    additions, removals = marginal_deltas(p, st) if deltas is None else deltas
    masks = []
    for c in range(p["k"]):
        mask = np.zeros(len(p["ids"][c]), dtype=bool)
        mask[list(st["supports"][c])] = True
        masks.append(mask)
    probability = st["probability"]
    best = None
    for rc in range(p["k"]):
        selected = np.array(sorted(st["supports"][rc]), dtype=int)
        if not len(selected):
            continue
        removed_patterns = p["x"][rc][selected].T
        denominator = 1+EXP_REMOVE*probability[:, rc]
        for ac in range(p["k"]):
            if len(selected) == 1 and ac != rc:
                continue
            pc = probability[:, ac]
            after_remove = pc/denominator
            if ac == rc:
                after_remove = after_remove*np.exp(-1.)
            correction = np.log1p(EXP_ADD*after_remove)-np.log1p(EXP_ADD*pc)
            changes = p["x"][ac] @ (correction[:, None]*removed_patterns)
            changes /= p["n"]
            changes += additions[ac][:, None]
            changes += removals[rc][selected][None, :]
            changes[masks[ac], :] = np.inf
            flat = int(np.argmin(changes))
            add, rindex = np.unravel_index(flat, changes.shape)
            move = (float(changes[add, rindex]), rc, int(selected[rindex]), ac, int(add))
            if best is None or move[0] < best[0]:
                best = move
    return best


def optimize(p, initial, name, notify=None):
    st = state(p, initial)
    trace = [dict(action="initial", cross_entropy=st["loss"], counts=list(map(len, st["supports"])))]
    started, last_update = time.monotonic(), 0.
    for step in range(20000):
        deltas = marginal_deltas(p, st)
        move = best_single(p, st, deltas)
        support = [set(v) for v in st["supports"]]
        if move is not None and move[0] < -TOL:
            delta, action, c, j = move
            if action == "add":
                support[c].add(j)
            else:
                support[c].remove(j)
            detail = dict(action=action, option=c, neuron_id_0=int(p["ids"][c][j]))
        else:
            swap = best_swap(p, st, deltas)
            if swap is None or swap[0] >= -TOL:
                audit = dict(best_add_remove_loss_delta=None if move is None else move[0],
                             best_swap_loss_delta=None if swap is None else swap[0],
                             no_improving_single_add_remove_or_swap=True,
                             total_size_cap_reached=sum(map(len, st["supports"])) >= MAX_TOTAL,
                             tolerance=TOL)
                break
            delta, rc, remove, ac, add = swap
            support[rc].remove(remove)
            support[ac].add(add)
            detail = dict(action="swap", removed_option=rc,
                          removed_neuron_id_0=int(p["ids"][rc][remove]), option=ac,
                          neuron_id_0=int(p["ids"][ac][add]))
        updated = state(p, support)
        assert abs(updated["loss"]-st["loss"]-delta) < 2e-11
        assert updated["loss"] < st["loss"]-TOL
        st = updated
        trace.append(dict(**detail, cross_entropy=st["loss"], counts=list(map(len, st["supports"]))))
        if notify is not None and time.monotonic()-last_update > 15:
            notify(dict(start=name, step=step+1, cross_entropy=st["loss"],
                        counts=list(map(len, st["supports"])), elapsed_s=time.monotonic()-started))
            last_update = time.monotonic()
    else:
        raise RuntimeError("Pure Softmax search exceeded its step limit before convergence")
    assert all(st["supports"])
    return dict(name=name, cross_entropy=st["loss"],
                supports=[sorted(v) for v in st["supports"]], trace=trace, audit=audit,
                elapsed_s=time.monotonic()-started)


def starts(p, weighted_groups, pearson_groups):
    uniform = dict(probability=np.full((p["n"], p["k"]), 1/p["k"]))
    gradient = marginal_deltas(p, uniform)[0]
    ranking = [np.lexsort((ids, values)) for ids, values in zip(p["ids"], gradient)]
    seeds = []
    for count in (1, 4, 16, 64):
        seeds.append((f"uniform_gradient_top_{count}", [set(v[:count].tolist()) for v in ranking]))
    for name, groups in (("previous_weighted_eligible_support", weighted_groups),
                         ("previous_Pearson_pure_support", pearson_groups)):
        support = []
        for c, group in enumerate(groups):
            where = {int(v): i for i, v in enumerate(p["ids"][c])}
            selected = {where[int(v)] for v in group["neuron_ids_0"] if int(v) in where}
            support.append(selected or {int(ranking[c][0])})
        seeds.append((name, support))
    for seed in (20261120, 20261121, 20261122):
        rng = np.random.default_rng(seed)
        seeds.append((f"random_top512_{seed}",
                      [set(rng.choice(v[:512], size=min(12, len(v)), replace=False).tolist()) for v in ranking]))
    return seeds


def weighted_same_support(binary, target, neuron_groups):
    """Unpenalized nonnegative Softmax refit, no intercept, initialized at pure.

    This secondary control uses the new pure supports. Its unregularized
    cross-entropy cannot exceed the feasible all-one starting solution.
    """
    n, k = target.shape
    x = [np.ascontiguousarray(binary[:, ids], dtype=float) for ids in neuron_groups]
    offsets = np.cumsum([0]+[len(ids) for ids in neuron_groups])

    def objective(value):
        score = np.column_stack([matrix @ value[offsets[c]:offsets[c+1]]
                                 for c, matrix in enumerate(x)])
        difference = softmax(score, axis=1)-target
        gradient = np.concatenate([matrix.T @ difference[:, c]/n for c, matrix in enumerate(x)])
        return cross_entropy(score, target), gradient

    initial = np.ones(int(offsets[-1]))
    fitted = minimize(objective, initial, jac=True, method="L-BFGS-B",
                      bounds=[(0., None)]*len(initial),
                      options=dict(ftol=1e-14, gtol=1e-9, maxiter=10000, maxls=50, maxcor=30))
    loss, gradient = objective(fitted.x)
    projected = np.where(fitted.x > 1e-8, np.abs(gradient), np.maximum(-gradient, 0.))
    if projected.max(initial=0) > 1e-7:
        raise RuntimeError(f"Same-support weighted fit failed KKT: {projected.max()}")
    assert loss <= objective(initial)[0]+1e-10
    weights = [fitted.x[offsets[c]:offsets[c+1]].copy() for c in range(k)]
    score = np.column_stack([matrix @ w for matrix, w in zip(x, weights)])
    return dict(weights=weights, score=score, cross_entropy=loss,
                KKT_residual=float(projected.max(initial=0)), iterations=int(fitted.nit))


def verify_exact_deltas():
    rng = np.random.default_rng(202611204)
    n, k = 13, 3
    binary = rng.integers(0, 2, (n, 12)).astype(float)
    raw = rng.random((n, k))
    raw[0] = [1., 0., 0.]
    target = raw/raw.sum(1, keepdims=True)
    ids = [np.arange(0, 6), np.arange(3, 9), np.arange(6, 12)]
    p = dict(x=[np.ascontiguousarray(binary[:, v].T) for v in ids], ids=ids,
             n=n, k=k, target=target)
    supports = [{0, 1}, {1, 2}, {0, 2}]
    st = state(p, supports)
    additions, removals = marginal_deltas(p, st)
    for c in range(k):
        for j in range(len(ids[c])):
            for sign, changes in ((1, additions[c]), (-1, removals[c])):
                score = st["score"].copy()
                score[:, c] += sign*p["x"][c][j].astype(np.int64)
                actual = cross_entropy(score, target)-st["loss"]
                assert abs(actual-changes[j]) < 2e-12
    swap = best_swap(p, st, (additions, removals))
    brute = np.inf
    for rc in range(k):
        for remove in supports[rc]:
            for ac in range(k):
                for add in set(range(len(ids[ac])))-supports[ac]:
                    score = st["score"].copy()
                    score[:, rc] -= p["x"][rc][remove].astype(np.int64)
                    score[:, ac] += p["x"][ac][add].astype(np.int64)
                    brute = min(brute, cross_entropy(score, target)-st["loss"])
    assert abs(swap[0]-brute) < 2e-12
    fitted = weighted_same_support(binary, target, [ids[c][sorted(v)] for c, v in enumerate(supports)])
    return dict(status="passed", exact_add_remove_vs_direct_cross_entropy=True,
                exhaustive_cross_option_swap_vs_direct_cross_entropy=True,
                zero_target_probabilities_supported=True,
                nonnegative_zero_bias_refit_KKT=fitted["KKT_residual"])
