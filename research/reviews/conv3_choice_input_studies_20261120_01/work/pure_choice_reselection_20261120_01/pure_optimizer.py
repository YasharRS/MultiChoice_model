"""Discrete unit-coefficient neuron pools maximizing global input Pearson r.

All physical neuron IDs are retained, including distinct neurons with identical
observed event patterns. No activity normalization, intercept, or fitted gain
enters the pure readout. Selection is local discrete optimization, not a proof
of the best subset among all possible combinations.
"""
import os
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import time
import numpy as np
from scipy.optimize import nnls

TOL = 1e-10
MAX_TOTAL = 4096


def correlation(x, y):
    a, b = np.asarray(x, float).ravel(), np.asarray(y, float).ravel()
    a, b = a-a.mean(), b-b.mean()
    denominator = np.sqrt((a@a)*(b@b))
    return float((a@b)/denominator) if denominator > 0 else float("-inf")


def prepare(binary, target):
    n, k = target.shape
    mean = target.T @ binary / target.sum(0)[:, None]
    varied = (binary.sum(0) > 0) & (binary.sum(0) < n)
    ids, features, totals, covariances, margins = [], [], [], [], []
    for c in range(k):
        margin = mean[c]-np.delete(mean, c, axis=0).max(0)
        keep = np.flatnonzero(varied & (margin > 1e-12))
        x = np.ascontiguousarray(binary[:, keep].T, dtype=np.float32)
        ids.append(keep)
        features.append(x)
        totals.append(x.sum(1, dtype=np.float64))
        covariances.append(np.einsum("ji,i->j", x, target[:, c]-1/k,
                                     dtype=np.float64, optimize=False))
        margins.append(margin[keep])
    return dict(ids=ids, x=features, t=totals, a=covariances, margins=margins,
                conditional_means=mean, n=n, k=k, m=n*k, target=target,
                y_norm2=float(np.square(target-1/k).sum()), scanned=binary.shape[1])


def r_from(p, a, s, q):
    variance = np.asarray(q)-np.square(s)/p["m"]
    return np.divide(a, np.sqrt(np.maximum(variance, 1e-300)*p["y_norm2"]),
                     out=np.full_like(np.asarray(variance, dtype=float), -np.inf),
                     where=variance > 1e-12)


def state(p, supports):
    counts = np.column_stack([p["x"][c][list(chosen)].sum(0, dtype=np.int64)
                              if chosen else np.zeros(p["n"], dtype=np.int64)
                              for c, chosen in enumerate(supports)])
    values = dict(counts=counts, supports=[set(v) for v in supports],
                  a=float(np.sum(counts*(p["target"]-1/p["k"]))),
                  s=float(counts.sum()), q=float(np.square(counts).sum()))
    values["r"] = float(r_from(p, values["a"], values["s"], values["q"]))
    return values


def dots(p, st):
    # Exact integer dot products in float32: every product and sum is below
    # MAX_TOTAL * n < 2**24 at the registered maximum ensemble size.
    assert MAX_TOTAL*p["n"] < 2**24
    output = [x @ st["counts"][:, c].astype(np.float32)
              for c, x in enumerate(p["x"])]
    assert all(np.array_equal(v, np.rint(v)) for v in output)
    return output


def best_single(p, st, dot=None):
    if dot is None:
        dot = dots(p, st)
    best = None
    total_size = sum(map(len, st["supports"]))
    for c in range(p["k"]):
        t, a = p["t"][c], p["a"][c]
        selected = np.zeros(len(t), dtype=bool)
        selected[list(st["supports"][c])] = True
        if total_size < MAX_TOTAL:
            candidate_r = r_from(p, st["a"]+a, st["s"]+t,
                                 st["q"]+2*dot[c]+t)
            candidate_r[selected] = -np.inf
            j = int(np.argmax(candidate_r))
            move = (float(candidate_r[j]), "add", c, j)
            if best is None or move[0] > best[0]+TOL:
                best = move
        if len(st["supports"][c]) > 1:
            candidate_r = r_from(p, st["a"]-a, st["s"]-t,
                                 st["q"]-2*dot[c]+t)
            candidate_r[~selected] = -np.inf
            j = int(np.argmax(candidate_r))
            move = (float(candidate_r[j]), "remove", c, j)
            if best is None or move[0] >= best[0]-TOL:
                best = move
    return best


def best_swap(p, st):
    """Scan every selected removal against every eligible unselected addition.

    A swap may change the response-option assignment, while retaining at least
    one selected neuron per response option. Cross-class and within-class swaps
    use the same global correlation objective.
    """
    base_dots = dots(p, st)
    selected = []
    for c in range(p["k"]):
        mask = np.zeros(len(p["ids"][c]), dtype=bool)
        mask[list(st["supports"][c])] = True
        selected.append(mask)
    best = None
    for remove_class in range(p["k"]):
        for remove in sorted(st["supports"][remove_class]):
            a0 = st["a"]-p["a"][remove_class][remove]
            s0 = st["s"]-p["t"][remove_class][remove]
            q0 = st["q"]-2*base_dots[remove_class][remove]+p["t"][remove_class][remove]
            changed = (p["x"][remove_class] @ p["x"][remove_class][remove]).astype(float)
            for add_class in range(p["k"]):
                if len(st["supports"][remove_class]) == 1 and add_class != remove_class:
                    continue
                dot = base_dots[add_class]
                if add_class == remove_class:
                    dot = dot-changed
                t, a = p["t"][add_class], p["a"][add_class]
                candidate_r = r_from(p, a0+a, s0+t, q0+2*dot+t)
                candidate_r[selected[add_class]] = -np.inf
                j = int(np.argmax(candidate_r))
                if best is None or candidate_r[j] > best[0]+TOL:
                    best = (float(candidate_r[j]), remove_class, remove, add_class, j)
    return best


def apply_single(p, st, move):
    predicted, action, c, j = move
    support = [set(v) for v in st["supports"]]
    if action == "add":
        support[c].add(j)
    else:
        support[c].remove(j)
    result = state(p, support)
    assert abs(result["r"]-predicted) < 2e-10
    return result


def optimize(p, initial, name, notify=None):
    st = state(p, initial)
    trace = [dict(action="initial", r=st["r"], counts=list(map(len, st["supports"])))]
    started = time.monotonic()
    last_update = 0.
    for step in range(20000):
        move = best_single(p, st)
        if move is not None and move[0] > st["r"]+TOL:
            st = apply_single(p, st, move)
            trace.append(dict(action=move[1], option=move[2],
                              neuron_id_0=int(p["ids"][move[2]][move[3]]),
                              r=st["r"], counts=list(map(len, st["supports"]))))
        else:
            swap = best_swap(p, st)
            if swap is None or swap[0] <= st["r"]+TOL:
                audit = dict(best_add_remove_r=None if move is None else move[0],
                             best_swap_r=None if swap is None else swap[0],
                             no_improving_single_add_remove_or_swap=True,
                             total_size_cap_reached=sum(map(len, st["supports"])) >= MAX_TOTAL,
                             tolerance=TOL)
                break
            _, rc, remove, ac, add = swap
            support = [set(v) for v in st["supports"]]
            support[rc].remove(remove)
            support[ac].add(add)
            st = state(p, support)
            assert abs(st["r"]-swap[0]) < 2e-10
            trace.append(dict(action="swap", removed_option=rc,
                              removed_neuron_id_0=int(p["ids"][rc][remove]), option=ac,
                              neuron_id_0=int(p["ids"][ac][add]), r=st["r"],
                              counts=list(map(len, st["supports"]))))
        if notify is not None and time.monotonic()-last_update > 15:
            notify(dict(start=name, step=step+1, r=st["r"],
                        counts=list(map(len, st["supports"])), elapsed_s=time.monotonic()-started))
            last_update = time.monotonic()
    else:
        raise RuntimeError("Discrete search exceeded its step limit without convergence")
    assert all(st["supports"])
    assert all(trace[i+1]["r"] > trace[i]["r"]+TOL for i in range(len(trace)-1))
    assert abs(correlation(st["counts"], p["target"])-st["r"]) < 2e-12
    return dict(name=name, r=st["r"], supports=[sorted(v) for v in st["supports"]],
                counts=st["counts"], trace=trace, audit=audit,
                elapsed_s=time.monotonic()-started)


def starts(p, previous_groups):
    rankings = []
    for c in range(p["k"]):
        single = r_from(p, p["a"][c], p["t"][c], p["t"][c])
        rankings.append(np.lexsort((p["ids"][c], -single)))
    output = []
    for count in (1, 4, 16, 64):
        output.append((f"top_singletons_{count}", [set(v[:count].tolist()) for v in rankings]))
    previous = []
    for c, group in enumerate(previous_groups):
        where = {int(v): i for i, v in enumerate(p["ids"][c])}
        keep = {where[v] for v in group["neuron_ids_0"] if v in where}
        previous.append(keep or {int(rankings[c][0])})
    output.append(("previous_weighted_support_eligible_part", previous))
    for seed in (20261120, 20261121, 20261122):
        rng = np.random.default_rng(seed)
        output.append((f"random_top512_{seed}",
                       [set(rng.choice(v[:512], size=min(16, len(v)), replace=False).tolist())
                        for v in rankings]))
    return output


def refit_weights_same_objective(binary, target, neuron_groups):
    """NNLS projection of centered inputs maximizes nonnegative Pearson r.

    Centering is solely part of the statistic/objective. Runtime scores remain
    Xw with w>=0 and an exactly zero intercept. Scale is unidentifiable under
    Pearson; NNLS fixes one representative. No human-independent inference
    baseline is subtracted from the actual generated input.
    """
    n, k = target.shape
    offsets = np.cumsum([0]+[len(v) for v in neuron_groups])
    design = np.zeros((n*k, int(offsets[-1])), dtype=float)
    for c, ids in enumerate(neuron_groups):
        design[c::k, offsets[c]:offsets[c+1]] = binary[:, ids]
    centered = design-design.mean(0)
    y = (target-1/k).ravel()
    weights, residual_norm = nnls(centered, y, maxiter=max(1000, 20*len(centered.T)))
    score = (design@weights).reshape(n, k)
    gradient = centered.T@(centered@weights-y)
    projected = np.where(weights > 1e-10, np.abs(gradient), np.maximum(-gradient, 0.))
    assert projected.max(initial=0) < 2e-6
    pure = design.sum(1).reshape(n, k)
    assert correlation(score, target) >= correlation(pure, target)-1e-9
    return dict(weights=[weights[offsets[c]:offsets[c+1]] for c in range(k)],
                scores=score, r=correlation(score, target),
                KKT_residual=float(projected.max(initial=0)), residual_norm=float(residual_norm))


def verify_moments():
    rng = np.random.default_rng(82261120)
    binary = rng.integers(0, 2, size=(17, 13)).astype(bool)
    raw = rng.random((17, 3))
    target = raw/raw.sum(1, keepdims=True)
    p = prepare(binary, target)
    assert all(len(v) for v in p["ids"])
    supports = [set(range(min(2, len(v)))) for v in p["ids"]]
    st = state(p, supports)
    dot = dots(p, st)
    for c in range(p["k"]):
        for j in range(len(p["ids"][c])):
            a, t = p["a"][c][j], p["t"][c][j]
            z = p["x"][c][j]
            for sign in (-1, 1):
                direct = st["counts"].copy()
                direct[:, c] += sign*z.astype(np.int64)
                predicted = r_from(p, st["a"]+sign*a, st["s"]+sign*t,
                                   st["q"]+2*sign*dot[c][j]+t)
                assert abs(float(predicted)-correlation(direct, target)) < 2e-12
    best = best_swap(p, st)
    brute = -np.inf
    for rc in range(p["k"]):
        for remove in supports[rc]:
            for ac in range(p["k"]):
                if len(supports[rc]) == 1 and rc != ac:
                    continue
                for add in set(range(len(p["ids"][ac])))-supports[ac]:
                    trial = st["counts"].copy()
                    trial[:, rc] -= p["x"][rc][remove].astype(np.int64)
                    trial[:, ac] += p["x"][ac][add].astype(np.int64)
                    brute = max(brute, correlation(trial, target))
    assert abs(best[0]-brute) < 2e-12
    ids = [p["ids"][c][sorted(s)] for c, s in enumerate(supports)]
    fitted = refit_weights_same_objective(binary, target, ids)
    return dict(status="passed", exact_add_remove_moments=True,
                exhaustive_small_cross_option_swap_parity=True,
                nonnegative_same_objective_refit_KKT=fitted["KKT_residual"])
