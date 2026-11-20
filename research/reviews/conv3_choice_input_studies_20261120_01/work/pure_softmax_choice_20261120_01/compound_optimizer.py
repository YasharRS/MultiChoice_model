"""Refine pure Softmax pools using joint additions/removals across options.

At a single-flip local minimum, two simultaneous additions to different options
can improve cross entropy although either addition alone makes it worse. We
test up to 128 distinct first-neuron patterns per option against every eligible
second addition, and every selected cross-option removal pair. This extends
the complete single-flip and swap audit without claiming a global optimum.
"""
import numpy as np
from softmax_pool_optimizer import (EXP_ADD, EXP_REMOVE, MAX_TOTAL, TOL,
    marginal_deltas, optimize as local_optimize, state)


def first_add_candidates(p, st, additions, limit):
    output = []
    for c, values in enumerate(additions):
        order = np.lexsort((p["ids"][c], values))
        seen, candidates = set(), []
        for j in order:
            j = int(j)
            if j in st["supports"][c]:
                continue
            pattern = np.packbits(p["x"][c][j].astype(np.uint8)).tobytes()
            if pattern in seen:
                continue
            seen.add(pattern)
            candidates.append(j)
            if len(candidates) >= limit:
                break
        output.append(np.asarray(candidates, dtype=int))
    return output


def best_pair(p, st, limit):
    additions, removals = marginal_deltas(p, st)
    probability = st["probability"]
    selected = [np.asarray(sorted(v), dtype=int) for v in st["supports"]]
    first = first_add_candidates(p, st, additions, limit)
    best = None
    if sum(map(len, st["supports"]))+2 <= MAX_TOTAL:
        for c1, first_ids in enumerate(first):
            if not len(first_ids):
                continue
            patterns = p["x"][c1][first_ids].T
            denominator = 1+EXP_ADD*probability[:, c1]
            for c2 in range(p["k"]):
                if c2 == c1:
                    continue
                pc = probability[:, c2]
                after_first = pc/denominator
                correction = np.log1p(EXP_ADD*after_first)-np.log1p(EXP_ADD*pc)
                changes = p["x"][c2] @ (correction[:, None]*patterns)
                changes /= p["n"]
                changes += additions[c2][:, None]
                changes += additions[c1][first_ids][None, :]
                changes[selected[c2], :] = np.inf
                second, index = np.unravel_index(int(np.argmin(changes)), changes.shape)
                move = (float(changes[second, index]), "add_pair", c1, int(first_ids[index]), c2, int(second))
                if best is None or move[0] < best[0]:
                    best = move
    for c1, ids1 in enumerate(selected):
        if len(ids1) <= 1:
            continue
        patterns = p["x"][c1][ids1].T
        denominator = 1+EXP_REMOVE*probability[:, c1]
        for c2 in range(c1+1, p["k"]):
            ids2 = selected[c2]
            if len(ids2) <= 1:
                continue
            pc = probability[:, c2]
            correction = np.log1p(EXP_REMOVE*pc/denominator)-np.log1p(EXP_REMOVE*pc)
            changes = p["x"][c2][ids2] @ (correction[:, None]*patterns)
            changes /= p["n"]
            changes += removals[c2][ids2][:, None]
            changes += removals[c1][ids1][None, :]
            j2, j1 = np.unravel_index(int(np.argmin(changes)), changes.shape)
            move = (float(changes[j2, j1]), "remove_pair", c1, int(ids1[j1]), c2, int(ids2[j2]))
            if best is None or move[0] < best[0]:
                best = move
    return best


def optimize_compound(p, initial, name, notify=None):
    supports = [set(v) for v in initial]
    trace, elapsed, pair_count = [], 0., 0
    for round_number in range(256):
        found = local_optimize(p, supports, f"{name}_round_{round_number}", notify)
        elapsed += found["elapsed_s"]
        trace.extend(found["trace"])
        supports = [set(v) for v in found["supports"]]
        st = state(p, supports)
        move = best_pair(p, st, 32)
        used_limit = 32
        if move is None or move[0] >= -TOL:
            move = best_pair(p, st, 128)
            used_limit = 128
        if move is None or move[0] >= -TOL:
            found["name"] = name
            found["trace"] = trace
            found["elapsed_s"] = elapsed
            found["audit"]["compound_moves_accepted"] = pair_count
            found["audit"]["best_examined_two_add_remove_loss_delta"] = None if move is None else move[0]
            found["audit"]["first_add_distinct_pattern_shortlist_per_option"] = used_limit
            found["audit"]["second_addition_scans_all_eligible_physical_neurons"] = True
            found["audit"]["all_selected_cross_option_two_removals_examined"] = True
            return found
        delta, action, c1, j1, c2, j2 = move
        for c, j in ((c1, j1), (c2, j2)):
            if action == "add_pair":
                supports[c].add(j)
            else:
                supports[c].remove(j)
        updated = state(p, supports)
        assert abs(updated["loss"]-st["loss"]-delta) < 2e-11
        assert updated["loss"] < st["loss"]-TOL
        pair_count += 1
        detail = dict(action=action, first_option=c1, first_neuron_id_0=int(p["ids"][c1][j1]),
                      second_option=c2, second_neuron_id_0=int(p["ids"][c2][j2]),
                      cross_entropy=updated["loss"], counts=list(map(len, supports)))
        trace.append(detail)
        if notify is not None:
            notify(dict(start=name, compound_round=round_number+1, compound_action=action,
                        cross_entropy=updated["loss"], counts=list(map(len, supports))))
    raise RuntimeError("Compound search exceeded its round limit without convergence")


def verify_compound_pairs():
    from scipy.special import logsumexp
    rng = np.random.default_rng(202611205)
    n, k = 11, 3
    x = [rng.integers(0, 2, (6, n)).astype(float) for _ in range(k)]
    raw = rng.random((n, k))
    target = raw/raw.sum(1, keepdims=True)
    p = dict(x=x, ids=[np.arange(6) for _ in range(k)], target=target, n=n, k=k)
    supports = [{0, 1}, {1, 2}, {0, 2}]
    st = state(p, supports)
    found = best_pair(p, st, 128)
    brute = np.inf
    for sign in (-1, 1):
        for c1 in range(k):
            allowed1 = supports[c1] if sign < 0 else set(range(6))-supports[c1]
            for c2 in range(c1+1, k):
                allowed2 = supports[c2] if sign < 0 else set(range(6))-supports[c2]
                for j1 in allowed1:
                    for j2 in allowed2:
                        score = st["score"].copy()
                        score[:, c1] += sign*x[c1][j1].astype(int)
                        score[:, c2] += sign*x[c2][j2].astype(int)
                        loss = float(np.mean(logsumexp(score, axis=1)-(score*target).sum(1)))
                        brute = min(brute, loss-st["loss"])
    assert abs(found[0]-brute) < 2e-12
    return dict(status="passed", paired_add_remove_formula_matches_exhaustive_toy=True)
