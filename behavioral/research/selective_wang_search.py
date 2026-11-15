"""Bounded native Wang search for a fixed selective-pool input."""

from copy import deepcopy
import hashlib
import json
import warnings

import numpy as np
from scipy.stats import qmc


NAMES = ("gain", "recurrence", "inhibition")
BOUNDS = np.array(((.8, 1.2), (.99, 1.01), (.98, 1.02)))
GUARDS = ("dJSD", "dAccuracy", "dEasyMAE", "dUnresolved", "dFocal")
INITIAL_COUNT = 10
BAYES_COUNT = 6
BAYES_METHOD = "Ax constrained qLogNEI"
SCHEMA = "selective_wang_ax_v1"


def digest(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def parameters(unit):
    """Convert a point in the unit cube into relative native settings."""
    unit = np.asarray(unit, dtype=float)
    if unit.shape != (len(NAMES),) or not (np.isfinite(unit) & (0 <= unit) & (unit <= 1)).all():
        raise ValueError("Expected three coordinates within the registered unit cube")
    values = BOUNDS[:, 0] + unit * (BOUNDS[:, 1] - BOUNDS[:, 0])
    return dict(zip(NAMES, values.tolist(), strict=True))


def sobol(seed):
    sampler = qmc.Sobol(d=len(NAMES), scramble=True, seed=seed)
    return sampler.random_base2(4)[:INITIAL_COUNT].tolist()


def _score_values(score):
    if score is None or score.get("objective") is None:
        return None
    guards = score.get("guards") or {}
    values = [score["objective"], *(guards.get(name) for name in GUARDS)]
    if any(value is None for value in values):
        return None
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all() or values[0] < 0:
        raise ValueError("Native scores require a finite nonnegative objective and finite guards")
    return values


def objective_key(measurement):
    """Rank the feasible native outcomes first, in ascending objective order."""
    values = _score_values(measurement)
    if values is None:
        return True, float("inf")
    return bool(np.any(values[1:] > 1e-12)), float(values[0])


def _measurement(row):
    if row.get("status") != "measured":
        return None
    values = _score_values(row.get("measurement"))
    if values is None:
        return None
    # SEM is unknown for these measurements. Ax estimates noise from the data.
    return dict(zip(("J", *GUARDS), [(float(value), None) for value in values], strict=True))


def identifiable(rows):
    """Require eight distinct observations with coverage in every dimension."""
    units = {tuple(row["unit"]) for row in rows if _measurement(row) is not None}
    if len(units) < 8:
        return False
    design = np.asarray(sorted(units), dtype=float)
    return bool(np.all(np.ptp(design, axis=0) >= .2)
                and np.linalg.matrix_rank(design - design.mean(axis=0), tol=.02) == len(NAMES))


def _client(seed, snapshot):
    from ax.service.ax_client import AxClient

    if snapshot is not None:
        return AxClient.from_json_snapshot(snapshot, verbose_logging=False)

    from ax.adapter.registry import Generators
    from ax.generation_strategy.generation_node import GenerationStep
    from ax.generation_strategy.generation_strategy import GenerationStrategy
    from ax.service.utils.instantiation import ObjectiveProperties
    from botorch.acquisition.logei import qLogNoisyExpectedImprovement

    strategy = GenerationStrategy(nodes=[GenerationStep(
        generator=Generators.BOTORCH_MODULAR,
        num_trials=-1,
        should_deduplicate=True,
        generator_kwargs={"botorch_acqf_class": qLogNoisyExpectedImprovement},
        generator_gen_kwargs={"model_gen_options": {"optimizer_kwargs": {
            "num_restarts": 5, "raw_samples": 128, "options": {"maxiter": 100},
        }}},
    )])
    client = AxClient(generation_strategy=strategy, verbose_logging=False, random_seed=seed,
                      enforce_sequential_optimization=False)
    client.create_experiment(parameters=[dict(name=name, type="range", bounds=[0., 1.], value_type="float")
                                         for name in NAMES],
                             objectives={"J": ObjectiveProperties(minimize=True)},
                             outcome_constraints=[f"{name} <= 0" for name in GUARDS],
                             immutable_search_space_and_opt_config=True)
    return client


def ask(rows, seed, count, snapshot=None):
    """Import native results and reserve up to six Bayesian points per search."""
    if count < 1 or not identifiable(rows):
        return [], snapshot

    by_key = {}
    for row in rows:
        parameters(row["unit"])
        key = row["key"]
        if key != digest(row["unit"]) or key in by_key:
            raise ValueError("Expected a distinct, coordinate-bound search key for each point")
        by_key[key] = row

    if snapshot is None:
        state = dict(schema=SCHEMA, seed=seed, trials={}, terminal={}, proposed=[])
    else:
        state = deepcopy(snapshot)
        if (state["schema"] != SCHEMA or state["seed"] != seed
                or not set(state["trials"]).issubset(by_key)):
            raise ValueError("Ax snapshot does not match the search ledger")
    proposed_keys = set(state["proposed"]) | {
        row["key"] for row in rows if row.get("method") == BAYES_METHOD
    }
    slots = min(count, BAYES_COUNT - len(proposed_keys))
    if slots < 1:
        return [], snapshot

    import torch

    torch.set_num_threads(1)
    with warnings.catch_warnings(), torch.random.fork_rng(devices=[]):
        warnings.filterwarnings("ignore", category=FutureWarning, module="ax")
        torch.manual_seed(seed + len(proposed_keys))
        client = _client(seed, state.get("client"))
        for key, row in by_key.items():
            if key not in state["trials"]:
                point = dict(zip(NAMES, row["unit"], strict=True))
                _, state["trials"][key] = client.attach_trial(parameters=point)
            status = row.get("status", "pending")
            data = _measurement(row)
            signature = digest([status, data])
            if key in state["terminal"]:
                if state["terminal"][key] != signature:
                    raise ValueError("A completed Ax observation changed on resume")
                continue
            if status == "pending":
                continue
            trial = state["trials"][key]
            if data is None:
                client.abandon_trial(trial, reason=status)
            else:
                client.complete_trial(trial, raw_data=data)
            state["terminal"][key] = signature

        used = set(by_key)
        proposals = []
        for _ in range(slots * 4):
            point, trial = client.get_next_trial()
            unit = [float(point[name]) for name in NAMES]
            parameters(unit)
            key = digest(unit)
            if key in used:
                client.abandon_trial(trial, reason="duplicate point")
                continue
            proposals.append(dict(unit=unit, key=key, method=BAYES_METHOD))
            state["trials"][key] = trial
            used.add(key)
            if len(proposals) == slots:
                break
        state["proposed"] = sorted(proposed_keys | {row["key"] for row in proposals})
        state["client"] = client.to_json_snapshot()
    return proposals, state
