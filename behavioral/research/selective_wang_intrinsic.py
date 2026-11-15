"""De novo eight-dimensional full Wang circuit search and qualification."""

from collections import Counter
from copy import deepcopy

import numpy as np
from scipy.stats import qmc

from decision.synaptic_precision import SynapticCircuit

from .control_eligibility import preferred_response
from .intrinsic_plan import control_evidence
from .selective_wang_search import BAYES_METHOD, GUARDS, _measurement, digest, objective_key  # noqa: F401


# Absolute bounds from JOINT_WANG_10D_FITTING_SCOPE_20261104_v30.json.
# Physical input construction is a separate part of the experiment.
NAMES = (
    "w_plus", "inhibition_scale", "tau_nmda_ms", "nmda_conductance_scale",
    "excitatory_tau_ms", "inhibitory_tau_ms", "gaba_decay_ms", "background_scale",
)
BOUNDS = np.array((
    (1.45, 1.75), (.90, 1.10), (80., 120.), (.85, 1.15),
    (16., 24.), (8., 12.), (4., 6.), (.975, 1.025),
))
FIXED = dict(selective_recurrence_scale=1., ampa_decay_ms=2., sensory_event_scale=1.)
INITIAL_COUNT = 32
BAYES_COUNT = 24
MIN_OBSERVATIONS = 16
SCHEMA = "selective_wang_intrinsic_ax_v1"


def parameters(unit):
    """Map an eight-dimensional unit point to complete free physical coordinates."""
    unit = np.asarray(unit, dtype=float)
    if unit.shape != (len(NAMES),) or not (np.isfinite(unit) & (0 <= unit) & (unit <= 1)).all():
        raise ValueError("Expected eight finite coordinates in the registered unit cube")
    values = BOUNDS[:, 0] + unit * (BOUNDS[:, 1] - BOUNDS[:, 0])
    return dict(zip(NAMES, values.tolist(), strict=True))


def circuit(unit):
    """Construct every simulator field explicitly, independent of task history."""
    return SynapticCircuit(**parameters(unit), **FIXED).to_dict()


def validate_circuit(values):
    """Require all constructor and derived fields with no implicit defaults."""
    required = set(NAMES) | set(FIXED) | {"w_minus", "effective_w_plus", "effective_w_minus"}
    if (not isinstance(values, dict) or set(values) != required
            or any(type(value) not in (int, float) or not np.isfinite(value) for value in values.values())):
        raise ValueError("Expected a complete finite de novo circuit mapping")
    free = np.array([values[name] for name in NAMES], dtype=float)
    if (np.any((free < BOUNDS[:, 0]) | (free > BOUNDS[:, 1]))
            or any(values[name] != value for name, value in FIXED.items())):
        raise ValueError("Circuit parameters outside the registered absolute envelope")
    candidate = SynapticCircuit(**{name: values[name] for name in NAMES}, **FIXED)
    if candidate.to_dict() != values:
        raise ValueError("Circuit derived fields do not match the explicit constructor fields")
    return candidate


def qualification_schedule(task, n_images=None):
    """One positive fixed stimulus bank for backend qualification per task."""
    if task not in ("3class", "4class"):
        raise ValueError("Expected a supported task")
    k = int(task[0])
    n_images = 180 * k if n_images is None else n_images
    if type(n_images) is not int or n_images < 1:
        raise ValueError("Expected a positive number of schedule rows")
    profiles = np.stack([control_evidence(dict(control="preferred", preferred=i), k, 1.) for i in range(k)])
    return profiles[np.arange(n_images) % k], circuit([.5] * len(NAMES))


def control_eligibility(report, arm, k):
    """Require exact nominal controls, with no comparator or human outcomes."""
    if k not in (3, 4):
        raise ValueError("Expected a three- or four-choice nominal bank")
    banks = [row.get("outcomes", ()) for row in report.get("controls", ()) if row.get("arm") == arm]
    if not banks:
        return False
    expected = Counter({("background", None): 2, ("equal", None): 18 - 4 * k,
                        **{("preferred", label): 4 for label in range(k)}})
    combined = []
    for outcomes in banks:
        if Counter((item.get("control"), item.get("preferred")) for item in outcomes) != expected:
            return False
        for item in outcomes:
            choice, tie, timeout = (item.get(name) for name in ("choice", "tie", "timeout"))
            if type(choice) is not int or type(tie) is not bool or type(timeout) is not bool:
                return False
            if not ((0 <= choice < k and not (tie or timeout)) or (choice == -1 and tie != timeout)):
                return False
            if item["control"] == "background" and not timeout:
                return False
        combined.extend(outcomes)
    return preferred_response(combined, [item["choice"] for item in combined], k)["eligible"]


def sobol(seed):
    """An outcome-independent design with no injected historical center."""
    return qmc.Sobol(d=len(NAMES), scramble=True, seed=seed).random_base2(5).tolist()


def identifiable(rows):
    """Require enough distinct observed outcomes spanning the eight coordinates."""
    units = {tuple(row["unit"]) for row in rows if _measurement(row) is not None}
    if len(units) < MIN_OBSERVATIONS:
        return False
    design = np.asarray(sorted(units), dtype=float)
    return bool(design.shape[1] == len(NAMES) and np.all(np.ptp(design, axis=0) >= .2)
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
    """Resume constrained Bayesian search, with at most 24 new native proposals."""
    if count < 1 or not identifiable(rows):
        return [], snapshot

    by_key = {}
    for row in rows:
        parameters(row["unit"])
        key = row["key"]
        if key != digest(row["unit"]) or key in by_key:
            raise ValueError("Expected distinct coordinate-bound search keys")
        by_key[key] = row
    if snapshot is None:
        state = dict(schema=SCHEMA, seed=seed, trials={}, terminal={}, proposed=[])
    else:
        state = deepcopy(snapshot)
        if (state["schema"] != SCHEMA or state["seed"] != seed
                or not set(state["trials"]).issubset(by_key)):
            raise ValueError("Ax snapshot does not match the de novo search ledger")
    keys = set(state["proposed"]) | {row["key"] for row in rows if row.get("method") == BAYES_METHOD}
    slots = min(count, BAYES_COUNT - len(keys))
    if slots < 1:
        return [], snapshot

    import torch

    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed + len(keys))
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
                    raise ValueError("A terminal Ax observation changed on resume")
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
        state["proposed"] = sorted(keys | {row["key"] for row in proposals})
        state["client"] = client.to_json_snapshot()
    return proposals, state
