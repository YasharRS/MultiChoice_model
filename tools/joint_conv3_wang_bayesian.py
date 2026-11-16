"""Constrained acquisition on one identifiable physical joint-fit surface."""

import numpy as np
from scipy.spatial import ConvexHull

from tools.propose_joint_conv3_wang_wave import (
    MAX_GAIN, MEASURED, METRICS, MIN_FRACTION, MIN_GAIN, NOMINAL, coordinates, observation_identity,
)


MINIMUM_MEASURED = 8
UNIT_BOUNDS = np.asarray(((MIN_FRACTION, MIN_GAIN), (1., MAX_GAIN)))
MIN_UNIT_DISTANCE = .035
GRID_POINTS = 29


def key(row):
    return (row["task"], row["comparable_family"], row["delivery"], row["variant"],
            row["intrinsic_parameters_sha256"], row["connector"]["sha256"])


def abscissae(records):
    return np.asarray([coordinates(row)[1:] for row in records], dtype=float).reshape(-1, 2)


def normalize(values):
    return (values - UNIT_BOUNDS[0]) / np.diff(UNIT_BOUNDS, axis=0)


def same_domain(rows, anchor):
    identity = key(anchor)
    return [row for row in rows if key(row) == identity]


def identifiable(unit):
    """Need more than a confounded line, plus independent support along both axes."""
    return (
        len(np.unique(unit, axis=0)) >= MINIMUM_MEASURED
        and np.all((0. <= unit) & (unit <= 1.))
        and np.all(np.ptp(unit, axis=0) >= .2)
        and np.linalg.matrix_rank(unit - unit.mean(axis=0), tol=.02) == 2
        and all(len(np.unique(np.round(unit[:, axis], decimals=5))) >= 3 for axis in range(2))
    )


def interior_grid(unit, occupied):
    """Keep acquisition within the convex hull and away from recorded points."""
    axes = [np.linspace(unit[:, column].min(), unit[:, column].max(), GRID_POINTS) for column in range(2)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 2)
    hull = ConvexHull(unit)
    inside = (grid @ hull.equations[:, :2].T + hull.equations[:, 2] <= 1e-10).all(axis=1)
    separated = np.linalg.norm(grid[:, None] - occupied[None], axis=2).min(axis=1) >= MIN_UNIT_DISTANCE
    return grid[inside & separated]


def scale_constraint(values):
    scale = max(float(np.max(np.abs(values))), 1e-9)
    return values / scale, scale


def fit_surrogate_and_acquire(domain, measured, unit, grid, budget):
    from behavioral.research.goal33_ax_search import environment

    runtime = environment()
    import torch
    from botorch.acquisition.multi_objective.logei import qLogNoisyExpectedHypervolumeImprovement
    from botorch.acquisition.multi_objective.objective import IdentityMCMultiOutputObjective
    from botorch.fit import fit_gpytorch_mll
    from botorch.models import ModelListGP, SingleTaskGP
    from botorch.models.transforms.outcome import Standardize
    from botorch.optim import optimize_acqf_discrete
    from botorch.sampling.normal import SobolQMCNormalSampler
    from gpytorch.mlls import ExactMarginalLogLikelihood

    def tensor(value):
        return torch.tensor(value, dtype=torch.double)

    train = tensor(unit)
    scores = np.asarray([[-row["objectives"][name] for name in METRICS] for row in measured])
    controls = sorted(measured[0]["constraint_margins"])
    if not controls or any(sorted(r["constraint_margins"]) != controls for r in measured):
        raise ValueError("Compatible measured scientific constraints required")

    models, bound_names, constant_passes = [], [], []

    def fit_one(x, y):
        model = SingleTaskGP(x, y, outcome_transform=Standardize(m=1))
        likelihood = ExactMarginalLogLikelihood(model.likelihood, model)
        fit_gpytorch_mll(likelihood, max_attempts=1, optimizer_kwargs={"options": {"maxiter": 75}})
        return model.eval()

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        for index in range(len(METRICS)):
            models.append(fit_one(train, tensor(scores[:, index:index + 1])))
        for name in controls:
            rows = [row for row in domain
                    if row["state"] in (MEASURED, NOMINAL) and name in row["constraint_margins"]]
            values = np.asarray([row["constraint_margins"][name] for row in rows])
            if np.ptp(values) <= 1e-13 and np.all(values <= 0.):
                constant_passes.append(name)
                continue
            if name == "nominal_controls":
                # Preserve the observed feasible/infeasible sign; simulation checks new points.
                scale = 1.
            else:
                values, scale = scale_constraint(values)
            models.append(fit_one(tensor(normalize(abscissae(rows))), tensor(values[:, None])))
            bound_names.append(dict(name=name, scale=scale, observations=len(rows)))
        model = ModelListGP(*models)
        constraints = [lambda sample, column=i: sample[..., column]
                       for i in range(len(METRICS), len(models))]
        raw_min = scores.min(axis=0)
        reference = raw_min - np.maximum(np.ptp(scores, axis=0) * .10, .05)
        acquisition = qLogNoisyExpectedHypervolumeImprovement(
            model=model, ref_point=reference.tolist(), X_baseline=train,
            sampler=SobolQMCNormalSampler(sample_shape=torch.Size([32]), seed=1),
            objective=IdentityMCMultiOutputObjective(outcomes=list(range(len(METRICS)))),
            constraints=constraints or None, eta=.05, cache_root=False,
            prune_baseline=False,
        )
        batch, values = optimize_acqf_discrete(
            acquisition, q=min(len(grid), budget), choices=tensor(grid), max_batch_size=64, unique=True,
        )
    if not torch.isfinite(values).all():
        raise ValueError("Nonfinite acquisition on the bounded native design")
    raw_points = UNIT_BOUNDS[0] + batch.numpy() * np.diff(UNIT_BOUNDS, axis=0)[0]
    return dict(choices=[[round(float(value), 5) for value in row] for row in raw_points],
                log_acquisition_values=values.reshape(-1).tolist(),
                modeled_controls=bound_names, constant_pass_controls=constant_passes,
                reference_point_maximize_negative_error=reference.tolist(), optimizer_environment=runtime,
                unknown_R1_noise_estimated_not_fixed=True)


def suggest(rows, anchor, capacity):
    domain = same_domain(rows, anchor)
    measured = [row for row in domain if row["state"] == MEASURED]
    unit = normalize(abscissae(measured))
    base = dict(choices=[], support=len(measured), required_support=MINIMUM_MEASURED,
                condition="same task, panel, delivery, backend, readout, circuit parameters and connector",
                objective_fields=list(METRICS), measurement_noise="actual R1 observation variance unknown")
    if not identifiable(unit):
        return dict(base, status="insufficient_independent_fraction_gain_support")
    if len({observation_identity(row) for row in measured}) != 1:
        return dict(base, status="incompatible_frozen_calibration_or_ref")
    if not all(row.get("constraint_margins") for row in measured):
        return dict(base, status="missing_signed_measured_constraints")
    if not any(not row["measured_guard_failures"] for row in measured):
        return dict(base, status="no_measured_guard_feasible_anchor")
    grid = interior_grid(unit, normalize(abscissae(domain)))
    if not len(grid):
        return dict(base, status="no_available_point_within_observed_support")
    try:
        details = fit_surrogate_and_acquire(domain, measured, unit, grid, capacity)
    except (ImportError, ArithmeticError, RuntimeError, ValueError) as exc:
        return dict(base, status="bayesian_acquisition_failed_compass_available",
                    reason=f"{type(exc).__name__}: {exc}",
                    considered_grid_points=len(grid))
    return dict(base, status="constrained_batch_qLogNEHVI", considered_grid_points=len(grid),
                domain_score_receipts=[row["score"] for row in measured]) | details

