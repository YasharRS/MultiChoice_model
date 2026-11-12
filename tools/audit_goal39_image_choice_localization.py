"""Test image-matched human difficulty and wrong-choice identity in saved model stages."""
from argparse import ArgumentParser
from collections import defaultdict
import importlib
import os
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from scipy.linalg import solve

from behavioral.research.human_spike_bridge import inner_assignment
from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import WORK, checked, require


ROOT = Path(__file__).resolve().parents[1]
OUT = WORK / "pooled_human_fit_20261112_v39"
SCHEMA = "goal39_image_choice_localization_v1"
TASKS = {"3class": ("tools.goal39_k3_archive", 420), "4class": ("tools.goal39_k4_archive", 560)}
LEVELS = (.68, .74, .80, .86, .92)
PERMUTATIONS = 499
RIDGE = 1.
SEED = 0
EPOCHS = ((0, 5), (5, 15), (15, 30))
COMPONENTS = ("difficulty", "wrong_alternative")


def register(output):
    require(output.resolve().is_relative_to(OUT.resolve()), "Use the Goal 39 diagnostic directory")
    previous = ROOT / "research/GOAL38_DESCRIPTIVE_READOUT_RESUMPTION_20261111.json"
    review = read(previous)["failure_directed_native_pilots"]["review"]["completion"]
    require(read(checked(review))["status"] == "completed_pause_for_user_review", "Seal the preceding pilot first")
    adapters = {}
    for task, (module, _) in TASKS.items():
        path = ROOT / (module.replace(".", "/") + ".py")
        adapters[task] = bind(path)
    return save_new(output, dict(
        schema=SCHEMA, status="locked_before_outcome_analysis", source=bind(__file__),
        adapters=adapters, preceding_native_review=review, outer_context="source_0 ownTRAIN",
        prediction_group="Three deterministic inner source groups with all noises kept together",
        fixed_epoch_bins=EPOCHS, fixed_ridge=RIDGE, shuffle_seed=SEED, permutations=PERMUTATIONS,
        probe="Separate diagnostic regression within each true class, with train-only noise-cell centering. True class is used for analysis, not as model input.",
        shuffle="Refit each permutation. Permute whole five-noise response profiles across images "
                "within true class and inner source group. Cell marginals and fold support stay fixed.",
        difficulty="Image-mean Brier loss on probability of any human error.",
        wrong_alternative="Brier loss on conditional wrong-choice probabilities, weighted by the "
                          "number of wrong human responses per image. Fit joint response fractions; "
                          "remove the correct class only for this diagnostic evaluation.",
        inference="Association conditional on frozen representations; the K3 human-trained head "
                  "may already depend on original ownTRAIN targets. No outer held outcomes read.",
        multiplicity="Holm adjustment across both outcomes and the four outcome-independent task/stage combinations. K3 sensory and Wang gains are descriptive because their fixed head used these targets.",
        routing="A supported probe only licenses a bounded follow-up. Compare stages together with "
                "repeat coverage and shared transformations before attributing the cause.",
        recorded_at=now()))


def prepare(data, k, n):
    ids, label, noise, sources = (np.asarray(data[key]) for key in ("ids", "labels", "noise", "sources"))
    require(len(ids) == len(set(ids)) == n and label.shape == noise.shape == sources.shape == (n,)
            and label.dtype.kind in "iu" and set(label) == set(range(k)) and set(noise) == set(LEVELS),
            "Exact class/noise/image identities are required")
    lengths = np.asarray(data["lengths"])
    counts = np.asarray(data["full"])
    phi, rates, native = (np.asarray(data[key]) for key in ("phi", "rates", "native"))
    require(counts.shape == (n, k) and phi.shape == (n, 30, 256) and rates.shape == (n, 30, k)
            and native.ndim == 2 and native.shape[0] == n and native.shape[1] >= k
            and lengths.shape == (30,) and (lengths > 0).all()
            and all(np.isfinite(x).all() for x in (counts, phi, rates, native, lengths))
            and (counts >= 0).all() and (rates >= 0).all(), "Invalid frozen stimulus or neural stage")
    mass = counts.sum(1)
    require((mass > 0).all() and np.allclose(mass, mass[0], atol=1e-12, rtol=0.),
            "Equal original human mass per image is required")
    assignments = inner_assignment([dict(source_id=s, true_label_vision=int(c))
                                    for s, c in zip(sources, label, strict=True)], "source", k)
    inner = np.array([assignments[s] for s in sources])
    cell = label * len(LEVELS) + np.array([LEVELS.index(v) for v in noise])
    blocks = defaultdict(list)
    for source in sorted(set(sources)):
        rows = np.flatnonzero(sources == source)
        rows = rows[np.argsort(noise[rows])]
        require(len(rows) == len(LEVELS) and tuple(noise[rows]) == LEVELS
                and len(set(label[rows])) == len(set(inner[rows])) == 1,
                "All five noises must share one source, class and inner fold")
        blocks[int(label[rows[0]]), int(inner[rows[0]])].append(rows)
    require(len(blocks) == k * 3 and min(map(len, blocks.values())) >= 2,
            "All three within-class source blocks require exchangeable profiles")
    features = {}
    for name, values in (("Conv3_RFF", phi), ("sensory_Hz", rates)):
        features[name] = np.concatenate([
            np.average(values[:, a:b], axis=1, weights=lengths[a:b]) for a, b in EPOCHS], axis=1)
    features["Wang"] = native
    return features, counts / mass[:, None], label, cell, inner, list(blocks.values())


def permutations(blocks, n):
    rng = np.random.default_rng(SEED)
    indices = np.tile(np.arange(n), (1 + PERMUTATIONS, 1))
    for block in blocks:
        rows = np.stack(block)
        for current in indices[1:]:
            current[rows.ravel()] = rows[rng.permutation(len(rows))].ravel()
    return indices


def prediction_operators(x, label, cell, inner):
    for target_class in np.unique(label):
        belongs = label == target_class
        for fold in range(3):
            train = np.flatnonzero(belongs & (inner != fold))
            valid = np.flatnonzero(belongs & (inner == fold))
            groups = np.unique(cell[belongs])
            require(all(np.any(cell[train] == g) and np.any(cell[valid] == g) for g in groups),
                    "Each class/noise cell must appear in each complementary source split")
            baseline = (cell[valid, None] == cell[None, train]).astype(float)
            baseline /= baseline.sum(1, keepdims=True)
            train_cells = (cell[train, None] == cell[None, train]).astype(float)
            train_cells /= train_cells.sum(1, keepdims=True)
            x_train = x[train] - train_cells @ x[train]
            x_valid = x[valid] - baseline @ x[train]
            scale = np.sqrt(np.mean(x_train ** 2, axis=0))
            active = scale > 1e-12
            x_train = x_train[:, active] / scale[active]
            x_valid = x_valid[:, active] / scale[active]
            width = max(1, int(active.sum()))
            gram = x_train @ x_train.T / width
            gram.flat[::len(train)+1] += RIDGE
            transfer = solve(gram, (x_valid @ x_train.T / width).T, assume_a="pos").T
            yield train, valid, baseline, baseline + transfer - transfer @ train_cells


def probabilities(array, fallback):
    p = np.clip(array, 0., 1.)
    total = p.sum(axis=2, keepdims=True)
    return np.divide(p, total, out=fallback.copy(), where=total > 0.)


def losses(p, y, label):
    correct = np.eye(y.shape[2], dtype=bool)[label][None]
    correct_p = (p * correct).sum(2)
    correct_y = (y * correct).sum(2)
    difficulty = (correct_p - correct_y) ** 2
    wrong = 1. - correct_y
    p_alt = np.where(correct, 0., p)
    y_alt = np.where(correct, 0., y)
    mass = p_alt.sum(2, keepdims=True)
    uniform = np.broadcast_to(~correct / (y.shape[2] - 1), p.shape).copy()
    p_alt = np.divide(p_alt, mass, out=uniform, where=mass > 1e-12)
    y_alt = np.divide(y_alt, wrong[..., None], out=np.zeros_like(y), where=wrong[..., None] > 1e-12)
    alternative = ((p_alt - y_alt) ** 2).sum(2) * wrong
    return difficulty, alternative, wrong


def evaluate_stage(x, y, label, cell, inner):
    base = np.empty_like(y)
    pred = np.empty_like(y)
    for train, valid, baseline, operator in prediction_operators(x, label, cell, inner):
        base[:, valid] = baseline @ y[:, train]
        pred[:, valid] = probabilities(operator @ y[:, train], base[:, valid])
    bd, ba, wrong = losses(base, y, label)
    pd, pa, _ = losses(pred, y, label)
    weight = wrong.sum(1)
    require((weight > 0.).all(), "No observed alternatives in a permutation")
    result = {}
    for name, baseline, candidate, divisor in (
        ("difficulty", bd, pd, np.full(len(y), len(label))),
        ("wrong_alternative", ba, pa, weight),
    ):
        gains = (baseline-candidate).sum(1)/divisor
        observed = float(gains[0])
        report = dict(gain=observed, permutation_tail_fraction=float((1 + (gains[1:] >= observed).sum()) / len(gains)),
                      null_q95=float(np.quantile(gains[1:], .95)), baseline_loss=float(baseline[0].sum()/divisor[0]),
                      probe_loss=float(candidate[0].sum()/divisor[0]), cells=[])
        for c in np.unique(cell):
            mask = cell == c
            denominator = float(mask.sum() if name == "difficulty" else wrong[0, mask].sum())
            report["cells"].append(dict(label=int(c)//len(LEVELS), noise=LEVELS[int(c)%len(LEVELS)],
                images=int(mask.sum()), wrong_mass=float(wrong[0, mask].sum()),
                gain=float((baseline[0, mask]-candidate[0, mask]).sum()/denominator) if denominator else None))
        report["fold_gains"] = []
        for fold in range(3):
            mask = inner == fold
            divisor = mask.sum() if name == "difficulty" else wrong[0, mask].sum()
            report["fold_gains"].append(
                float((baseline[0, mask]-candidate[0, mask]).sum()/divisor) if divisor else None)
        result[name] = report
    return result


def adjust(tasks):
    tests = []
    for task, result in tasks.items():
        for stage, endpoints in result["stages"].items():
            descriptive = task == "3class" and stage != "Conv3_RFF"
            for component, row in endpoints.items():
                row["inference"] = ("descriptive_head_used_these_targets" if descriptive
                                    else "source_group_permutation")
                row["holm_p"] = None
                row["supported_positive_gain"] = None
                if not descriptive:
                    tests.append((row["permutation_tail_fraction"], task, stage, component))
    tests.sort()
    cumulative = 0.
    for index, (p, task, stage, component) in enumerate(tests):
        cumulative = max(cumulative, min(1., p * (len(tests)-index)))
        entry = tasks[task]["stages"][stage][component]
        entry["holm_p"] = cumulative
        entry["supported_positive_gain"] = bool(entry["gain"] > 0. and cumulative <= .05)


def run(registration, digest, output):
    require(output.resolve().is_relative_to(OUT.resolve()) and not output.exists(), "Use a fresh Goal 39 result")
    lock = read(registration)
    require(bind(registration)["sha256"] == digest and lock["schema"] == SCHEMA
            and lock["status"] == "locked_before_outcome_analysis" and lock["source"] == bind(__file__),
            "Prospective source and registration must match")
    results = {}
    with reserve(WORK/"cpu_fit_slots", timeout=30):
        for task, (module_name, n) in TASKS.items():
            module = importlib.import_module(module_name)
            require(bind(module.__file__) == lock["adapters"][task], "Archived input adapter changed")
            data = module.load()
            features, y, label, cell, inner, blocks = prepare(data, int(task[0]), n)
            shuffled = permutations(blocks, n)
            require(np.array_equal(cell[shuffled], np.broadcast_to(cell, shuffled.shape))
                    and np.array_equal(inner[shuffled], np.broadcast_to(inner, shuffled.shape)),
                    "Permutation left its class/noise/source-fold stratum")
            responses = y[shuffled]
            stages = {name: evaluate_stage(x, responses, label, cell, inner) for name, x in features.items()}
            results[task] = dict(images=n, source_images=len(set(data["sources"])), stages=stages,
                                 provenance=data["provenance"])
            print(task, "diagnostic complete", flush=True)
    adjust(results)
    return save_new(output, dict(schema=SCHEMA, status="ownTRAIN_image_association_complete",
                    registration=bind(registration), tasks=results, held_outcomes_read=False,
                    new_native_paths=0, connector_or_wang_fits=0, diagnostic_only=True, recorded_at=now()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    lock = actions.add_parser("register")
    lock.add_argument("--output", type=Path, required=True)
    run_action = actions.add_parser("run")
    run_action.add_argument("--registration", type=Path, required=True)
    run_action.add_argument("--sha256", required=True)
    run_action.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(register(args.output) if args.action == "register" else run(args.registration, args.sha256, args.output))
