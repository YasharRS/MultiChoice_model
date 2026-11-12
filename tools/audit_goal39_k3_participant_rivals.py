"""Check persistent K3 participant-specific wrong-option tendencies on ownTRAIN."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time

from tools import audit_goal39_human_image_signal as human
from tools import goal39_k3_archive as archive
import numpy as np
from scipy.special import expit, logit

from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


probe = human.probe
SCHEMA = "goal39_k3_participant_directional_prior_v1"
TASK = "3class"
PSEUDO_WRONG = 5.
PSEUDO_CELL = .5
PENALTY = 2.
COEFFICIENT_LIMIT = 8.
STEPS = 48


def register(output):
    current = read(probe.ROOT / "research/GOAL39_EXECUTION_20261112.json")
    ref = current["references"]["human_image_signal_01"]
    signal = read(checked(ref))
    registration = read(checked(signal["registration"]))
    require(signal["status"] == "ownTRAIN_human_split_signal_complete"
            and not signal["held_outcomes_read"], "Expected exact prior original human signal audit")
    return save_new(output, dict(
        schema=SCHEMA, status="locked_before_known_participant_diagnostic",
        source=bind(__file__), archive=bind(archive.__file__), human_loader=bind(human.__file__),
        preceding_human_audit=ref, trials=registration["trials"], protocol=registration["protocol"],
        target="Conditional identity of the observed wrong option, comparing two valid alternatives.",
        baseline="Other 19 participants' same-image wrong choices, shrunk toward class/noise means "
                 "from other participants and complementary sources. On training rows also exclude "
                 "the row's entire source from its class/noise mean.",
        candidate="Add one L2-shrunk log-odds offset per known participant and true stimulus class, "
                  "shared across the five noises. Train on wrong trials from two inner source groups. "
                  "The evaluated participant's own response never enters their image baseline.",
        pseudo_wrong=PSEUDO_WRONG, pseudo_cell_per_alternative=PSEUDO_CELL,
        penalty=PENALTY, coefficient_limit=COEFFICIENT_LIMIT, permutations=probe.PERMUTATIONS,
        reference="Shuffle complete fitted participant vectors between known participants using the "
                  "same assignment across classes and source folds. Report descriptive shuffle tail, "
                  "not an exact test under crossfold fit dependence.",
        support="Positive pooled Brier gain over the leave-person-out image baseline, positive gain "
                "in every source fold, and pooled gain above the 95th percentile of the shuffle reference.",
        interpretation="Mechanism diagnostic, with true class and other human responses used only "
                       "to condition the analysis. No current participant choice is predicted for a new "
                       "person, and no model input, real native output, or behavioral endpoint is changed.",
        held_outcomes_allowed=False, recorded_at=now()))


def image_prior(other_hits, other_mass, cells, train, test):
    pooled = np.empty_like(other_hits, dtype=float)
    for cell in np.unique(cells):
        group = np.flatnonzero((cells == cell) & train)
        valid = np.flatnonzero((cells == cell) & test)
        require(len(group) >= 2 and len(valid) >= 1, "Insufficient complementary source support")
        hits = other_hits[:, group].sum(1, keepdims=True)
        mass = other_mass[:, group].sum(1, keepdims=True)
        pooled[:, group] = (hits - other_hits[:, group] + PSEUDO_CELL) / (
            mass - other_mass[:, group] + 2 * PSEUDO_CELL)
        pooled[:, valid] = (hits + PSEUDO_CELL) / (mass + 2 * PSEUDO_CELL)
    image = (other_hits + PSEUDO_WRONG * pooled) / (other_mass + PSEUDO_WRONG)
    return pooled, image


def coefficients(offset, wrong, target):
    n = offset.shape[0]
    low, high = np.full(n, -COEFFICIENT_LIMIT), np.full(n, COEFFICIENT_LIMIT)
    for _ in range(STEPS):
        middle = (low + high) * .5
        gradient = ((expit(offset + middle[:, None]) - target) * wrong).sum(1) + PENALTY * middle
        below = gradient < 0.
        low = np.where(below, middle, low)
        high = np.where(below, high, middle)
    result = (low + high) * .5
    require(np.max(np.abs(((expit(offset + result[:, None]) - target) * wrong).sum(1)
                          + PENALTY * result)) < 1e-9, "Conditional logit solution did not converge")
    return result


def evaluate(choices, labels, cells, inner):
    favored = np.where(labels == 0, 1, 0)
    wrong = choices != labels[None, :]
    target = choices == favored[None, :]
    other_hits = target.sum(0, keepdims=True) - target
    other_mass = wrong.sum(0, keepdims=True) - wrong
    permutations = np.stack([np.arange(len(choices))] + [p for p in shuffled_subjects(len(choices))])
    estimated = np.empty(choices.shape)
    pooled_estimated = np.empty(choices.shape)
    real_prediction = np.empty(choices.shape)
    gain_by_fold = []
    shuffled_loss = np.zeros(len(permutations))
    coefficients_by_fold = []
    for fold in range(3):
        train, test = inner != fold, inner == fold
        prior, image = image_prior(other_hits, other_mass, cells, train, test)
        offset = logit(image)
        shifts = np.stack([
            coefficients(offset[:, train & (labels == cls)], wrong[:, train & (labels == cls)],
                         target[:, train & (labels == cls)])
            for cls in range(3)
        ], axis=1)
        require(np.isfinite(shifts).all(), "Participant shift is not finite")
        coefficients_by_fold.append(shifts)
        estimated[:, test] = image[:, test]
        pooled_estimated[:, test] = prior[:, test]
        pred = expit(offset[None, :, test] + shifts[permutations][:, :, labels[test]])
        real_prediction[:, test] = pred[0]
        base = 2. * ((image[:, test] - target[:, test]) ** 2 * wrong[:, test]).sum()
        losses = 2. * ((pred - target[None, :, test]) ** 2 * wrong[None, :, test]).sum((1, 2))
        gain_by_fold.append(float((base - losses[0]) / wrong[:, test].sum()))
        shuffled_loss += losses
    total = int(wrong.sum())
    base_loss = 2. * np.sum((estimated - target) ** 2 * wrong) / total
    pooled_loss = 2. * np.sum((pooled_estimated - target) ** 2 * wrong) / total
    gain = base_loss - shuffled_loss[0] / total
    shuffle_gains = base_loss - shuffled_loss[1:] / total
    require(abs(shuffled_loss[0] / total - 2. * np.sum((real_prediction - target) ** 2 * wrong) / total)
            < 1e-12, "Fold-loss recount differs")
    by_cell = {}
    for c in np.unique(cells):
        mask = cells == c
        n = int(wrong[:, mask].sum())
        by_cell[int(c)] = dict(wrong_trials=n,
            gain=float(2. * np.sum(((estimated[:, mask] - target[:, mask]) ** 2 -
                                    (real_prediction[:, mask] - target[:, mask]) ** 2) * wrong[:, mask]) / n)
            if n else None)
    q95 = float(np.quantile(shuffle_gains, .95))
    return dict(original_wrong_trials=total,
                pooled_class_noise_brier=float(pooled_loss), cross_person_image_brier=float(base_loss),
                participant_augmented_brier=float(shuffled_loss[0] / total), gain=float(gain),
                source_fold_gains=gain_by_fold, by_class_noise=by_cell,
                shuffled_participant_reference_q95=q95,
                shuffled_participant_tail_fraction=float((1 + (shuffle_gains >= gain).sum()) / len(permutations)),
                anonymous_shift_sd_by_true_class=np.std(np.stack(coefficients_by_fold), axis=(0, 1)).tolist(),
                supports_known_participant_directional_mechanism=bool(gain > max(0., q95)
                    and all(g > 0. for g in gain_by_fold)))


def shuffled_subjects(n):
    rng = np.random.default_rng(0)
    for _ in range(probe.PERMUTATIONS):
        yield rng.permutation(n)


def run(registration, digest, output):
    lock = read(registration)
    require(bind(registration)["sha256"] == digest and lock["schema"] == SCHEMA
            and lock["status"] == "locked_before_known_participant_diagnostic"
            and lock["source"] == bind(__file__) and lock["archive"] == bind(archive.__file__)
            and lock["human_loader"] == bind(human.__file__) and lock["held_outcomes_allowed"] is False,
            "Exact ownTRAIN mechanism lock required")
    checked(lock["preceding_human_audit"])
    start = process_time()
    with reserve(probe.WORK / "cpu_fit_slots", timeout=30):
        data = archive.load()
        _, target, labels, cells, inner, _ = probe.prepare(data, 3, 420)
        original = read(checked(lock["protocol"]))["tasks"][TASK]["folds"]["source"][0]
        choices = human.responses(checked(lock["trials"]), TASK, data["ids"], data["sources"], data["noise"],
                                  labels, set(original["train_ids"]))
        np.testing.assert_allclose(choices.mean(0), target, atol=1e-12, rtol=0.)
        metrics = evaluate(choices.argmax(2), labels, cells, inner)
    return save_new(output, dict(schema=SCHEMA, status="ownTRAIN_known_participant_prior_complete",
        registration=bind(registration), images=420, human_rows=8400, metrics=metrics,
        held_outcomes_read=False, new_native_paths=0, model_promoted=False,
        interpretation=lock["interpretation"], process_seconds=process_time()-start, recorded_at=now()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    lock = commands.add_parser("register")
    score = commands.add_parser("run")
    score.add_argument("--registration", type=Path, required=True)
    score.add_argument("--sha256", required=True)
    for cmd in (lock, score):
        cmd.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(register(args.output) if args.action == "register" else run(args.registration, args.sha256, args.output))
