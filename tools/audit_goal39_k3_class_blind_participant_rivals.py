"""Check whether one class-blind three-option prior retains K3 rival-choice signal."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time

import numpy as np
from scipy.special import expit, logit

from tools import audit_goal39_k3_participant_rivals as previous
from tools.compare_goal38_sensory_reporting import save_new
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


SCHEMA = "goal39_k3_class_blind_participant_directional_prior_v1"
PRIOR_REPORT = "k3_participant_rivals_01.json"
PAIR = np.array([[0., 1., -1.], [1., 0., -1.], [1., -1., 0.]])
PENALTY = 3. * previous.PENALTY
TOLERANCE = 1e-8


def register(output):
    prior = output.parent / PRIOR_REPORT
    report = read(prior)
    original = read(checked(report["registration"]))
    require(report["schema"] == previous.SCHEMA
            and report["status"] == "ownTRAIN_known_participant_prior_complete"
            and report["held_outcomes_read"] is False and original["source"] == bind(previous.__file__),
            "Expected original locked participant audit")
    return save_new(output, dict(
        schema=SCHEMA, status="locked_before_class_blind_scoring", source=bind(__file__),
        preceding_report=bind(prior), preceding_registration=report["registration"],
        original_source=original["source"], archive=original["archive"],
        human_loader=original["human_loader"], trials=original["trials"], protocol=original["protocol"],
        candidate="For each known participant fit one zero-sum 3-option vector on the other two "
                  "inner source folds. A class-blind offset is added to each option's log-score; "
                  "conditional Brier uses only the two wrong alternatives in the offline scorer.",
        fairness="Same image baseline, wrong trials and L2 penalty on pair logits as prior audit. "
                 "Sum of squared pair differences equals three times the vector's squared norm.",
        option_vector_penalty=PENALTY, gradient_tolerance=TOLERANCE,
        primary="Gain over the leave-person-out image oracle and gain retained relative to the "
                "unconstrained participant-by-true-class audit; report fold, source and participant spread.",
        support="Positive pooled gain and positive gain in every source fold, with whole-vector "
                "participant shuffles as a descriptive reference. No post hoc gain threshold.",
        limitations="Oracle baseline includes other people's image responses; wrong-trial "
                    "conditioning uses the true label only for evaluation. The option vector itself "
                    "does not take image, class or noise as input. Known-participant mechanism only.",
        held_outcomes_allowed=False, recorded_at=previous.now()))


def log_scores_with_prior(log_scores, option_prior):
    return log_scores + option_prior


def fit(offset, wrong, target, design):
    """Strictly convex Newton solve with the mean-zero optimum in option coordinates."""
    weights = np.zeros((offset.shape[0], design.shape[1]))
    identity = np.eye(design.shape[1])
    for _ in range(50):
        logits = offset + weights @ design.T
        probabilities = expit(logits)
        gradient = ((probabilities - target) * wrong) @ design + PENALTY * weights
        if np.max(np.abs(gradient)) < TOLERANCE:
            break
        hessian = np.einsum("si,ij,ik->sjk", probabilities * (1. - probabilities) * wrong, design, design)
        direction = np.linalg.solve(hessian + PENALTY * identity, gradient[..., None])[..., 0]
        objective = ((np.logaddexp(0., logits) - logits * target) * wrong).sum(1)
        objective += .5 * PENALTY * (weights ** 2).sum(1)
        slope = (gradient * direction).sum(1)
        step = np.ones(weights.shape[0])
        for _ in range(24):
            next_weights = weights - step[:, None] * direction
            next_logits = offset + next_weights @ design.T
            next_objective = ((np.logaddexp(0., next_logits) - next_logits * target) * wrong).sum(1)
            next_objective += .5 * PENALTY * (next_weights ** 2).sum(1)
            acceptable = next_objective <= objective - .0001 * step * slope + 1e-11
            if acceptable.all():
                break
            step[~acceptable] *= .5
        require(acceptable.all(), "Class-blind Newton line search did not converge")
        weights = next_weights
    residual = ((expit(offset + weights @ design.T) - target) * wrong) @ design + PENALTY * weights
    require(np.max(np.abs(residual)) < TOLERANCE and np.max(np.abs(weights.sum(1))) < 1e-12,
            "Class-blind ridge solve failed gradient or zero-sum check")
    return weights, float(np.max(np.abs(residual)))


def stats(values, masses):
    require(np.all(masses > 0), "A variability group has no wrong trials")
    means = values / masses
    return dict(groups=len(means), positive=int((means > 0).sum()), negative=int((means < 0).sum()),
                mean=float(means.mean()), median=float(np.median(means)), std=float(means.std()),
                min=float(means.min()), max=float(means.max()))


def evaluate(choices, labels, cells, inner, sources, original_gain):
    favored = np.where(labels == 0, 1, 0)
    wrong = choices != labels[None, :]
    target = choices == favored[None, :]
    other_hits = target.sum(0, keepdims=True) - target
    other_mass = wrong.sum(0, keepdims=True) - wrong
    folds = []
    vectors = []
    shuffled = np.array(list(previous.shuffled_subjects(len(choices))))
    shuffle_error = np.zeros(len(shuffled))
    base_error = np.empty(choices.shape)
    blind_error = np.empty(choices.shape)
    specific_error = np.empty(choices.shape)
    for fold in range(3):
        train, test = inner != fold, inner == fold
        _, image = previous.image_prior(other_hits, other_mass, cells, train, test)
        offset = logit(image)
        weights, gradient = fit(offset[:, train], wrong[:, train], target[:, train], PAIR[labels[train]])
        vectors.append(weights)
        delta = weights @ PAIR[labels[test]].T
        # Pair differences of class-blind option additions must agree with the scorer's logit offset.
        alternatives = np.array([[1, 2], [0, 2], [0, 1]])[labels[test]]
        option_scores = log_scores_with_prior(np.zeros((len(choices), 3)), weights)
        np.testing.assert_allclose(option_scores[:, alternatives[:, 0]] - option_scores[:, alternatives[:, 1]],
                                   delta, rtol=0., atol=1e-14)
        blind = expit(offset[:, test] + delta)
        specific = np.empty_like(blind)
        for cls in range(3):
            cls_train = train & (labels == cls)
            shift = previous.coefficients(offset[:, cls_train], wrong[:, cls_train], target[:, cls_train])
            is_cls = labels[test] == cls
            specific[:, is_cls] = expit(offset[:, test][:, is_cls] + shift[:, None])
        n = int(wrong[:, test].sum())
        base_error[:, test] = 2. * (image[:, test] - target[:, test]) ** 2 * wrong[:, test]
        blind_error[:, test] = 2. * (blind - target[:, test]) ** 2 * wrong[:, test]
        specific_error[:, test] = 2. * (specific - target[:, test]) ** 2 * wrong[:, test]
        shuffled_prob = expit(offset[None, :, test] + delta[shuffled])
        shuffle_error += (2. * (shuffled_prob - target[None, :, test]) ** 2 * wrong[None, :, test]).sum((1, 2))
        folds.append(dict(fold=fold, wrong_trials=n, gradient_inf=gradient,
                          class_blind_gain=float((base_error[:, test] - blind_error[:, test]).sum() / n),
                          class_specific_gain=float((base_error[:, test] - specific_error[:, test]).sum() / n)))
    total = int(wrong.sum())
    blind_improvement = base_error - blind_error
    specific_improvement = base_error - specific_error
    gain = float(blind_improvement.sum() / total)
    specific_gain = float(specific_improvement.sum() / total)
    np.testing.assert_allclose(specific_gain, original_gain, rtol=0., atol=1e-12)
    shuffle_gains = (base_error.sum() - shuffle_error) / total
    reference = float(np.quantile(shuffle_gains, .95))
    source_masks = np.array([sources == key for key in np.unique(sources)])
    source_wrong = source_masks @ wrong.sum(0)
    weights = np.stack(vectors)
    ranks = np.sign(weights @ PAIR.T)
    pair_consistent = (ranks == ranks[0]).all(0) & (ranks[0] != 0.)
    return dict(wrong_trials=total, image_oracle_brier=float(base_error.sum() / total),
                class_specific_brier=float(specific_error.sum() / total), class_blind_brier=float(blind_error.sum() / total),
                class_blind_gain=gain, class_specific_gain=specific_gain, fraction_gain_retained=gain / specific_gain,
                by_fold=folds, participant_gain=stats(blind_improvement.sum(1), wrong.sum(1)),
                source_gain=stats(source_masks @ blind_improvement.sum(0), source_wrong),
                transitive_pair_sign_consistent_across_folds=int(pair_consistent.sum()),
                transitive_pair_signs_checked=int(pair_consistent.size),
                participants_all_three_pair_signs_consistent=int(pair_consistent.all(1).sum()),
                across_participant_option_sd=np.std(weights, axis=(0, 1)).tolist(),
                shuffled_gain_q95=reference,
                shuffled_tail_fraction=float((1 + (shuffle_gains >= gain).sum()) / (1 + len(shuffle_gains))),
                supports_known_participant_class_blind_prior=bool(gain > max(0., reference)
                    and all(x["class_blind_gain"] > 0. for x in folds)))


def run(registration, digest, output):
    lock = read(registration)
    require(bind(registration)["sha256"] == digest and lock["schema"] == SCHEMA
            and lock["status"] == "locked_before_class_blind_scoring"
            and lock["source"] == bind(__file__) and lock["original_source"] == bind(previous.__file__)
            and lock["archive"] == bind(previous.archive.__file__)
            and lock["human_loader"] == bind(previous.human.__file__)
            and lock["held_outcomes_allowed"] is False, "Exact ownTRAIN class-blind mechanism lock required")
    original = read(checked(lock["preceding_report"]))
    checked(lock["preceding_registration"])
    probe = previous.probe
    start = process_time()
    with previous.reserve(probe.WORK / "cpu_fit_slots", timeout=30):
        data = previous.archive.load()
        _, target, labels, cells, inner, _ = probe.prepare(data, 3, 420)
        context = read(checked(lock["protocol"]))["tasks"][previous.TASK]["folds"]["source"][0]
        choices = previous.human.responses(checked(lock["trials"]), previous.TASK, data["ids"], data["sources"],
                                           data["noise"], labels, set(context["train_ids"]))
        np.testing.assert_allclose(choices.mean(0), target, atol=1e-12, rtol=0.)
        metrics = evaluate(choices.argmax(2), labels, cells, inner, np.asarray(data["sources"]),
                           original["metrics"]["gain"])
    return save_new(output, dict(schema=SCHEMA, status="ownTRAIN_class_blind_participant_prior_complete",
        registration=bind(registration), images=420, human_rows=8400, metrics=metrics,
        held_outcomes_read=False, new_native_paths=0, model_promoted=False,
        interpretation=lock["limitations"], process_seconds=process_time()-start, recorded_at=previous.now()))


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
