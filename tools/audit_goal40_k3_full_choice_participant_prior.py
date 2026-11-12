"""Test a class-blind known-participant choice prior on protected K3 t11 ownTRAIN."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time

import numpy as np
from scipy.special import softmax, xlogy

from tools import audit_goal39_k3_class_blind_participant_rivals as prior
from tools import audit_goal39_k3_participant_rivals as original
from tools.compare_goal38_sensory_reporting import save_new
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


SCHEMA = "goal40_k3_full_choice_known_participant_prior_v1"
PRIOR_REPORT = "k3_class_blind_participant_rivals_01.json"
CONFUSION_PSEUDOCOUNT = 1.
COUPLING_PENALTY = 20.
COUPLING_CAP = 2.
BOOTSTRAPS = 4000


def register(output):
    preceding = output.parent.parent / "pooled_human_fit_20261112_v39" / PRIOR_REPORT
    previous = read(preceding)
    previous_lock = read(checked(previous["registration"]))
    require(previous["schema"] == prior.SCHEMA and previous["held_outcomes_read"] is False
            and previous_lock["source"] == bind(prior.__file__)
            and previous["metrics"]["supports_known_participant_class_blind_prior"],
            "Expected completed locked class-blind mechanism study")
    return save_new(output, dict(
        schema=SCHEMA, status="locked_before_full_choice_scoring", source=bind(__file__),
        preceding_report=bind(preceding), preceding_registration=previous["registration"],
        prior_source=bind(prior.__file__), archive=bind(original.archive.__file__),
        human_loader=bind(original.human.__file__), trials=previous_lock["trials"],
        protocol=previous_lock["protocol"],
        baseline="A single row of human choice frequencies per unique native t11 option, learned "
                 "from the complementary sources with one symmetric pseudo-count per human option.",
        candidate="The same baseline plus a class-blind zero-sum option vector for each known "
                  "person. Estimate the vector by ridge binomial on training mistakes against the "
                  "native baseline conditional on the two wrong alternatives. Fit one nonnegative "
                  "coupling to full choice on the two cross-predicted complementary source folds. "
                  "Then estimate the vector from all complementary sources and apply the scalar.",
        calibration="Three outer inner-source groups, testing each exactly once and learning from "
                    "the other two. The coupling sees full choices only from these other groups, "
                    "with predictions for each built using the opposite group. Native t11 already "
                    "used the entire protected original source_0 TRAIN, so this evaluates the "
                    "new observer conditional on archived t11, not independent end-to-end fit.",
        inference="Only archived native option and the known person's fitted option vector enter "
                  "the prediction. Neither true class, noise, image identity, nor any response "
                  "from the evaluated source enters prediction. A native tie or timeout stays "
                  "a tie or timeout, with unit mass in its distinct outcome category.",
        confusion_pseudocount=CONFUSION_PSEUDOCOUNT, prior_pair_penalty=original.PENALTY,
        coupling_penalty=COUPLING_PENALTY, coupling_range=[0., COUPLING_CAP], bootstraps=BOOTSTRAPS,
        guard="Positive five-outcome Brier gain in all three source groups and lower 5% stratified "
              "source-bootstrap gain above zero, with nonincreasing pooled per-image JSD, class/noise "
              "accuracy MAE and maximum class/noise option bias. Native omissions must match exactly.",
        limitations="Frozen t11 R0 reporting qualification for these known participants only. "
                    "No new Wang trajectory, new-subject claim, held-outcome evaluation, or final "
                    "model selection. DT, RT and confidence are unmeasured.",
        held_outcomes_allowed=False, recorded_at=original.now()))


def native_map(choices, states, train):
    probabilities = np.empty((3, 3))
    for option in range(3):
        count = choices[:, train & (states == option)].sum((0, 1)) + CONFUSION_PSEUDOCOUNT
        probabilities[option] = count / count.sum()
    return np.log(probabilities)


def participant_prior(choices, states, labels, train, log_confusion):
    use = train & (states < 3)
    labs = labels[use]
    actual = choices[:, use].argmax(2)
    favored = np.where(labs == 0, 1, 0)
    target = actual == favored[None, :]
    wrong = actual != labs[None, :]
    design = prior.PAIR[labs]
    log_odds = np.sum(log_confusion[states[use]] * design, axis=1)
    offsets = np.broadcast_to(log_odds, wrong.shape)
    return prior.fit(offsets, wrong, target, design)


def fit_coupling(logits, shifts, targets):
    def gradient(coefficient):
        residual = softmax(logits + coefficient * shifts, axis=-1) - targets
        return float((residual * shifts).sum() + COUPLING_PENALTY * coefficient)

    if gradient(0.) >= 0.:
        return 0.
    if gradient(COUPLING_CAP) <= 0.:
        return COUPLING_CAP
    low, high = 0., COUPLING_CAP
    for _ in range(48):
        middle = .5 * (low + high)
        if gradient(middle) < 0.:
            low = middle
        else:
            high = middle
    return .5 * (low + high)


def crossfit_coupling(choices, states, labels, inner, fold):
    contexts = [i for i in range(3) if i != fold]
    logits, shifts, target = [], [], []
    for train, check in (contexts, contexts[::-1]):
        learn = inner == train
        assess = (inner == check) & (states < 3)
        log_confusion = native_map(choices, states, learn)
        weights, _ = participant_prior(choices, states, labels, learn, log_confusion)
        actual = choices[:, assess]
        logits.append(np.broadcast_to(log_confusion[states[assess]], actual.shape))
        shifts.append(np.broadcast_to(weights[:, None, :], actual.shape))
        target.append(actual)
    return fit_coupling(*(np.concatenate(rows, axis=1) for rows in (logits, shifts, target)))


def prediction(log_confusion, weights, states, coupling):
    """No label, noise, source or human outcome is available at prediction."""
    output = np.eye(5)[np.broadcast_to(states, (len(weights), len(states)))].copy()
    unique = states < 3
    output[:, unique, :3] = softmax(log_confusion[states[unique]][None, :, :]
                                    + coupling * weights[:, None, :], axis=-1)
    return output


def jsd(predicted, observed):
    middle = .5 * (predicted + observed)
    score = .5 * (xlogy(predicted, predicted) + xlogy(observed, observed)
                  - xlogy(predicted + observed, middle))
    return float(score.sum(axis=-1).mean() / np.log(2.))


def aggregate(predicted, observed, labels, cells):
    p, y = predicted.mean(0), observed.mean(0)
    bias, accuracy = [], []
    for cell in np.unique(cells):
        mask = cells == cell
        label, = np.unique(labels[mask])
        delta = (p[mask] - y[mask]).mean(0)
        accuracy.append(abs(float(delta[label])))
        bias.append(np.max(np.abs(delta)))
    return dict(image_mean_jsd=jsd(p, y), class_noise_accuracy_mae=float(np.mean(accuracy)),
                max_class_noise_option_bias=float(np.max(bias)))


def bootstrap_gain(gain, sources, labels, inner):
    keys = np.unique(sources)
    members = [sources == key for key in keys]
    values = np.array([gain[mask].mean() for mask in members])
    strata = np.array([[np.unique(labels[mask]).item(), np.unique(inner[mask]).item()] for mask in members])
    n = np.array([mask.sum() for mask in members])
    require(len(keys) == 84 and (n == 5).all(), "Wrong source clusters for bootstrap")
    rng = np.random.default_rng(0)
    totals = np.zeros(BOOTSTRAPS)
    for group in np.unique(strata, axis=0):
        x = values[(strata == group).all(1)]
        totals += rng.choice(x, size=(BOOTSTRAPS, len(x)), replace=True).sum(1)
    quantiles = np.quantile(totals / len(keys), [.05, .5, .95]).tolist()
    return dict(replicates=BOOTSTRAPS, quantiles_05_50_95=quantiles,
                positive_source_groups=int((values > 0.).sum()), source_groups=len(keys))


def evaluate(choices, states, labels, cells, inner, sources):
    observed = np.pad(choices, ((0, 0), (0, 0), (0, 2)))
    reference, candidate = np.empty_like(observed), np.empty_like(observed)
    folds = []
    for fold in range(3):
        train, check = inner != fold, inner == fold
        coupling = crossfit_coupling(choices, states, labels, inner, fold)
        log_confusion = native_map(choices, states, train)
        weights, residual = participant_prior(choices, states, labels, train, log_confusion)
        reference[:, check] = prediction(log_confusion, weights, states[check], 0.)
        candidate[:, check] = prediction(log_confusion, weights, states[check], coupling)
        folds.append(dict(fold=fold, images=int(check.sum()), coupling=coupling, gradient_inf=residual))
    for probabilities in (reference, candidate):
        require(np.isfinite(probabilities).all() and (probabilities >= 0).all(), "Invalid choice mass")
        np.testing.assert_allclose(probabilities.sum(-1), 1., rtol=0., atol=1e-12)
        for category in (3, 4):
            np.testing.assert_array_equal(probabilities[:, :, category],
                                          np.broadcast_to(states == category, choices.shape[:2]))
    delta = (((reference - observed) ** 2 - (candidate - observed) ** 2).sum(-1))
    for fold, row in enumerate(folds):
        row["full_choice_brier_gain"] = float(delta[:, inner == fold].mean())
    bootstrap = bootstrap_gain(delta.mean(0), sources, labels, inner)
    baseline = aggregate(reference, observed, labels, cells)
    fitted = aggregate(candidate, observed, labels, cells)
    guards = {key: fitted[key] <= baseline[key] + 1e-12 for key in baseline}
    qualifies = (all(guards.values()) and all(row["full_choice_brier_gain"] > 0. for row in folds)
                 and bootstrap["quantiles_05_50_95"][0] > 0.)
    return dict(full_choice_brier=dict(baseline=float(((reference - observed) ** 2).sum(-1).mean()),
                                      candidate=float(((candidate - observed) ** 2).sum(-1).mean()),
                                      gain=float(delta.mean())),
                aggregate_reference=baseline, aggregate_candidate=fitted, aggregate_guards=guards,
                folds=folds, source_bootstrap=bootstrap,
                native_tie_images=int((states == 3).sum()), native_timeout_images=int((states == 4).sum()),
                positive_known_participants=int((delta.mean(1) > 0.).sum()),
                passes_reporting_qualification=bool(qualifies))


def run(registration, digest, output):
    lock = read(registration)
    require(bind(registration)["sha256"] == digest and lock["schema"] == SCHEMA
            and lock["status"] == "locked_before_full_choice_scoring" and lock["source"] == bind(__file__)
            and lock["prior_source"] == bind(prior.__file__) and lock["archive"] == bind(original.archive.__file__)
            and lock["human_loader"] == bind(original.human.__file__) and lock["held_outcomes_allowed"] is False,
            "Exact full-choice ownTRAIN lock required")
    checked(lock["preceding_report"])
    checked(lock["preceding_registration"])
    start = process_time()
    with original.reserve(original.probe.WORK / "cpu_fit_slots", timeout=30):
        data = original.archive.load()
        _, target, labels, cells, inner, _ = original.probe.prepare(data, 3, 420)
        context = read(checked(lock["protocol"]))["tasks"][original.TASK]["folds"]["source"][0]
        choices = original.human.responses(checked(lock["trials"]), original.TASK, data["ids"], data["sources"],
                                           data["noise"], labels, set(context["train_ids"]))
        np.testing.assert_allclose(choices.mean(0), target, atol=1e-12, rtol=0.)
        states = data["native_choice"].copy()
        states[data["native"][:, 3] == 1.] = 3
        states[data["native"][:, 4] == 1.] = 4
        require((states >= 0).all() and int((states >= 3).sum()) == 2, "Exact archived omissions required")
        metrics = evaluate(choices, states, labels, cells, inner, np.asarray(data["sources"]))
    provenance = {k: v for k, v in data["provenance"].items() if k != "artifact_files"}
    return save_new(output, dict(schema=SCHEMA, status="ownTRAIN_full_choice_reporting_qualification_complete",
        registration=bind(registration), native_provenance=provenance, repeat_coverage=data["repeat_coverage"],
        verified_artifacts=len(data["provenance"]["artifact_files"]), images=420, human_rows=8400,
        metrics=metrics, held_outcomes_read=False, new_native_paths=0, model_promoted=False,
        unmeasured_endpoints=["decisionTimes", "reactionTimes", "confidence"], interpretation=lock["limitations"],
        process_seconds=process_time() - start, recorded_at=original.now()))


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
