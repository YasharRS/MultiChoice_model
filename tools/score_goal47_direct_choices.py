"""Score actual paired Wang choices on a locked Goal47 source panel."""
from argparse import ArgumentParser
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np
from scipy.special import rel_entr

from behavioral.research.goal32_native_objective import bind, bound, choice_gate
from behavioral.research.pooled_observation import endpoint_valid, make_target
from behavioral.research.population_gain_fit import metrics, objective
from tools.kaggle_parallel_vision import now, state_lock, write_json
from tools.replay_wang_choice_only_objective import endpoints as archived_endpoints
from tools.summarize_pooled_human_fit import learn_noimage, predict_noimage


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT.parent / "work/pooled_human_fit_20261113_v47"
REFERENCE = ROOT.parent / "work/pooled_human_fit_20261111_v38/full_corpus_choice_reporting_registration_03.json"
REFERENCE_SHA = "ff1a4e1405fbae4e15f704724769cc0a33764fdedcb53805470cff5bd8f02fcb"
TOL = 1e-12
FOCAL = {"3class": [(0, 1)], "4class": [(2, 3), (3, 2)]}
SOURCE_BOOTSTRAP_DRAWS = 2000


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load_rows(ref, samples, k):
    require(bind(ref["path"]) == ref, "Native endpoint digest differs")
    rows, physical = {}, set()
    with Path(ref["path"]).open(encoding="utf-8") as stream:
        for row in map(json.loads, stream):
            index = row["stimulus_index"]
            sample = samples[index]
            path = row["physical_native_path"]
            token = tuple(path[key] for key in ("ref", "version", "batch", "slot", "seed"))
            choice = row["choice"]
            require(index not in rows and token not in physical and row["repeat"] == 0
                    and path["version"] == 1 and path["seed"] == row["seed"] and path["slot"] == row["slot"]
                    and row["noise"] == sample["noise_level"] and row["true_class"] == sample["label"],
                    "Duplicate, non-paired or mismatched image endpoint")
            require(type(choice) is int and type(row["tie"]) is bool and type(row["timeout"]) is bool and
                    (0 <= choice < k and not (row["tie"] or row["timeout"])
                     or choice == -1 and row["tie"] != row["timeout"]), "Invalid categorical circuit outcome")
            physical.add(token)
            rows[index] = row
    require(rows.keys() == samples.keys(), "Every locked image needs an actual circuit response")
    return rows


def count_matrix(rows, samples, k):
    counts = Counter((samples[i]["noise_level"], samples[i]["label"],
                      row["choice"] if row["choice"] >= 0 else k + int(row["timeout"]))
                     for i, row in rows.items())
    groups = sorted({(r["noise_level"], r["label"]) for r in samples.values()})
    matrix = np.asarray([[counts[noise, label, c] for c in range(k+2)] for noise, label in groups])
    return groups, matrix / matrix.sum(axis=1, keepdims=True)


def compare(target, reference, candidate, no_image, margins, nominal, focal, classes):
    k = len(classes)
    groups = target.groups
    matrices = dict(reference=reference, candidate=candidate, no_image=no_image)
    values = {name: metrics(target.matrix, matrix, k) for name, matrix in matrices.items()}
    losses = {name: objective(target.matrix, matrix, k, margins) for name, matrix in matrices.items()}
    gate = choice_gate(values["candidate"], values["reference"], nominal)
    diagonal = np.asarray([label for _, label in groups])
    correct = {name: matrix[np.arange(len(groups)), diagonal]
               for name, matrix in dict(human=target.matrix, **matrices).items()}
    easy = np.asarray([noise in (.68, .74) for noise, _ in groups])
    hardest = np.asarray([noise == .92 for noise, _ in groups])
    errors = {name: abs(y - correct["human"]) for name, y in correct.items() if name != "human"}
    easy_errors = {name: float(err[easy].mean()) for name, err in errors.items()}
    hardest_errors = {name: float(err[hardest].mean()) for name, err in errors.items()}
    focal_cells = []
    for true, answer in focal:
        i = groups.index((.92, true))
        human, original, new = [float(matrix[i, answer]) for matrix in (target.matrix, reference, candidate)]
        focal_cells.append(dict(stimulus=classes[true], answer=classes[answer], noise=.92, human=human,
            reference=original, candidate=new, reference_error=abs(original - human),
            candidate_error=abs(new - human), improved=abs(new - human) < abs(original - human) - TOL))
    guards = dict(**gate["guards"], nominal_controls=gate["controls_eligible"],
        easy_accuracy_error=easy_errors["candidate"] <= easy_errors["reference"] + TOL,
        focal_directions=all(row["improved"] for row in focal_cells))
    if k == 3:
        guards["highest_noise_accuracy_error"] = hardest_errors["candidate"] <= hardest_errors["reference"] + TOL
    groups_report = [dict(noise=noise, stimulus=classes[label],
        accuracy={name: float(arm[i]) for name, arm in correct.items()},
        responses={name: matrix[i].tolist() for name, matrix in dict(human=target.matrix, **matrices).items()})
        for i, (noise, label) in enumerate(groups)]
    improvement = losses["reference"] - losses["candidate"]
    return dict(metrics=values, losses=losses, original_margins={name:margins[name] for name in ("choice_jsd", "accuracy")},
        choice_loss_relative_reduction=improvement / losses["reference"] if losses["reference"] else None,
        easy_accuracy_mae=easy_errors, highest_noise_accuracy_mae=hardest_errors, focal=focal_cells,
        guards=guards, screen_qualified=all(guards.values()) and improvement > TOL,
        beats_no_image=losses["candidate"] < losses["no_image"] - TOL, group_responses=groups_report,
        response_order=[*classes,"tie","timeout"])


def paired_source_intervals(target, samples, reference, candidate, margins, focal, *, draws=SOURCE_BOOTSTRAP_DRAWS):
    """Keep a source's five masks and the two measured arms paired in every draw."""
    k = target.k
    noises = sorted({noise for noise, _ in target.groups})
    people = sorted({row["subject_id"] for row in target.rows})
    people_index = {person: i for i, person in enumerate(people)}
    stimuli = {(r["source_id"], r["noise_level"]): i for i, r in samples.items()}
    require(len(stimuli) == len(samples), "Source/noise metadata must identify one stimulus")
    eye = np.eye(k + 2)
    human_by_image = {i: np.zeros((len(people), k + 2)) for i in samples}
    for row in target.rows:
        if endpoint_valid(row, "choice"):
            i = stimuli[row["source_id"], row["noise_level"]]
            human_by_image[i][people_index[row["subject_id"]], row["choice_vision"]] = 1.

    rng = np.random.default_rng(0)
    resampled = {key: np.zeros((draws, len(noises), k, k + 2)) for key in ("human", "reference", "candidate")}
    replay = np.zeros((len(noises), k, k + 2))

    def human_distribution(responses):
        totals = responses.sum(axis=-1, keepdims=True)
        weights = totals > 0
        people_with_valid_choices = weights.sum(axis=-2)
        require(np.all(people_with_valid_choices > 0), "An entire bootstrap condition has no human choices")
        return np.divide(responses, totals, out=np.zeros_like(responses), where=weights).sum(axis=-2) / people_with_valid_choices

    def choice_column(row):
        return row["choice"] if row["choice"] >= 0 else k + int(row["timeout"])

    for label in range(k):
        sources = sorted({row["source_id"] for row in samples.values() if row["label"] == label})
        source_draw = rng.integers(len(sources), size=(draws, len(sources)))
        for level, noise in enumerate(noises):
            image = [stimuli[source, noise] for source in sources]
            human = np.stack([human_by_image[i] for i in image])
            replay[level, label] = human_distribution(human.sum(axis=0))
            resampled["human"][:, level, label] = human_distribution(human[source_draw].sum(axis=1))
            for name, arm in (("reference", reference), ("candidate", candidate)):
                responses = eye[[choice_column(arm[i]) for i in image]]
                resampled[name][:, level, label] = responses[source_draw].mean(axis=1)

    np.testing.assert_allclose(replay.reshape(target.matrix.shape), target.matrix, atol=TOL, rtol=0.)
    human = resampled["human"]
    correct = human[:, :, np.arange(k), np.arange(k)]
    loss, jsd, accuracy = {}, {}, {}
    for name in ("reference", "candidate"):
        model = resampled[name]
        midpoint = .5 * (human + model)
        jsd[name] = (.5 * (rel_entr(human, midpoint) + rel_entr(model, midpoint)).sum(axis=-1)).mean(axis=(1, 2)) / np.log(2.)
        accuracy[name] = np.abs(model[:, :, np.arange(k), np.arange(k)] - correct).mean(axis=(1, 2))
        loss[name] = .5 * (jsd[name] / margins["choice_jsd"] + accuracy[name] / margins["accuracy"])

    def interval(values):
        return np.quantile(values, (.025, .975)).tolist()

    hardest = noises.index(.92)
    focal_error_intervals = []
    for label, rival in focal:
        observed, before, after = (resampled[name][:, hardest, label, rival]
                                   for name in ("human", "reference", "candidate"))
        focal_error_intervals.append(dict(label=label, answer=rival,
                                          candidate_minus_reference=interval(np.abs(after - observed) - np.abs(before - observed))))
    return dict(draws=draws, seed=0, scope="Paired by source within true class; all five noises; conditional on the same people and recorded neural draws",
                choice_loss_candidate_minus_reference=interval(loss["candidate"] - loss["reference"]),
                choice_jsd_candidate_minus_reference=interval(jsd["candidate"] - jsd["reference"]),
                accuracy_mae_candidate_minus_reference=interval(accuracy["candidate"] - accuracy["reference"]),
                highest_noise_focal_absolute_error=focal_error_intervals, changes_promotion_gate=False)


def score(panel_path, digest, bank_path, bank_digest, output):
    panel_ref, bank_ref = bind(panel_path), bind(bank_path)
    require(panel_ref["sha256"] == digest and bank_ref["sha256"] == bank_digest, "Use locked input digests")
    panel, bank = bound(panel_ref), bound(bank_ref)
    require(panel["schema"] == "goal47_regional_timing_train_panel_v1"
            and panel["human_outcomes_opened"] is False, "Original prospective panel required")
    task = bank["task"]
    part = panel["tasks"][task]
    k = int(task[0])
    fixture = bound(part["fixture"])
    indices = set(part["screen_indices"])
    samples = {row["index"]: row for row in fixture["rows"] if row["index"] in indices}
    require(bank["schema"] == "goal47_regional_timing_native_bank_v1" and bank["status"] == "verified"
            and bank["phase"] == "screen" and bank["panel"] == panel_ref and bank["mixing_fraction"] == .5
            and bank["readout_eligible"] is True
            and bank["native_repetitions_per_image"] == 1 and bank["native_data_paths"] == len(samples) == len(indices),
            "A complete independently verified native screen is required")
    reference = load_rows(bank["reference_endpoint"], samples, k)
    candidate = load_rows(bank["candidate_endpoint"], samples, k)
    protocol = bound(panel["protocol"])
    fold = protocol["tasks"][task]["folds"]["source"][0]
    require(fold["train_signature"] == part["train_signature"], "Original TRAIN signature differs")
    old_reg = bound(dict(path=str(REFERENCE), sha256=REFERENCE_SHA))
    archive = archived_endpoints(old_reg["tasks"][task]["endpoints"], task, fold)
    for i in sorted(indices):
        old, a, b = archive[i], reference[i], candidate[i]
        require(a["physical_native_path"] == old["physical_native_path"]
                and all(a[key] == old[key] for key in ("choice", "tie", "timeout"))
                and a["seed"] == b["seed"] and a["slot"] == b["slot"]
                and b["paired_baseline_native_path"] == a["physical_native_path"]
                and a["physical_native_path"] != b["physical_native_path"],
                "Reference output or paired stimulus stream differs")
    original = protocol["dataset"]
    require(bind(original["trials_path"])["sha256"] == original["trials_sha256"], "Human trials digest changed")
    screen, confirm = (set(part[f"{name}_sources"]) for name in ("screen", "confirm"))
    training = set(fold["train_ids"])
    require(not screen & confirm and screen | confirm <= training
            and not training & set(fold["validation_ids"]), "Leaked source panel")
    observed, null_train = [], []
    with Path(original["trials_path"]).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            source = row["source_id"]
            if row["task"] == task and source in training and source not in confirm:
                (observed if source in screen else null_train).append(row)
    expected_cells = {(row["source_id"], row["noise_level"], row["label"]) for row in samples.values()}
    counts = Counter((r["source_id"], float(r["noise_level"]), int(r["true_label_vision"])) for r in observed)
    require(counts == dict.fromkeys(expected_cells, 20)
            and len({r["subject_id"] for r in observed}) == 20
            and len({(r["subject_id"], r["source_id"], r["noise_level"]) for r in observed}) == len(observed),
            "Every screen image requires its 20 original observations")
    target = make_target(observed, k, norms=fold["norms"])
    control = predict_noimage(learn_noimage(null_train, k), [g[0] for g in target.groups])
    groups, matrix_a = count_matrix(reference, samples, k)
    other_groups, matrix_b = count_matrix(candidate, samples, k)
    require(groups == other_groups == target.groups, "Stimulus groups differ")
    result = compare(target, matrix_a, matrix_b, control["matrix"], fold["human_human_margins"],
                     bank["readout_eligible"], FOCAL[task], protocol["tasks"][task]["classes"])
    uncertainty = paired_source_intervals(target, samples, reference, candidate, fold["human_human_margins"], FOCAL[task])
    output = output.resolve()
    require(output.is_relative_to(OUT.resolve()), "Save the fresh score in Goal47 work")
    with state_lock(output):
        require(not output.exists(), "Preserve previous score")
        write_json(output, dict(schema="goal47_direct_choice_screen_result_v1", task=task,
            source=bind(__file__), panel=panel_ref, native_bank=bank_ref, image_paths=len(indices),
            human_observations=len(observed), held_scoring=False, confirmation_scoring=False, actual_repeats_per_image=1,
            changed_native_choices=sum(any(reference[i][field] != candidate[i][field]
                                       for field in ("choice","tie","timeout")) for i in indices),
            status="measured_native_screen", new_behavioral_fits=0, fit_accepted=False, recorded_at=now(),
            paired_source_uncertainty_95=uncertainty, **result))
    print(bind(output))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--panel", required=True, type=Path)
    parser.add_argument("--panel-sha", required=True)
    parser.add_argument("--bank", required=True, type=Path)
    parser.add_argument("--bank-sha", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    score(args.panel, args.panel_sha, args.bank, args.bank_sha, args.output)
