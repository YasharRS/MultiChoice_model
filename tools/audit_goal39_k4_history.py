"""Test one causal prior-trial sensory effect within original K4 ownTRAIN."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
from pathlib import Path
from time import process_time

from tools import audit_goal39_image_choice_localization as probe
from tools import goal39_k4_archive as archive
from tools.audit_goal39_k4_w0_choice_support import jsd, save_new
from tools.cpu_fit_slots import reserve

import numpy as np
from scipy.optimize import brentq


SCHEMA = "goal39_k4_frozen_sensory_history_v1"
OUT = probe.OUT
K = len(archive.CLASSES)
CELLS = K * len(archive.LEVELS)
PERMUTATIONS = 199
PSEUDO = .5
RIDGE = .01
BOUND = float(np.log(2.))
TOL = 1e-12
ROOT = Path(__file__).resolve().parents[1]


def inputs():
    return {
        "inspection": archive.reference(probe.WORK / "pooled_human_fit_20261111_v37/K4_dual_input_inspection_01.json"),
        "original_folds": archive.reference(probe.WORK / "pooled_human_fit_20261111_v38/reporting_original_folds_registration_01.json"),
        "chronology_audit": archive.reference(ROOT / "research/HUMAN_HETEROGENEITY_AUDIT_20261101.json"),
    }


def code():
    paths = (__file__, archive.__file__, probe.__file__, ROOT / "behavioral/audit.py",
             ROOT / "behavioral/research/human_spike_bridge.py",
             ROOT / "tools/audit_goal39_k4_w0_choice_support.py")
    return [archive.reference(Path(path)) for path in paths]


def lock(output):
    refs = inputs()
    original = archive.read(archive.bound(refs["original_folds"]))
    chronology = archive.read(archive.bound(refs["chronology_audit"]))
    archive.require(chronology["task_summaries"][archive.TASK]["chronology"]["provenance_counts"]
                    == {"explicit_trialOrder": 14400}, "An explicit K4 order is required")
    save_new(output, dict(
        schema=SCHEMA, status="locked_before_history_scoring", task=archive.TASK,
        source=code(), inputs=refs, trials=original["trials"], protocol=original["protocol"],
        scope="Original source_0 ownTRAIN. Only the choice endpoint. No held human or native endpoints.",
        history="Use the preceding displayed image only when its original trial index is exactly one lower "
                "in the same subject and source block. Both current and preceding stimuli must be in the "
                "same side of the current source partition. Never relink across omitted trials or blocks. "
                "Prior category is the unique winner of the preceding image's frozen visual-TRAIN W0 "
                "mean input Hz over its physical 30 bins. Zero/tie/no eligible predecessor leaves no prior. "
                "Do not use the preceding human choice or true category to generate history.",
        folds="Cross the original hash-balanced three-way inner source assignment with the same three-way "
              "deterministic participant assignment. Each current trial is evaluated exactly once. "
              "Learn using only rows outside both validation groups. Keep all five noises of a source together.",
        estimation="Class/noise choice base rate with half-trial smoothing. Fit one bounded signed scalar "
                   "to the conditional wrong choices with an L2 penalty on mean negative log likelihood. "
                   "Add that coefficient to the previous sensory winner's rival logit. The reference "
                   "probability of a correct response is held exactly fixed for this diagnostic. "
                   "This classifier is never a native input or an accepted fit.",
        permutations=PERMUTATIONS, seed=0, pseudo_count=PSEUDO, ridge=RIDGE, beta_bounds=[-BOUND, BOUND],
        null="Refit each of 199 within-split circular rotations of available prior ranks, restricted to "
             "the same subject, block and current class/noise, retaining missing history and current choices. "
             "This preserves local rank counts and is a matched shuffled-history screen, not a general causal test.",
        endpoint="Pooled ownTRAIN cross-validated conditional wrong-option Brier gain over no history. "
                 "Report each source/subject fold, empirical shuffled tail and all-row choice guards.",
        qualification="Positive pooled and all three source-group conditional Brier gains, all nine coefficients "
                      "have one nonzero sign, and one-sided shuffled-history p<=.05. Both pooled image and "
                      "class/noise choice JSD, class/noise accuracy MAE and max pooled response bias "
                      "must not increase. Native acceptance still requires actual matched Wang trials.",
        native_runs=0, held_outcomes_allowed=False,
        recorded_at=datetime.now(timezone.utc).isoformat(),
    ))


def evidence(lock_record):
    refs = lock_record["inputs"]
    inspection = archive.read(archive.bound(refs["inspection"]))
    protocol = archive.read(archive.bound(lock_record["protocol"], archive.PROTOCOL_SHA256))
    features = inspection["features"]
    samples = features["samples"]
    fold = protocol["tasks"][archive.TASK]["folds"]["source"][0]
    train = set(fold["train_ids"])
    ids = np.array([i for i, sample in enumerate(samples) if sample["source_id"] in train])
    archive.require(inspection["status"] == "verified_inputs_no_fit"
                    and inspection["protocol"] == lock_record["protocol"]
                    and protocol["dataset"]["trials_sha256"] == lock_record["trials"]["sha256"]
                    and fold["train_signature"] == archive.TRAIN_SIGNATURE
                    and not train & set(fold["validation_ids"])
                    and len(ids) == archive.TRAIN_IMAGES
                    and len(samples) == archive.IMAGES
                    and tuple(features["classes"]) == archive.CLASSES
                    and features["case_identity"]["checkpoint_sha256"] == archive.CHECKPOINT_SHA256
                    and features["baseline_scale95"] == archive.SCALE95
                    and features["native_gain"] == archive.GAIN
                    and features["original_visual_evidence_reproduced"] is True
                    and features["original_clean_scale_reproduced"] is True,
                    "Original K4 TRAIN partition or frozen W0 provenance differs")
    manifest = archive.bound(features["fixed_basis_manifest"])
    mapping_path = archive.bound(features["fixed_visual_mapping"], archive.MAPPING_SHA256)
    capsule = archive.FrozenCaseEvidenceCapsule(manifest.parent, features["fixed_basis_manifest"]["sha256"],
                                               archive.TASK, archive.CHECKPOINT_SHA256)
    case = capsule.cases["causal-kernel"]
    archive.require(capsule.manifest["identity"] == features["case_identity"]
                    and case["mapping_sha256"] == archive.MAPPING_SHA256
                    and case["positive_scale95"] == archive.SCALE95
                    and capsule.bound(case["mapping_relative_path"], archive.MAPPING_SHA256) == mapping_path
                    and [{key: row[key] for key in archive.SOURCE_FIELDS}
                         for row in capsule.samples["test_noisy"]] == samples,
                    "Protected W0 capsule differs from the verified image order")
    phi = np.load(archive.bound(features["phi"], archive.PHI_SHA256), mmap_mode="r", allow_pickle=False)
    raw = capsule.arrays["causal-kernel"]["test_noisy"][ids]
    with np.load(mapping_path, allow_pickle=False) as mapping:
        np.testing.assert_allclose(np.maximum(phi[ids] @ mapping["weights"], 0.), raw,
                                   rtol=1e-10, atol=1e-10)
    lengths = np.asarray(features["lengths_s"])
    physical = np.diff(np.rint(np.linspace(50., 1050., 31) / .1) * .1) / 1000.
    np.testing.assert_array_equal(lengths, physical)
    hz = np.average(raw * capsule.gain_hz("causal-kernel", archive.GAIN), axis=1, weights=lengths)
    archive.require(np.isfinite(hz).all() and (hz >= 0.).all(), "Invalid frozen input rates")
    largest = hz.max(1)
    unique = (np.abs(hz - largest[:, None]) <= TOL).sum(1) == 1
    winners = np.where(unique & (largest > TOL), hz.argmax(1), -1)
    return train, {int(i): (samples[i], int(winner)) for i, winner in zip(ids, winners, strict=True)}


def read_trials(path, train_sources, stimuli):
    chronological = {}
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["task"] != archive.TASK or row["source_id"] not in train_sources:
                continue
            image = int(row["vision_sample_index"])
            sample, _ = stimuli[image]
            person, block = row["subject_id"], int(row["block"])
            source_file, order = row["source_file"], int(row["trial_in_block"])
            key = (person, block, source_file, order)
            label, choice = int(row["true_label_vision"]), int(row["choice_vision"])
            noise = float(row["noise_level"])
            archive.require(row["source_context_valid"] == row["valid_choice"] == "True"
                            and row["trial_order_provenance"] == "explicit_trialOrder"
                            and row["historical_chronology_known"] == "True"
                            and row["preprocess_record_role"] == "canonical"
                            and sample["source_id"] == row["source_id"] and sample["label"] == label
                            and sample["noise_level"] == noise and 0 <= choice < K
                            and row["trial_id"] == f"{person}:block{block}:trial{order}"
                            and person and source_file and block > 0 and order > 0 and key not in chronological
                            and (person, image) not in seen, "Human chronology, choice or stimulus alignment differs")
            seen.add((person, image))
            chronological[key] = dict(subject_id=person, source_id=row["source_id"], true_label_vision=label,
                                      noise=noise, image=image, choice=choice)
    people = {person for person, _ in seen}
    archive.require(len(people) == archive.HUMANS_PER_IMAGE
                    and len(seen) == len(people) * len(stimuli)
                    and Counter(x for _, x in seen) == {i: len(people) for i in stimuli},
                    "Every original ownTRAIN image needs twenty original participant observations")
    rows, predecessor, group = [], [], []
    for key, row in sorted(chronological.items()):
        previous = chronological.get((*key[:-1], key[-1] - 1))
        rows.append(row)
        predecessor.append(-1 if previous is None else previous["image"])
        group.append(key[:3])
    return rows, np.array(predecessor), group


def select_rank(previous, allowed_images, winners):
    return np.array([winners[i] if i in allowed_images else -1 for i in previous], dtype=int)


def grouped_rotations(indices, groups, cells, ranks):
    strata = defaultdict(list)
    for local, original in enumerate(indices):
        if ranks[local] >= 0:
            strata[groups[original], int(cells[original])].append(local)
    return [np.array(group) for group in strata.values()
            if len(group) > 1 and len(set(ranks[group])) > 1]


def rotate(ranks, strata, rng):
    result = ranks.copy()
    for group in strata:
        result[group] = np.roll(ranks[group], rng.integers(len(group)))
    return result


def fit_beta(p, previous, choices, labels):
    wrong = choices != labels
    active = np.flatnonzero(wrong & (previous >= 0) & (previous != labels))
    archive.require(len(active) > 0, "No applicable known-history wrong choices in an inner training fold")
    q = p[active, previous[active]]
    chose_previous = choices[active] == previous[active]

    def derivative(beta):
        multiplier = np.exp(beta)
        predicted = multiplier * q / (1. + (multiplier - 1.) * q)
        return (predicted - chose_previous).sum() / wrong.sum() + RIDGE * beta

    if derivative(-BOUND) >= 0.:
        return -BOUND
    if derivative(BOUND) <= 0.:
        return BOUND
    return float(brentq(derivative, -BOUND, BOUND, xtol=TOL))


def adjusted(p, beta, previous, labels):
    result = p.copy()
    active = np.flatnonzero((previous >= 0) & (previous != labels))
    result[active, previous[active]] *= np.exp(beta)
    result /= result.sum(1, keepdims=True)
    return result


def conditional_loss(q, choices, labels):
    wrong = np.flatnonzero(choices != labels)
    return (np.square(q[wrong]).sum(1) + 1. - 2. * q[wrong, choices[wrong]]).sum()


def score(rows, previous, groups, stimuli):
    winners = {idx: value[1] for idx, value in stimuli.items()}
    source_groups = probe.inner_assignment(rows, "source", K)
    subject_groups = probe.inner_assignment(rows, "subject", K)
    image_ids = np.array([row["image"] for row in rows])
    labels = np.array([row["true_label_vision"] for row in rows])
    choices = np.array([row["choice"] for row in rows])
    cells = labels * len(archive.LEVELS) + np.array([archive.LEVELS.index(row["noise"]) for row in rows])
    sf = np.array([source_groups[row["source_id"]] for row in rows])
    pf = np.array([subject_groups[row["subject_id"]] for row in rows])
    split_gains = []
    gain_null = np.zeros(PERMUTATIONS)
    actual = np.eye(K)[choices]
    base = np.zeros_like(actual)
    candidate = np.zeros_like(actual)
    held_coverage = np.zeros(len(rows), dtype=int)
    n_wrong = int(np.count_nonzero(choices != labels))
    rng = np.random.default_rng(0)
    fold_details = []
    for source_fold in range(3):
        for person_fold in range(3):
            learn = np.flatnonzero((sf != source_fold) & (pf != person_fold))
            evaluate = np.flatnonzero((sf == source_fold) & (pf == person_fold))
            held_coverage[evaluate] += 1
            archive.require(set(image_ids[learn]).isdisjoint(image_ids[evaluate]), "Leaked image identity")
            counts = np.full((CELLS, K), PSEUDO)
            np.add.at(counts, (cells[learn], choices[learn]), 1.)
            base_prob = counts / counts.sum(1, keepdims=True)
            correct = np.zeros_like(base_prob)
            correct[np.arange(CELLS), np.arange(CELLS) // len(archive.LEVELS)] = 1.
            conditional = base_prob * (1. - correct)
            p_error = conditional.sum(1, keepdims=True)
            conditional /= p_error
            q_learn, q_eval = conditional[cells[learn]], conditional[cells[evaluate]]
            tr_label, ev_label = labels[learn], labels[evaluate]
            tr_choice, ev_choice = choices[learn], choices[evaluate]
            train_rank = select_rank(previous[learn], set(image_ids[learn]), winners)
            eval_rank = select_rank(previous[evaluate], set(image_ids[evaluate]), winners)
            beta = fit_beta(q_learn, train_rank, tr_choice, tr_label)
            history = adjusted(q_eval, beta, eval_rank, ev_label)
            base_loss = conditional_loss(q_eval, ev_choice, ev_label)
            gain = float(base_loss - conditional_loss(history, ev_choice, ev_label))
            fold_wrong = int(np.count_nonzero(ev_choice != ev_label))
            archive.require(fold_wrong > 0, "Missing ownTRAIN wrong choices in a held inner cell")
            base[evaluate] = base_prob[cells[evaluate]]
            candidate[evaluate] = history * p_error[cells[evaluate]]
            candidate[evaluate, ev_label] = base[evaluate, ev_label]
            train_strata = grouped_rotations(learn, groups, cells, train_rank)
            eval_strata = grouped_rotations(evaluate, groups, cells, eval_rank)
            archive.require(train_strata and eval_strata, "No eligible matched history shuffle stratum")
            for j in range(PERMUTATIONS):
                tr_rank = rotate(train_rank, train_strata, rng)
                ev_rank = rotate(eval_rank, eval_strata, rng)
                shuffled_beta = fit_beta(q_learn, tr_rank, tr_choice, tr_label)
                shuffled = adjusted(q_eval, shuffled_beta, ev_rank, ev_label)
                gain_null[j] += base_loss - conditional_loss(shuffled, ev_choice, ev_label)
            split_gains.append((source_fold, gain, fold_wrong))
            fold_details.append(dict(
                source_fold=source_fold, participant_fold=person_fold, fit_rows=len(learn),
                evaluation_rows=len(evaluate), evaluation_wrong_choices=fold_wrong,
                fit_rows_with_history=int(np.count_nonzero(train_rank >= 0)),
                evaluation_rows_with_history=int(np.count_nonzero(eval_rank >= 0)),
                evaluation_wrong_with_competing_history=int(np.count_nonzero(
                    (ev_choice != ev_label) & (eval_rank >= 0) & (eval_rank != ev_label))),
                train_rotatable_strata=len(train_strata), evaluation_rotatable_strata=len(eval_strata),
                coefficient=beta, conditional_wrong_brier_gain=gain / fold_wrong))
    archive.require((held_coverage == 1).all(), "Every original ownTRAIN row must be evaluated once")
    np.testing.assert_allclose(candidate.sum(1), 1., rtol=0., atol=TOL)
    np.testing.assert_array_equal((candidate * np.eye(K)[labels]).sum(1),
                                  (base * np.eye(K)[labels]).sum(1))

    def summarize(pred):
        _, image = np.unique(image_ids, return_inverse=True)
        image_pred = np.zeros((len(stimuli), K))
        image_actual = np.zeros_like(image_pred)
        np.add.at(image_pred, image, pred)
        np.add.at(image_actual, image, actual)
        cell_pred = np.stack([pred[cells == cell].mean(0) for cell in range(CELLS)])
        cell_actual = np.stack([actual[cells == cell].mean(0) for cell in range(CELLS)])
        correct_col = np.arange(CELLS) // len(archive.LEVELS)
        accuracy_error = np.abs(cell_pred - cell_actual)[np.arange(CELLS), correct_col]
        return dict(
            image_choice_jsd=float(jsd(image_actual / archive.HUMANS_PER_IMAGE,
                                       image_pred / archive.HUMANS_PER_IMAGE).mean()),
            class_noise_choice_jsd=float(jsd(cell_actual, cell_pred).mean()),
            class_noise_accuracy_mae=float(accuracy_error.mean()),
            max_pooled_response_bias=float(np.abs(pred.mean(0) - actual.mean(0)).max()))

    pooled = float(sum(gain for _, gain, _ in split_gains) / n_wrong)
    by_source = [float(sum(gain for fold, gain, _ in split_gains if fold == s)
                       / sum(n for fold, _, n in split_gains if fold == s)) for s in range(3)]
    null = gain_null / n_wrong
    tail = float((1 + (null >= pooled - TOL).sum()) / (1 + PERMUTATIONS))
    reference, history = summarize(base), summarize(candidate)
    signs = {int(np.sign(row["coefficient"])) for row in fold_details}
    gates = dict(pooled_conditional_improvement=pooled > TOL,
                 all_source_groups_positive=min(by_source) > TOL,
                 coefficient_sign_consistent=len(signs) == 1 and 0 not in signs,
                 passes_shuffled_control=tail <= .05,
                 **{f"no_regression_{key}": history[key] <= value + TOL for key, value in reference.items()})
    return dict(ownTRAIN_rows=len(rows), ownTRAIN_images=len(stimuli), wrong_choices=n_wrong,
                actual_adjacent_ownTRAIN_rows=int((previous >= 0).sum()),
                evaluation_rows_with_history=sum(x["evaluation_rows_with_history"] for x in fold_details),
                evaluation_wrong_with_competing_history=sum(x["evaluation_wrong_with_competing_history"]
                                                            for x in fold_details),
                pooled_conditional_brier_gain=pooled, conditional_brier_gain_by_source_fold=by_source,
                shuffled_gain_q95=float(np.quantile(null, .95)), shuffled_tail=tail,
                no_history=reference, history=history, folds=fold_details, gates=gates,
                qualifies_bounded_native_followup=all(gates.values()))


def run(registration, digest, output):
    archive.require(output.resolve().parent == OUT.resolve() and not output.exists(),
                    "Use a fresh Goal 39 report path")
    ref = archive.reference(registration)
    record = archive.read(archive.bound(ref, digest))
    archive.require(record["schema"] == SCHEMA and record["status"] == "locked_before_history_scoring"
                    and record["source"] == code() and record["inputs"] == inputs()
                    and record["held_outcomes_allowed"] is False, "Exact prospectively locked experiment required")
    with reserve(probe.WORK / "cpu_fit_slots", timeout=120):
        start = process_time()
        train_sources, stimuli = evidence(record)
        rows, previous, groups = read_trials(archive.bound(record["trials"]), train_sources, stimuli)
        result = score(rows, previous, groups, stimuli)
        charged = process_time() - start
    save_new(output, dict(schema=SCHEMA, status="ownTRAIN_history_screen_complete",
                          registration=ref, result=result, process_cpu_seconds=charged,
                          held_outcomes_read=False, native_runs=0, raw_human_upload=False,
                          recorded_at=datetime.now(timezone.utc).isoformat()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    register_parser = sub.add_parser("register")
    run_parser = sub.add_parser("run")
    run_parser.add_argument("--registration", type=Path, required=True)
    run_parser.add_argument("--sha256", required=True)
    for item in (register_parser, run_parser):
        item.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "register":
        lock(args.output)
    else:
        run(args.registration, args.sha256, args.output)
    print(archive.reference(args.output))
