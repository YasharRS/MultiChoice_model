"""Test whether reciprocal Cup/Pear errors recur on the same 92%-noise images."""
from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter, process_time

from tools import audit_goal39_human_image_signal as human
from tools import audit_goal39_image_choice_localization as probe
from tools import goal39_k4_archive as archive
from tools.audit_goal40_k4_global_sensory_signal import partition

import numpy as np
from threadpoolctl import threadpool_limits

from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


OUT = archive.WORK / "pooled_human_fit_20261112_v41"
V40 = archive.WORK / "pooled_human_fit_20261112_v40"
SCHEMA = "goal41_K4_CupPear92_split_half_wrong_rival_v1"
FOCAL = ((2, 3), (3, 2))
NOISE = .92
N_HUMAN = archive.HUMANS_PER_IMAGE
FOLDS = (0, 1, 2)
FILES = {
    "original_human_split": (probe.OUT / "human_image_signal_01.json",
                             "a536c1046234d5325c2326793a619b77cf057b94a2423fe89f6875111e54224a"),
    "protected_R10_focal": (V40 / "k4_jsd_components_01.json",
                            "90045f5d61b2ce74d57a164e0d2ae4e2be4bc9a05ee2fc17a90c9f9756482681"),
    "protected_and_paired_focal": (V40 / "k4_archived_option_support_01.json",
                                   "c286288fda260f1371f6b5cf82767b8aa8c79e9d44225d93ef0d5c16cd5c9e8b"),
}
SOURCES = (Path(__file__), Path(human.__file__), Path(probe.__file__), Path(archive.__file__),
           probe.ROOT / "tools/audit_goal40_k4_global_sensory_signal.py")


def scoped_output(output):
    path = output.resolve()
    require(path.parent == OUT.resolve() and not path.exists(), "Use a new Goal41 output")
    return path


def names(label, rival):
    return f"{archive.CLASSES[label]}_to_{archive.CLASSES[rival]}"


def protected_counts(refs):
    r10 = read(checked(refs["protected_R10_focal"]))
    archive_pair = read(checked(refs["protected_and_paired_focal"]))
    require(r10["held_outcomes_read"] is False and archive_pair["held_outcomes_read"] is False
            and r10["focal_counts_and_original_inner_blocks_reconciled"] is True
            and archive_pair["images"] == archive.TRAIN_IMAGES, "Exact archived focal scope required")
    result = {}
    for label, rival in FOCAL:
        source, choice = (archive.CLASSES[index] for index in (label, rival))
        direct, = [row for row in r10["focal_cells"] if row["class_name"] == source]
        paired, = [row for row in archive_pair["metrics"]["focal"] if row["stimulus"] == source]
        require(direct["noise"] == paired["noise"] == NOISE
                and direct["focal_rival"] == paired["response"] == choice
                and direct["images"] == paired["images"] == 28
                and direct["human_observations"] == 28 * N_HUMAN and direct["native_paths"] == 280
                and direct["human_counts"][rival] == paired["human_trials"]
                and direct["human_focal_rival_by_inner_source_block"] == paired["human_by_source_group"]
                and direct["native_counts"][rival] == paired["protected_paths"] == 0
                and direct["native_focal_rival_by_inner_source_block"] == [0, 0, 0]
                and paired["candidate_paths"] == 0 and paired["images_where_candidate_added_rival"] == 0,
                "Archived reciprocal human counts and observed native zeros do not reconcile")
        result[names(label, rival)] = dict(images=28, human_reciprocal_choices=paired["human_trials"],
            human_reciprocal_choices_by_group=paired["human_by_source_group"],
            human_wrong_total=direct["human_observations"] - direct["human_counts"][label],
            protected_R10_paths=direct["native_paths"], protected_R10_reciprocal=paired["protected_paths"],
            paired_candidate_reciprocal=paired["candidate_paths"])
    return result


def original_design(refs):
    protocol = read(archive.bound(refs["protocol"], archive.PROTOCOL_SHA256))
    inspection = read(checked(refs["inspection"]))
    features = inspection["features"]
    samples = features["samples"]
    fold = protocol["tasks"][archive.TASK]["folds"]["source"][0]
    train = set(fold["train_ids"])
    ids = np.asarray([i for i, row in enumerate(samples) if row["source_id"] in train])
    require(inspection["status"] == "verified_inputs_no_fit" and inspection["task"] == archive.TASK
            and tuple(features["classes"]) == archive.CLASSES and len(samples) == archive.IMAGES
            and features["case_identity"]["checkpoint_sha256"] == archive.CHECKPOINT_SHA256
            and fold["fold"] == 0 and fold["train_signature"] == archive.TRAIN_SIGNATURE
            and fold["train_rows"] == archive.TRAIN_IMAGES * N_HUMAN
            and not train & set(fold["validation_ids"])
            and refs["trials"]["sha256"] == protocol["dataset"]["trials_sha256"],
            "The original protected ownTRAIN design differs")
    labels, noise, cells, inner, allowed, shuffled = partition(samples, ids, protocol)
    sources = np.asarray([samples[i]["source_id"] for i in ids])
    focal = [np.flatnonzero((labels == label) & (noise == NOISE)) for label, _ in FOCAL]
    require(all(len(indices) == 28 and set(inner[indices]) == set(FOLDS) for indices in focal)
            and shuffled.shape == (1 + probe.PERMUTATIONS, len(ids))
            and np.array_equal(shuffled[0], np.arange(len(ids))),
            "Expected exact 28+28 original .92 images and original source-profile shuffles")
    return ids, sources, labels, noise, cells, inner, allowed, shuffled, focal


def split_orders():
    rng = np.random.default_rng(probe.SEED)
    return [rng.permutation(N_HUMAN).tolist() for _ in range(human.SPLITS)]


def register(output):
    output = scoped_output(output)
    start = process_time()
    refs = {key: bind(path) for key, (path, _) in FILES.items()}
    require(all(refs[key]["sha256"] == sha for key, (_, sha) in FILES.items()),
            "Original human split and protected focal evidence changed")
    previous = read(checked(refs["original_human_split"]))
    old_lock = read(checked(previous["registration"]))
    require(previous["schema"] == human.SCHEMA and previous["status"] == "ownTRAIN_human_split_signal_complete"
            and previous["held_outcomes_read"] is False and old_lock["source"] == bind(human.__file__)
            and old_lock["splits"] == human.SPLITS == 20 and old_lock["split_seed"] == probe.SEED == 0
            and old_lock["pseudo_wrong"] == human.PSEUDO_WRONG == 5.
            and old_lock["pseudo_trials"] == human.PSEUDO_TRIALS == 10.
            and old_lock["permutations"] == probe.PERMUTATIONS == 499,
            "The original human split-half design changed")
    diagnostic = read(checked(old_lock["diagnostic"]))
    task = diagnostic["tasks"][archive.TASK]
    require(diagnostic["status"] == "ownTRAIN_image_association_complete"
            and diagnostic["held_outcomes_read"] is False
            and task["provenance"]["protocol"] == old_lock["protocol"]
            and task["provenance"]["trials"] == old_lock["trials"]
            and task["provenance"]["train_signature"] == archive.TRAIN_SIGNATURE,
            "Original K4 trial and design identities differ")
    refs.update(human_split_registration=previous["registration"], protocol=old_lock["protocol"],
                trials=old_lock["trials"], inspection=task["provenance"]["source_inspection"])
    ids, sources, _, _, _, inner, _, _, focal = original_design(refs)
    support = protected_counts(refs)
    stimuli = {names(label, rival): dict(indices=ids[positions].tolist(),
              sources=sources[positions].tolist(), groups=inner[positions].tolist())
              for (label, rival), positions in zip(FOCAL, focal, strict=True)}
    return save_new(output, dict(schema=SCHEMA, status="locked_before_targets", inputs=refs,
        source_files=[bind(path) for path in SOURCES], task=archive.TASK, context="source_0",
        original_train_signature=archive.TRAIN_SIGNATURE, original_images=archive.TRAIN_IMAGES,
        focal_images=56, original_human_rows=archive.TRAIN_IMAGES * N_HUMAN, focal_human_rows=56 * N_HUMAN,
        stimuli=stimuli, protected_aggregate_count_check=support,
        halves=split_orders(), seed=probe.SEED, shuffles=probe.PERMUTATIONS, pseudo_wrong=human.PSEUDO_WRONG,
        target="Among wrong human choices, was the response the reciprocal rival? True cup at .92 has "
               "pear as the reciprocal alternative; true pear at .92 has cup as the reciprocal alternative.",
        contrast="Original complementary-source same-class same-noise prior versus a same-image estimate "
                 "from the other participant half shrunk by five pseudo-wrong choices. The direction never "
                 "uses the target half for fitting. Binary two-option Brier, weighted by wrong-response "
                 "count, normalized per half direction and group before averaging.",
        shuffling="Reuse the 499 fixed whole five-noise source-profile permutations within original true "
                  "class and source fold. Only the target half is shuffled; all focal scoring stays at .92.",
        primary_gate="Pooled reciprocal gain positive overall and in all three groups, one-sided shuffled "
                     "tail <= .05. Separate directional claims require positive overall and all three group "
                     "gains with Holm-adjusted tail <= .05 across the two directions. A pooled pass cannot "
                     "promote a direction that fails its own gate.",
        interpretive_limit="Same-image human→human diagnostic in the original cohort. A pass licenses only "
                           "a separately registered outcome-blind sensory check. It neither selects a "
                           "connector nor changes Wang.",
        targets_opened=False, held_outcomes_allowed=False, new_native_paths=0, raw_human_uploaded=False,
        registration_process_seconds=process_time()-start, recorded_at=now()))


def probability(prediction, label, rival):
    wrong = prediction.sum(-1) - prediction[..., label]
    return np.divide(prediction[..., rival], wrong,
                     out=np.full_like(wrong, 1. / (len(archive.CLASSES)-1)), where=wrong > 1e-12)


def errors(learn, target, labels, cells, inner, shuffled, focal):
    prior, candidate = human.predictions(learn, labels, cells, inner)
    baseline, experiment, masses = [], [], []
    for (label, rival), positions in zip(FOCAL, focal, strict=True):
        observed = target[shuffled[:, positions]] / (N_HUMAN // 2)
        wrong = observed.sum(-1) - observed[..., label]
        reciprocal = probability(observed, label, rival)
        p = probability(prior[positions], label, rival)
        q = probability(candidate[positions], label, rival)
        baseline.append(2 * (p - reciprocal)**2 * wrong)
        experiment.append(2 * (q - reciprocal)**2 * wrong)
        masses.append(wrong)
    return baseline, experiment, masses


def summarize(values):
    brier_prior, brier_image = values.mean(0)[0, 0, :]
    gains = (values[..., 0] - values[..., 1]).mean(0)
    pooled = gains[0, 0]
    return dict(class_noise_Brier=float(brier_prior), same_image_Brier=float(brier_image),
                gain=float(pooled), fold_gains=gains[0, 1:].tolist(),
                positive_half_directions=int(np.count_nonzero(values[:, 0, 0, 0] > values[:, 0, 0, 1])),
                half_directions=len(values), null_q95=float(np.quantile(gains[1:, 0], .95)),
                permutation_tail=float((1 + np.count_nonzero(gains[1:, 0] >= pooled)) / len(gains)))


def evaluate(choices, labels, cells, inner, shuffled, focal, orders):
    focal_groups = np.concatenate([inner[pos] for pos in focal])
    targets = ("pooled", *(names(*pair) for pair in FOCAL))
    output = {name: [] for name in targets}
    for order in orders:
        a = choices[order[:10]].sum(0)
        b = choices[order[10:]].sum(0)
        for learn, target in ((a, b), (b, a)):
            errors_prior, errors_image, wrong = errors(learn, target, labels, cells, inner, shuffled, focal)
            for slot, name in enumerate(targets):
                if slot == 0:
                    e, f, w = (np.concatenate(values, axis=1) for values in (errors_prior, errors_image, wrong))
                    group = focal_groups
                else:
                    e, f, w = (values[slot-1] for values in (errors_prior, errors_image, wrong))
                    group = inner[focal[slot-1]]
                scores = []
                for use in (np.ones(len(group), dtype=bool), *(group == i for i in FOLDS)):
                    total = w[:, use].sum(1)
                    require((total > 0.).all(), "A focal source group has no wrong-response mass in a half")
                    scores.append(np.column_stack((e[:, use].sum(1) / total, f[:, use].sum(1) / total)))
                output[name].append(np.stack(scores, axis=1))
    result = {name: summarize(np.asarray(rows)) for name, rows in output.items()}
    prior_adjusted = 0.
    for rank, name in enumerate(sorted(targets[1:], key=lambda key: result[key]["permutation_tail"])):
        row = result[name]
        prior_adjusted = max(prior_adjusted, min(1., (2-rank)*row["permutation_tail"]))
        row["Holm_tail_across_directions"] = float(prior_adjusted)
        row["supports_direction"] = min(row["gain"], *row["fold_gains"]) > 0. and prior_adjusted <= .05
    pooled = result["pooled"]
    pooled["supports_pooled"] = min(pooled["gain"], *pooled["fold_gains"]) > 0. and pooled["permutation_tail"] <= .05
    return result


def run(registration, digest, output):
    output = scoped_output(output)
    start, wall = process_time(), perf_counter()
    reference = bind(registration)
    lock = read(archive.bound(reference, digest))
    require(lock["schema"] == SCHEMA and lock["status"] == "locked_before_targets"
            and lock["source_files"] == [bind(path) for path in SOURCES]
            and lock["halves"] == split_orders() and lock["targets_opened"] is False
            and lock["held_outcomes_allowed"] is False and lock["original_train_signature"] == archive.TRAIN_SIGNATURE
            and lock["shuffles"] == probe.PERMUTATIONS and lock["pseudo_wrong"] == human.PSEUDO_WRONG,
            "Use the exact prospective focal split-half registration")
    opened = False
    try:
        with reserve(archive.WORK / "cpu_fit_slots", timeout=30), threadpool_limits(limits=1):
            refs = lock["inputs"]
            support = protected_counts(refs)
            require(support == lock["protected_aggregate_count_check"], "Focal archived counts changed")
            ids, sources, labels, noise, cells, inner, train, shuffled, focal = original_design(refs)
            for pair, positions in zip(FOCAL, focal, strict=True):
                expected = lock["stimuli"][names(*pair)]
                require(ids[positions].tolist() == expected["indices"] and sources[positions].tolist() == expected["sources"]
                        and inner[positions].tolist() == expected["groups"], "Original focal order changed")
            opened = True
            choices = human.responses(checked(refs["trials"]), archive.TASK, ids, sources, noise, labels, train)
            require(choices.shape == (20, 560, 4), "Expected all original ownTRAIN human choice rows")
            for (label, rival), positions in zip(FOCAL, focal, strict=True):
                totals = choices[:, positions].sum((0,1))
                row = support[names(label, rival)]
                require(totals[rival] == row["human_reciprocal_choices"]
                        and totals.sum()-totals[label] == row["human_wrong_total"]
                        and [int(choices[:, positions[inner[positions] == fold], rival].sum()) for fold in FOLDS]
                        == row["human_reciprocal_choices_by_group"], "Focal human reciprocal counts differ from prior")
            result = evaluate(choices, labels, cells, inner, shuffled, focal, lock["halves"])
        return save_new(output, dict(schema=SCHEMA, status="ownTRAIN_focal_human_split_complete",
            registration=reference, source=bind(__file__), task=archive.TASK, context="source_0",
            ownTRAIN_images=560, ownTRAIN_human_rows=11200, focal_images=56, focal_human_rows=1120,
            archived_protected_counts_reconciled=support, metrics=result,
            qualifying_directions=[name for name, row in result.items() if row.get("supports_direction") is True],
            ownTRAIN_targets_opened=True, held_outcomes_read=False, new_native_paths=0, model_promoted=False,
            human_fit_accepted=False, process_seconds=process_time()-start,
            wall_seconds=perf_counter()-wall, recorded_at=now()))
    except Exception as error:
        save_new(output, dict(schema=SCHEMA, status="execution_failed", registration=reference,
            source=bind(__file__), error_type=type(error).__name__, error=str(error),
            ownTRAIN_targets_opened=opened, held_outcomes_read=False, new_native_paths=0,
            process_seconds=process_time()-start, wall_seconds=perf_counter()-wall, recorded_at=now()))
        raise


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    lock = actions.add_parser("register")
    execute = actions.add_parser("run")
    for action in (lock, execute):
        action.add_argument("--output", type=Path, required=True)
    execute.add_argument("--registration", type=Path, required=True)
    execute.add_argument("--sha256", required=True)
    args = parser.parse_args()
    print(register(args.output) if args.action == "register" else run(args.registration, args.sha256, args.output))

