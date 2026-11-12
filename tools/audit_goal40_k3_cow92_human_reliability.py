"""Measure reproducibility of human wrong-option identity on original Cow92 TRAIN sources."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from time import perf_counter, process_time

from tools import audit_goal39_human_image_signal as human
from tools import audit_goal40_k3_regional_onset as scope

import numpy as np
from threadpoolctl import threadpool_limits

from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


probe = human.probe
SCHEMA = "goal40_K3_Cow92_human_rival_reliability_v1"
PREVIOUS = probe.OUT / "human_image_signal_01.json"
ONSET_LOCK = scope.OUT / "k3_regional_onset_registration_01.json"
ONSET_SHA = "15fe7a6f554a74f1880fc458946867784a32be9211e85494d5b7a1015694ccdc"
FOCAL_REPORT = scope.OUT / "k3_jsd_components_01.json"
FOCAL_SHA = "cf65389640867271d2f05d88e42be08eaf8b5bb06fe1d7a6bcaebe5755cf4542"
SOURCE_FILES = (Path(__file__), *(Path(module.__file__) for module in
    (human, probe, scope, scope.protected)))


def original_groups(sources, labels, noise, inner):
    groups = defaultdict(list)
    for source in sorted(set(sources)):
        rows = np.flatnonzero(sources == source)
        rows = rows[np.argsort(noise[rows])]
        require(tuple(noise[rows]) == probe.LEVELS and len(set(labels[rows])) == len(set(inner[rows])) == 1,
                "All five noise versions must remain in the original source profile")
        groups[int(labels[rows[0]]), int(inner[rows[0]])].append(rows)
    require(len(groups) == 9 and min(map(len, groups.values())) >= 2, "Original inner profile blocks required")
    return list(groups.values())


def select(refs):
    ids, sources, labels, noise, cells, inner, allowed = scope.stimulus_rows(refs["protocol"], refs["worker"])
    require(scope.protected.CLASSES == ("cow", "dog", "horse"), "Expected original choice order")
    focal = np.flatnonzero((labels == 0) & (noise == .92))
    require(len(focal) == len(set(sources[focal])) == 28 and set(inner[focal]) == {0,1,2},
            "Expected all 28 original Cow92 sources")
    return ids, sources, labels, noise, cells, inner, allowed, focal


def register(output):
    scope.source_scope(output)
    start = process_time()
    old = bind(PREVIOUS)
    previous = read(checked(old))
    old_lock = read(checked(previous["registration"]))
    scope_ref = bind(ONSET_LOCK)
    require(scope_ref["sha256"] == ONSET_SHA, "Original outcome-blind source lock differs")
    parent = read(checked(scope_ref))
    focal = bind(FOCAL_REPORT)
    require(focal["sha256"] == FOCAL_SHA and previous["schema"] == human.SCHEMA
            and not previous["held_outcomes_read"] and not old_lock["held_outcomes_allowed"]
            and parent["inputs"]["protocol"] == old_lock["protocol"]
            and parent["inputs"]["trials"] == old_lock["trials"]
            and old_lock["splits"] == human.SPLITS == 20 and old_lock["split_seed"] == 0
            and old_lock["pseudo_wrong"] == human.PSEUDO_WRONG == 5.
            and old_lock["permutations"] == probe.PERMUTATIONS == 499,
            "Must reuse original ownTRAIN split, targets, prior and permutation policy")
    refs = dict(previous=old, prior_registration=previous["registration"], scope=scope_ref, focal_motivation=focal,
                protocol=old_lock["protocol"], trials=old_lock["trials"], worker=parent["inputs"]["worker"])
    ids, sources, _, _, _, inner, _, focal_ids = select(refs)
    return save_new(output, dict(schema=SCHEMA, status="locked_before_scoring", sources=[bind(p) for p in SOURCE_FILES],
        inputs=refs, ownTRAIN_signature=scope.protected.SIGNATURE,
        context="Original protocol_01 K3 source_0 ownTRAIN; true cow at original .92 noise only",
        task="3class", original_images=28, original_human_observations=560,
        original_indices=ids[focal_ids].tolist(), original_source_ids=sources[focal_ids].tolist(),
        original_source_fold=inner[focal_ids].tolist(),
        participant_half_orders=parent["participant_half_orders"], participant_order="original lexical subject order",
        selection_reason="Previously sealed t11 decomposition found Cow92 had both excess correct mass and a "
                         "wrong-alternative identity deficit. The new focal split-half result was not inspected.",
        primary="Predict conditional dog-versus-horse proportions from one 10-person half at the same image, "
                "evaluated on the other half. Compare the original complementary-source Cow92 prior with the "
                "same-image estimate shrunk to that prior by the existing five pseudo-wrong responses. "
                "Use the existing wrong-count-weighted Brier, normalizing each split direction before averaging.",
        shuffles="Reuse fixed 499 source-profile permutations with seed zero, only within original class and "
                 "source-fold blocks, moving all five noise outcomes together. Score Cow92 only.",
        guard="Positive pooled and positive all three original source-fold Brier gains, with one-sided "
              "paired source-profile permutation tail at most .05. Pass only motivates an outcome-blind sensory "
              "probe; no direct image-target weight or native promotion. Failure closes the focal per-image "
              "route on this support while preserving the aggregate dog-versus-horse discrepancy.",
        limitations="Overlapping half splits are descriptive precision checks, not independent datasets. "
                    "This is a targeted ownTRAIN reproducibility assay, not generalization to new stimuli or people.",
        targets_opened=False, held_outcomes_allowed=False,
        registration_process_seconds=process_time()-start, recorded_at=now()))


def evaluate(choices, labels, cells, inner, focal, shuffles, splits):
    parts = np.zeros((2*len(splits), len(shuffles), 4))
    scores = np.zeros((2*len(splits), 2))
    for part, order in enumerate(splits):
        a = choices[order[:10]].sum(0)
        b = choices[order[10:]].sum(0)
        for direction, (learn, test) in enumerate(((a,b), (b,a))):
            index = 2*part + direction
            prior, estimate = human.predictions(learn, labels, cells, inner)
            target = test[shuffles[:, focal]] / 10.
            _, reference, mass = probe.losses(prior[None, focal], target, labels[focal])
            _, candidate, _ = probe.losses(estimate[None, focal], target, labels[focal])
            delta = reference - candidate
            scores[index] = reference[0].sum()/mass[0].sum(), candidate[0].sum()/mass[0].sum()
            for slot, mask in enumerate((np.ones(len(focal), dtype=bool), *(inner[focal]==f for f in range(3)))):
                denominator = mass[:, mask].sum(1)
                require((denominator > 0.).all(), "Every original cell/fold/half needs observed wrong responses")
                parts[index, :, slot] = delta[:, mask].sum(1) / denominator
    gains = parts.mean(0)
    observed = gains[0]
    tail = (1+int((gains[1:,0] >= observed[0]).sum())) / len(gains)
    return dict(class_noise_Brier=float(scores[:,0].mean()), same_image_Brier=float(scores[:,1].mean()),
                pooled_wrong_Brier_gain=float(observed[0]), source_fold_wrong_Brier_gains=observed[1:].tolist(),
                positive_split_directions=int(np.count_nonzero(parts[:,0,0] > 0.)), split_directions=len(parts),
                permutation_tail=float(tail), permutation_null_q95=float(np.quantile(gains[1:,0], .95)),
                qualifies_focal_sensory_probe=bool(observed.min() > 0. and tail <= .05))


def run(registration, digest, output):
    scope.source_scope(output)
    start, wall = process_time(), perf_counter()
    opened = False
    try:
        lock = read(registration)
        require(bind(registration)["sha256"] == digest and lock["schema"] == SCHEMA and lock["status"] == "locked_before_scoring"
                and lock["sources"] == [bind(p) for p in SOURCE_FILES] and not lock["held_outcomes_allowed"],
                "Exact prospective focal registration required")
        refs = lock["inputs"]
        with reserve(probe.WORK/"cpu_fit_slots", timeout=30), threadpool_limits(limits=1):
            ids, sources, labels, noise, cells, inner, allowed, focal = select(refs)
            require(ids[focal].tolist() == lock["original_indices"] and sources[focal].tolist() == lock["original_source_ids"]
                    and inner[focal].tolist() == lock["original_source_fold"]
                    and lock["participant_half_orders"] == scope.participant_splits(), "Original scope or split differs")
            shuffles = probe.permutations(original_groups(sources, labels, noise, inner), len(ids))
            require(shuffles.shape == (500,420) and np.array_equal(cells[shuffles], np.broadcast_to(cells,shuffles.shape))
                    and np.array_equal(inner[shuffles], np.broadcast_to(inner,shuffles.shape)), "Source permutation crossed strata")
            opened = True
            choices = human.responses(checked(refs["trials"]), "3class", ids, sources, noise, labels, allowed)
            counts = choices[:, focal].sum(axis=(0,1)).astype(int)
            old_cow, = (row for row in read(checked(refs["focal_motivation"]))["focal_cells"] if row["class_name"] == "cow")
            np.testing.assert_array_equal(counts, old_cow["human_counts"][:3])
            metrics = evaluate(choices, labels, cells, inner, focal, shuffles, lock["participant_half_orders"])
            require(abs(metrics["class_noise_Brier"]-metrics["same_image_Brier"]-metrics["pooled_wrong_Brier_gain"]) < 1e-12,
                    "Paired score did not reconcile")
        return save_new(output, dict(schema=SCHEMA, status="ownTRAIN_focal_gate_complete", registration=bind(registration),
            metrics=metrics, original_indices_count=len(focal), observations=int(counts.sum()),
            original_source_fold_sizes=np.bincount(inner[focal]).tolist(), human_choice_counts=counts.tolist(),
            aggregate_dog_among_wrong=float(counts[1]/counts[1:].sum()),
            same_image_human_predictor_is_not_a_native_or_image_model=True,
            ownTRAIN_targets_opened=True, held_outcomes_read=False, new_native_paths=0, new_model_fits=0,
            process_seconds=process_time()-start, wall_seconds=perf_counter()-wall, recorded_at=now()))
    except Exception as error:
        save_new(output, dict(schema=SCHEMA, status="execution_failed", registration=bind(registration),
            error_type=type(error).__name__, error=str(error), ownTRAIN_targets_opened=opened, held_outcomes_read=False,
            new_native_paths=0, process_seconds=process_time()-start, wall_seconds=perf_counter()-wall, recorded_at=now()))
        raise


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    lock = actions.add_parser("register")
    lock.add_argument("--output", type=Path, required=True)
    scoring = actions.add_parser("run")
    scoring.add_argument("--registration", type=Path, required=True)
    scoring.add_argument("--sha256", required=True)
    scoring.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(register(args.output) if args.action == "register" else run(args.registration, args.sha256, args.output))
