"""Localize K3 centroid difficulty failure using visual outcomes alone."""

from argparse import ArgumentParser
from time import perf_counter, process_time

import numpy as np
from threadpoolctl import threadpool_limits

from tools import audit_goal45_k3_centroid_difficulty as baseline
from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


OUT = baseline.OUT
PLAN = OUT / "K3_raw_Conv3_centroid_source_shift_registration_01.json"
REPORT = OUT / "K3_raw_Conv3_centroid_source_shift_01.json"
SCHEMA = "goal45_K3_raw_Conv3_centroid_source_shift_v1"
REPORT_SHA = "18fbc7f470ace80b9d7d72e73f49fcae2bad2cc301ccac36da93ff3e17810563"
PRETARGET_SHA = "baea3c6834415f68ea754adcadb2ee8fcf8207200597b3e505e9e203aa41cf3f"


def specification():
    source = baseline.owned.fixed(baseline.REPORT, REPORT_SHA)
    previous = read(checked(source))
    pretarget = baseline.owned.fixed(baseline.PRETARGET, PRETARGET_SHA)
    require(previous["pretarget"] == pretarget and not previous["outer_held_outcomes_opened"]
            and [g for g, passed in previous["guards"].items() if not passed] == ["source_group_1_nonworse"],
            "Require exact protected source-group localization")
    return dict(
        schema=SCHEMA, status="locked_before_target_free_shift_measurements",
        source=bind(__file__), baseline_source=bind(baseline.__file__), prior=source, pretarget=pretarget,
        hypothesis="The transported inverse difficulty slope may reflect confident visual misidentifications "
                   "in source groups 0 and 2, with a weaker or reversed relationship in source group 1.",
        presented="Keep the same seven-bin spike sums, fixed centroids, zero cue on silence and exact "
                  "420 original source_0 ownTRAIN images. Measure fixed centroid top choice against "
                  "archived true visual category only. A tied top score gets fractional credit across "
                  "the tied categories. Silent rows are retained and get chance visual credit.",
        primary="Within each original source-group × true class × noise cell, center the fixed top-minus-runner "
                "margin and visual correctness. Use mean cross-product. Contrast group 1 against groups 0+2 "
                "pooled with both source groups centered separately. Support requires a negative pooled "
                "0+2 covariance and a positive group-1-minus-0+2 difference with one-sided tail at most .05.",
        uncertainty="Use the prior 499 fixed whole-source profile shuffles. Reassign visual correctness "
                    "across source IDs only within true class and original source group, retaining noise "
                    "order and five-variant membership. The fixed margin and cell means stay in place.",
        independent_visual_TRAIN="Reuse the exact same 150 independently selected visual TRAIN sources and their "
                                 "registered clean, 68%, 74%, and 92% variants. Hold one entire visual source "
                                 "group out before constructing clean centroids, score its four variants, "
                                 "and report the same centered visual covariance. This is descriptive only.",
        interpretation="This is a test of one specific visual source-shift explanation. Its success would "
                       "not establish a new behavioral fit or relax the earlier guard. No altered features "
                       "or parameters, raw or held human data, outcome tuning, or native simulations.",
        pre_registration_launcher_repair="Corrected argument namespace access before the first lock or any data read.",
        human_targets_allowed=False, held_outcomes_allowed=False,
    )


def cue_and_correct(similarity, events, labels):
    ordered = np.sort(similarity, axis=1)
    active = events.sum(axis=1) > 0.
    tied = similarity == ordered[:, -1, None]
    correct = tied[np.arange(len(labels)), labels] / tied.sum(axis=1)
    cue = np.where(active, ordered[:, -1] - ordered[:, -2], 0.)
    return cue, np.where(active, correct, 1. / similarity.shape[1]), active


def within_cell_crossproducts(cue, correct, label, noise, group):
    cue_centered = np.empty(len(cue))
    correct_centered = np.empty(len(cue))
    for g in np.unique(group):
        for c in np.unique(label):
            for n in np.unique(noise):
                use = (group == g) & (label == c) & (noise == n)
                require(use.sum() >= 2, "Insufficient original class-noise-group support")
                cue_centered[use] = cue[use] - cue[use].mean()
                correct_centered[use] = correct[use] - correct[use].mean()
    return cue_centered, correct_centered


def block_summary(x, y, cue, correct, active, group):
    result = {}
    for g in np.unique(group):
        use = group == g
        covariance = np.mean(x[use] * y[use])
        result[str(g)] = dict(
            images=int(use.sum()), active=int(active[use].sum()), mean_visual_correctness=float(correct[use].mean()),
            mean_margin=float(cue[use].mean()), centered_covariance=float(covariance),
        )
    return result


def presented_measure(refs, sealed):
    owned = baseline.owned
    samples, ids, _ = owned.scope_metadata(refs["behavior"])
    labels, noise, _, inner, shuffles = owned.group_rows(samples, ids)
    clean, presented, selected, chunks = baseline.raw_early_events(refs, samples, ids)
    visual_labels = np.array([c for c, _, _ in selected])
    similarity = baseline.centroids(clean, visual_labels, presented)
    cue, correct, active = cue_and_correct(similarity, presented, labels)
    arrays = dict(cue=cue, ids=ids, labels=labels, noise=noise, inner=inner, shuffles=shuffles)
    require({name: owned.seal_array(a) for name, a in arrays.items()} == sealed["arrays"]
            and chunks == sealed["chunks"], "Exact Goal45 visual cue, groups or chunks changed")
    x, y = within_cell_crossproducts(cue, correct, labels, noise, inner)
    product = x * y[shuffles]
    target = inner == 1
    complement = product[:, ~target].mean(axis=1)
    contrast = product[:, target].mean(axis=1) - complement
    observed = sum(float(x[i] * y[i]) for i in np.flatnonzero(target)) / int(target.sum())
    observed -= sum(float(x[i] * y[i]) for i in np.flatnonzero(~target)) / int((~target).sum())
    np.testing.assert_allclose(observed, contrast[0], atol=1e-12, rtol=0.)
    require(contrast.shape == (500,), "Expected the frozen 499 shuffles and original row")
    tail = (1 + np.count_nonzero(contrast[1:] >= contrast[0])) / len(contrast)
    return dict(
        group_stats=block_summary(x, y, cue, correct, active, inner),
        complement_centered_covariance=float(complement[0]), group1_minus_complement=float(contrast[0]),
        shuffled_95th=float(np.quantile(contrast[1:], .95)), one_sided_permutation_tail=float(tail),
        supports_visual_shift=bool(complement[0] < 0 and contrast[0] > 0 and tail <= .05),
        conditionally_centered_cue=owned.seal_array(x), conditionally_centered_visual_correctness=owned.seal_array(y),
        images=len(ids), shuffles=len(contrast) - 1, visual_centroids=150, chunks_replayed=len(chunks),
    )


def disjoint_visual_TRAIN(refs):
    owned, visual = baseline.owned, baseline.visual
    selected, wanted, _ = visual.visual_scope(refs["visual_samples"])
    raw = read(checked(refs["behavior"]["frozen_raw_Conv3"]))
    require(raw["status"] == "verified" and not raw["human_data_used"]
            and raw["splits"]["train_augmented"]["samples_sha256"] == refs["visual_samples"]["sha256"]
            and raw["cases"]["trained"]["checkpoint_sha256"] == owned.CHECKPOINT,
            "Exact visual TRAIN archive changed")
    labels = np.repeat([c for c, _, _ in selected], len(visual.LEVELS))
    groups = np.repeat([g for _, _, g in selected], len(visual.LEVELS))
    levels = np.tile(visual.LEVELS, len(selected))
    events = np.empty((len(labels), 3600), dtype=np.float64)
    seen, proof = set(), []
    for chunk in raw["chunks"]:
        rows_ref = dict(path=chunk["rows_path"], sha256=chunk["rows_sha256"])
        rows = read(checked(rows_ref))
        members = [(i, r["row_index"]) for i, r in enumerate(rows)
                   if r["split"] == "train_augmented" and r["row_index"] in wanted]
        if not members:
            continue
        arrays_ref = dict(path=chunk["array_path"], sha256=chunk["sha256"])
        with np.load(checked(arrays_ref), allow_pickle=False) as arrays:
            raw_events = arrays["trained__regional_sum"]
            require(raw_events.dtype == np.uint8 and raw_events.shape == (len(rows), 30, 400, 3, 3),
                    "Visual TRAIN event geometry changed")
            for offset, index in members:
                source, level, expected = wanted[index]
                require(index not in seen and all(rows[offset][key] == expected[key]
                        for key in (*owned.FIELDS, "input", "canonical_index")), "Visual TRAIN profile row changed")
                events[source * len(visual.LEVELS) + level] = raw_events[offset, :baseline.BINS].sum(
                    axis=0, dtype=np.uint16).reshape(-1)
                seen.add(index)
        proof.append(dict(rows=rows_ref, events=arrays_ref, rows_replayed=len(members)))
    require(seen == set(wanted) and len(events) == 600 and events.max() <= 25, "Incomplete unique first-event coverage")
    predictions = np.empty((len(events), 3), dtype=np.float64)
    for g in np.unique(groups):
        fitting = (groups != g) & (levels == 0.)
        require(fitting.sum() == 120, "A held visual source group contaminated its clean centroids")
        predictions[groups == g] = baseline.centroids(events[fitting], labels[fitting], events[groups == g])
    cue, correct, active = cue_and_correct(predictions, events, labels)
    x, y = within_cell_crossproducts(cue, correct, labels, levels, groups)
    clean = levels == 0.
    require(abs(np.mean(predictions[clean].argmax(axis=1) == labels[clean]) - .36) < baseline.TOLERANCE,
            "Independent clean visual source-group control did not replay")
    return dict(status="verified_descriptive_visual_TRAIN_control", images=len(events), source_groups=5,
                source_profiles=len(selected), chunks=proof, clean_visual_correctness=float(correct[clean].mean()),
                centered_covariance=float(np.mean(x * y)), groups=block_summary(x, y, cue, correct, active, groups),
                by_noise={str(level): float(np.mean((x * y)[levels == level])) for level in np.unique(levels)})


def run(digest):
    cpu, wall = process_time(), perf_counter()
    require(not REPORT.exists(), "Use a fresh target-free report")
    lock_ref = baseline.owned.fixed(PLAN, digest)
    lock = read(checked(lock_ref))
    require({k: v for k, v in lock.items() if k != "recorded_at"} == specification(), "Immutable visual shift lock differs")
    seal = read(checked(lock["pretarget"]))
    previous_lock = read(checked(seal["registration"]))
    require(not seal["human_targets_opened"] and not seal["outer_held_outcomes_opened"],
            "Expected existing pretarget seal")
    refs = previous_lock["inputs"]
    with reserve(baseline.owned.WORK / "cpu_fit_slots", timeout=60):
        presented = presented_measure(refs, seal)
        independent = disjoint_visual_TRAIN(refs)
    return save_new(REPORT, dict(
        schema=SCHEMA, registration=lock_ref, presented=presented, independent_visual_TRAIN=independent,
        human_targets_opened=False, raw_human_rows_opened=False, outer_held_outcomes_opened=False,
        new_human_fit_parameters=0, new_native_paths=0, process_seconds=process_time() - cpu,
        wall_seconds=perf_counter() - wall, recorded_at=now(),
    ))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    modes.add_parser("register")
    modes.add_parser("run").add_argument("--sha256", required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.action == "register":
            require(not PLAN.exists() and not REPORT.exists(), "Use fresh target-free paths")
            print(save_new(PLAN, dict(**specification(), recorded_at=now())))
        else:
            print(run(args.sha256))
