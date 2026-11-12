"""Audit one early Conv3 scalar against human ownTRAIN image difficulty."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from threadpoolctl import threadpool_limits

from tools import audit_goal39_class_blind_prototypes as cosine
from tools import audit_goal42_k3_conv2_increment as owned
from tools import audit_goal44_k3_nuisance_projection as visual
from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


OUT = owned.WORK / "pooled_human_fit_20261112_v45"
PLAN = OUT / "K3_raw_Conv3_centroid_difficulty_registration_01.json"
PRETARGET = OUT / "K3_raw_Conv3_centroid_difficulty_pretarget_01.json"
REPORT = OUT / "K3_raw_Conv3_centroid_difficulty_01.json"
SCHEMA = "goal45_K3_raw_Conv3_centroid_difficulty_v1"
BINS, RIDGE, TOLERANCE = 7, 1., 1e-12


def specification():
    behavior = owned.inputs()
    visual_refs = visual.inputs()
    require(behavior["frozen_raw_Conv3"] == visual_refs["cache"], "Visual and behavioral Conv3 cache differ")
    return dict(
        schema=SCHEMA, status="locked_before_human_targets_after_target_free_check",
        sources=[bind(p) for p in (__file__, cosine.__file__, owned.__file__, visual.__file__)],
        inputs=dict(behavior=behavior, visual_samples=visual_refs["visual_samples"]),
        scope="Original K3 source_0 ownTRAIN, 420 images, 84 sources and 8400 original human choices. "
              "All five noise variants stay together in the three original inner source groups.",
        cue="Sum distinct raw regional Conv3 first events in the first seven completed bins (233.3 ms). "
            "Learn centered cosine centroids from the same 150 independently selected clean visual TRAIN sources "
            "as the Goal44 nuisance screen. Use one label-free scalar, top-minus-runner cosine score. "
            "Force zero cue when the early visual prefix is silent. No RFF, t11 rates, human targets, "
            "image metadata or future bins enter the scalar.",
        prior_exploration="A target-free read-only exact cache check preceded this lock. The clean visual "
                          "five-group centroid classification accuracy was .36. On the 420 visual labels, "
                          "the five noise-specific accuracies were .405–.440, and all 417 active margins "
                          "were distinct. This exploratory check read no human outcomes. The present endpoint "
                          "is calibration of relative difficulty, rather than class discrimination.",
        primary="Fit the TRAIN class/noise mean correctness and TRAIN class/noise mean cue separately in "
                "each complementary inner source fold. Standardize the centered cue by its complementary "
                "TRAIN RMS and fit one ridge-1 slope to correctness residuals over all classes/noises. "
                "Evaluate clipped predictions, compared to the same class/noise correctness mean.",
        sensitivity="Use the same ridge-1 fit with complementary global centering of the one scalar, with "
                    "no class or noise at prediction, versus complementary noise-only correctness means. "
                    "Sensitivity is descriptive and cannot qualify the primary candidate.",
        permutation="Use the original seed-0 499 whole-source permutations restricted to true class and "
                    "inner source group, preserving each source's five-noise response profile. Refit the "
                    "one slope for every permutation and score the paired pooled Brier improvement. "
                    "Class/noise means are invariant under this permutation and are independently checked.",
        guards="Primary pooled gain must be positive, with paired permutation tail at most .05. Require "
               "nonworse primary score in all three original source groups and separately at 68% and 74%. "
               "No new variants, native paths, or promotion from this diagnostic.",
        raw_human_rows_allowed=False, outer_held_outcomes_allowed=False, new_native_paths=0,
    )


def centroids(x, labels, query):
    origin = x.mean(0)
    normalized = cosine.normalize(x - origin)
    centers = np.stack([normalized[labels == k].mean(0) for k in range(3)])
    require(np.all(np.linalg.norm(centers, axis=1) > TOLERANCE), "Undefined clean visual centroid")
    return cosine.normalize(query - origin) @ cosine.normalize(centers).T


def raw_early_events(refs, samples, ids):
    raw = read(checked(refs["behavior"]["frozen_raw_Conv3"]))
    require(raw["status"] == "verified" and raw["task"] == owned.TASK and not raw["human_data_used"]
            and raw["all_original_TEST_pixels_and_features_match"]
            and raw["cases"]["trained"]["checkpoint_sha256"] == owned.CHECKPOINT,
            "Expected exact target-free protected Conv3")
    require(raw["splits"]["train_augmented"]["samples_sha256"] == refs["visual_samples"]["sha256"],
            "Clean visual TRAIN manifest changed")
    noisy = raw["splits"]["test_noisy"]
    frozen_rows = read(checked(dict(path=noisy["samples_path"], sha256=noisy["samples_sha256"])))
    selected, wanted, _ = visual.visual_scope(refs["visual_samples"])
    positions = {int(i): j for j, i in enumerate(ids)}
    clean = {i: (pos, row) for i, (pos, level, row) in wanted.items() if level == 0}
    require(len(clean) == 150 and len(samples) == len(frozen_rows) == noisy["n"] == 540,
            "Exact visual and behavioral scope changed")
    require({source for _, source, _ in selected}.isdisjoint({samples[i]["source_id"] for i in ids}),
            "A presented source entered visual calibration")
    clean_values = np.empty((len(clean), 3600), dtype=np.float64)
    presented = np.empty((len(ids), 3600), dtype=np.float64)
    seen_clean, seen_presented, chunks = set(), set(), []
    for chunk in raw["chunks"]:
        rows_ref = dict(path=chunk["rows_path"], sha256=chunk["rows_sha256"])
        rows = read(checked(rows_ref))
        take_clean = [(i, r["row_index"]) for i, r in enumerate(rows)
                      if r["split"] == "train_augmented" and r["row_index"] in clean]
        take_presented = [(i, r["row_index"]) for i, r in enumerate(rows)
                          if r["split"] == "test_noisy" and r["row_index"] in positions]
        if not (take_clean or take_presented):
            continue
        array_ref = dict(path=chunk["array_path"], sha256=chunk["sha256"])
        with np.load(checked(array_ref), allow_pickle=False) as values:
            counts = values["trained__regional_sum"]
            require(counts.shape == (len(rows), 30, 400, 3, 3) and counts.dtype == np.uint8,
                    "Raw regional event geometry changed")
            for offset, index in take_clean:
                position, expected = clean[index]
                require(index not in seen_clean and all(rows[offset][key] == expected[key]
                        for key in (*owned.FIELDS, "input", "canonical_index")), "Clean visual row changed")
                clean_values[position] = counts[offset, :BINS].sum(axis=0, dtype=np.uint16).reshape(-1)
                seen_clean.add(index)
            for offset, index in take_presented:
                expected = frozen_rows[index]
                require(index not in seen_presented and all(rows[offset][key] == samples[index][key]
                        == expected[key] for key in owned.FIELDS) and rows[offset]["input"] == expected["input"]
                        and expected["input"]["kind"] == "original_TEST_file", "Original presented row changed")
                presented[positions[index]] = counts[offset, :BINS].sum(axis=0, dtype=np.uint16).reshape(-1)
                seen_presented.add(index)
        chunks.append(dict(rows=rows_ref, events=array_ref))
    require(seen_clean == set(clean) and seen_presented == set(positions), "Missing exact Conv3 coverage")
    require(max(clean_values.max(), presented.max()) <= 25, "Repeated first event in a 5×5 region")
    return clean_values, presented, selected, chunks


def prepare(lock):
    refs = lock["inputs"]["behavior"]
    samples, ids, folds = owned.scope_metadata(refs)
    labels, noise, cells, inner, shuffles = owned.group_rows(samples, ids)
    clean, presented, selected, chunks = raw_early_events(lock["inputs"], samples, ids)
    visual_labels = np.array([k for k, _, _ in selected])
    groups = np.array([g for _, _, g in selected])
    visual_predictions = np.empty(len(clean), dtype=int)
    for group in range(5):
        train = groups != group
        visual_predictions[~train] = centroids(clean[train], visual_labels[train], clean[~train]).argmax(axis=1)
    similarities = centroids(clean, visual_labels, presented)
    ranked = np.sort(similarities, axis=1)
    active = presented.sum(axis=1) > 0.
    cue = np.where(active, ranked[:, -1] - ranked[:, -2], 0.)
    require(int(active.sum()) == len(np.unique(cue[active])) == 417 and len(chunks) == 117
            and abs(float(np.mean(visual_predictions == visual_labels)) - .36) < TOLERANCE,
            "Exploratory target-free check did not replay")
    np.testing.assert_allclose(cue, np.where(active, np.diff(np.sort(similarities[:, [2, 0, 1]])[:, -2:], axis=1)[:, 0], 0.),
                               rtol=0., atol=TOLERANCE)
    visual_report = dict(
        clean_visual_oof_accuracy=float(np.mean(visual_predictions == visual_labels)),
        visual_truth_accuracy_by_noise={str(n): float(np.mean(similarities[noise == n].argmax(1) == labels[noise == n]))
                                        for n in np.unique(noise)},
        active=int(active.sum()), unique_active_cues=len(np.unique(cue[active])),
        prefix_bins=BINS, prefix_ms=float(visual.TICKS[BINS] - visual.TICKS[0]) / 10.,
    )
    return (cue, labels, noise, cells, inner, shuffles, ids, folds), visual_report, chunks


def stratum_means(value, cell, train):
    assignment = (cell[:, None] == cell[train][None, :]).astype(np.float64)
    require(np.all(assignment.sum(1) > 0), "Missing complementary TRAIN stratum")
    assignment /= assignment.sum(1, keepdims=True)
    return value[..., train] @ assignment.T


def fit(cue, y, cells, inner, noise):
    primary, base, absolute, noise_only = (np.empty_like(y) for _ in range(4))
    proofs = []
    for group in np.unique(inner):
        train = inner != group
        candidate_base = stratum_means(y, cells, train)
        np.testing.assert_allclose(candidate_base, np.broadcast_to(candidate_base[0], candidate_base.shape),
                                   atol=TOLERANCE, rtol=0.)
        for values, offset, output in (
            (cue - stratum_means(cue, cells, train), candidate_base, primary),
            (cue - cue[train].mean(), y[:, train].mean(1, keepdims=True), absolute),
        ):
            scale = float(np.sqrt(np.mean(values[train] ** 2)))
            require(scale > TOLERANCE, "Degenerate complementary TRAIN scalar")
            x = values / scale
            residual = (y - offset)[:, train]
            slope = (residual @ x[train]) / (x[train] @ x[train] + RIDGE)
            replay, = np.linalg.lstsq(np.r_[x[train], np.sqrt(RIDGE)][:, None],
                                      np.r_[residual[0], 0.], rcond=None)[0]
            np.testing.assert_allclose(slope[0], replay, atol=TOLERANCE, rtol=0.)
            intercept = np.broadcast_to(offset, y.shape)
            output[:, ~train] = np.clip(intercept[:, ~train] + slope[:, None] * x[~train], 0., 1.)
            proofs.append(dict(group=int(group), case="conditional" if output is primary else "absolute",
                               scale=scale, observed_slope=float(slope[0])))
        base[:, ~train] = candidate_base[:, ~train]
        noise_only[:, ~train] = stratum_means(y, noise, train)[:, ~train]
    return primary, base, absolute, noise_only, proofs


def run(digest):
    require(not PRETARGET.exists() and not REPORT.exists(), "Use fresh result paths")
    cpu, wall = process_time(), perf_counter()
    lock_ref = owned.fixed(PLAN, digest)
    lock = read(checked(lock_ref))
    require({k: v for k, v in lock.items() if k != "recorded_at"} == specification(), "Immutable lock differs")
    with reserve(owned.WORK / "cpu_fit_slots", timeout=60):
        prepared, visual_report, chunks = prepare(lock)
        cue, labels, noise, cells, inner, shuffles, ids, folds = prepared
        seal = save_new(PRETARGET, dict(
            registration=lock_ref, sources=lock["sources"], visual=visual_report, chunks=chunks,
            arrays={name: owned.seal_array(a) for name, a in
                    dict(cue=cue, ids=ids, labels=labels, noise=noise, inner=inner, shuffles=shuffles).items()},
            human_targets_opened=False, outer_held_outcomes_opened=False, recorded_at=now(),
        ))
        human = owned.own_train_targets(lock["inputs"]["behavior"]["sealed_ownTRAIN_counts"], ids, inner, folds)
        correct = human[np.arange(len(ids)), labels]
        y = correct[shuffles]
        require(y.shape == (500, 420), "Expected observed row and all 499 fixed shuffles")
        *predictions, proofs = fit(cue, y, cells, inner, noise)
        require(all(np.isfinite(p).all() for p in predictions), "A prediction is missing or nonfinite")
        errors = np.stack([(p - y) ** 2 for p in predictions], axis=-1)
        gain = (errors[:, :, 1] - errors[:, :, 0]).mean(1)
        tail = float((1 + np.count_nonzero(gain[1:] >= gain[0])) / len(gain))
        masks = dict(pooled=np.ones(len(cue), dtype=bool), high=noise >= .86,
                     easy_68=noise == .68, easy_74=noise == .74,
                     **{f"source_group_{g}": inner == g for g in range(3)})
        scores = {}
        names = ("conditional_cue", "class_noise", "absolute_cue", "noise_only")
        for name, mask in masks.items():
            values = errors[0, mask].mean(0)
            manual = [sum(float(v) for v in errors[0, mask, column]) / int(mask.sum()) for column in range(4)]
            np.testing.assert_allclose(values, manual, atol=TOLERANCE, rtol=0.)
            scores[name] = dict(zip(names, values.tolist(), strict=True))
        guards = dict(
            positive_pooled_gain=bool(gain[0] > TOLERANCE), permutation_tail_at_most_05=tail <= .05,
            **{f"{name}_nonworse": scores[name]["conditional_cue"] <= scores[name]["class_noise"] + TOLERANCE
               for name in masks if name.startswith(("easy", "source_group"))},
        )
    return save_new(REPORT, dict(
        schema=SCHEMA, registration=lock_ref, pretarget=seal, scores=scores, guards=guards,
        pooled_gain=float(gain[0]), permutation_tail=tail, shuffled_gain_95th=float(np.quantile(gain[1:], .95)),
        fit_proofs=proofs, visual=visual_report, images=420, sources=84, human_choices=8400,
        qualifies_for_separate_physical_proposal=all(guards.values()), new_native_paths=0,
        raw_human_rows_opened=False, outer_held_outcomes_opened=False, fit_accepted=False,
        process_seconds=process_time() - cpu, wall_seconds=perf_counter() - wall, recorded_at=now(),
    ))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    modes.add_parser("register")
    modes.add_parser("run").add_argument("--sha256", required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.action == "register":
            require(not PLAN.exists() and not PRETARGET.exists() and not REPORT.exists(), "Use fresh Goal45 paths")
            print(save_new(PLAN, dict(**specification(), recorded_at=now())))
        else:
            print(run(args.sha256))

