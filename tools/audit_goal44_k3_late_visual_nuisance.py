"""Test one late-only visual nuisance correction around the exact K3 t11 head."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from tools import audit_goal44_k3_easy_nullspace as margins
from tools import audit_goal44_k3_nuisance_projection as prior
from tools.compare_goal38_sensory_reporting import save_new
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


SCHEMA = "goal44_k3_late_visual_nuisance_v1"
EARLIER = prior.OUT / "k3_easy_nullspace_01.json"
EARLIER_SHA256 = "c6a6b685b096068707c073f63efdc65528bf1c0350f16b4c803301ac41d31657"
LATE = prior.TICKS[:-1] >= prior.TICKS[0] + 2500
LATE_START_MS = float((prior.TICKS[:-1][LATE][0] - prior.TICKS[0]) / 10)
DESIGN = dict(
    visual="Use the fixed 150 paired visual TRAIN sources, all disjoint from presented sources. Fit one "
           "late-only seed on their duration-weighted clean versus 92% cumulative RFF vectors from "
           "the first existing bin boundary at or after 250ms to input offset. Reuse the original "
           "visual centroid exclusion and unique leading nuisance SVD, dose 0.5, and fixed t11 head.",
    screen="Apply the projected coefficient only in bins starting at the declared boundary. For each "
           "of the three original ownTRAIN source groups, use its complement alone to compute the "
           "Jacobian of exact t11 easy 68/74% rectified dose margins over the full window, with zero "
           "early correction derivatives. Project out the row space exactly as in the earlier "
           "easy-margin test. Recompute nonlinear rates on the excluded group.",
    gate="All physical early rates are unchanged. Require pooled Cow92 Dog offset rank gain, "
         "no focal regression per assessment source group, all previously correct easy ranks "
         "preserved and no new ties or zero-rate rejections at both clocks. Keep focus on causal "
         "sensory evidence. Record actual Dog-vs-strongest-rival late dose, including rank losers.",
    limits="One target-free correction family, no alternative seeds or strengths. The protected "
           "human-TRAIN t11 head is an inherited anchor. A pass warrants an ownTRAIN behavioral "
           "assay. No outcomes, held sources, native simulations or model promotion.",
)


def plan():
    old = prior.original.fixed(EARLIER, EARLIER_SHA256)
    result = read(checked(old))
    require(result["status"] == "verified_grouped_target_free_margin_projection"
            and not result["qualifies_separate_ownTRAIN_behavior_screen"]
            and result["pooled"]["1000"]["old_dog"] == result["pooled"]["1000"]["new_dog"]
            and result["guards"]["every_group_easy_preserved"] and not result["human_outcomes_opened"],
            "Require the archived easy-safe, offset-negative assessment")
    return dict(schema=SCHEMA, status="locked_before_late_projection",
                input_refs=prior.inputs(), early_correction_report=old, design=DESIGN,
                source_files=[bind(p) for p in (__file__, margins.__file__, prior.__file__,
                              margins.GROUP_ASSIGN.__code__.co_filename)],
                late_start_ms=LATE_START_MS, human_outcomes_opened=False, held_outcomes_opened=False,
                new_native_paths=0)


def register(output):
    return save_new(prior.fresh(output), dict(**plan(), recorded_at=now()))


def late_mean(values):
    weights = np.diff(prior.TICKS)[LATE]
    return np.einsum("...tk,t->...k", values[..., LATE, :], weights) / weights.sum()


def apply(features, head, delta):
    untouched = prior.rates(features, head)
    changed = prior.rates(features, head + delta)
    untouched[:, LATE] = changed[:, LATE]
    return untouched


def summarize(baseline, candidate, labels, noise):
    scores = margins.assessment(baseline, candidate, labels, noise)
    focal = (labels == 0) & (noise == .92)
    before, after = (late_mean(x[focal]) for x in (baseline, candidate))
    old, new = (v[:, 1] - np.maximum(v[:, 0], v[:, 2]) for v in (before, after))
    gains = new - old
    scores["late_dog_vs_strongest_other"] = dict(
        original_mean_hz=float(old.mean()), corrected_mean_hz=float(new.mean()),
        mean_change_hz=float(gains.mean()), median_change_hz=float(np.median(gains)),
        largest_improvement_hz=float(gains.max()), images_improved=int((gains > prior.TOL).sum()),
        positive_before=int((old > prior.TOL).sum()), positive_after=int((new > prior.TOL).sum()))
    return scores


def evaluate(refs):
    selected, wanted, clean_ids = prior.visual_scope(refs["visual_samples"])
    visual, chunks, visual_error = prior.projected_visual(refs, selected, wanted, clean_ids)
    ids, labels, noise, features, physical = prior.presented_inputs(refs)
    worker = read(checked(refs["worker"]))
    presented_sources = {x["source_id"] for x in worker["features"]["samples"]}
    require(not presented_sources & {s for _, s, _ in selected}, "Visual and presented sources overlap")
    visual_mean = late_mean(visual)
    direction, direction_proof = prior.learn_direction(visual_mean[:, 0], visual_mean[:, -1],
                                                       np.array([c for c, _, _ in selected]))
    head = np.load(checked(refs["head"]), allow_pickle=False)
    seed = prior.corrected_head(head, direction) - head
    np.testing.assert_array_equal(prior.rates(features, head), physical)
    groups, sources = margins.group_assignment(refs["worker"], ids, labels, noise)
    changed = np.empty_like(physical)
    fold_reports = []
    for g in sorted(set(groups)):
        train, valid = groups != g, groups == g
        require(not set(sources[train]) & set(sources[valid]), "Fold source leakage")
        jac = margins.jacobian(features[train] * LATE[None, :, None], features[train] @ head,
                               physical[train], labels[train], noise[train])
        jac = jac[np.any(jac != 0., axis=1)]
        delta, proof = margins.projection(jac, seed)
        actual = apply(features[valid], head, delta)
        np.testing.assert_array_equal(actual[:, ~LATE], physical[valid][:, ~LATE])
        np.testing.assert_array_equal(apply(np.zeros((1, 30, 256)), head, delta), np.zeros((1, 30, 3)))
        perturb = features[valid][:2].copy()
        perturb[:, 12:] += 1.
        np.testing.assert_array_equal(apply(perturb, head, delta)[:, :12], actual[:2, :12])
        np.testing.assert_array_equal(apply(features[valid][::-1], head, delta)[::-1], actual)
        changed[valid] = actual
        fold_reports.append(dict(group=int(g), fit_sources=len(set(sources[train])),
                                 assessment_sources=len(set(sources[valid])), projection=proof,
                                 assessment=summarize(physical[valid], actual, labels[valid], noise[valid]),
                                 projected_head=prior.original.seal_array(head + delta)))
    result = summarize(physical, changed, labels, noise)
    grouped = [f["assessment"][str(t)] for f in fold_reports for t in margins.CLOCKS]
    late = [f["assessment"]["1000"] for f in fold_reports]
    guards = dict(exact_early_rate_replay=bool(np.array_equal(changed[:, ~LATE], physical[:, ~LATE])),
                  pooled_offset_gain=result["1000"]["new_dog"] > result["1000"]["old_dog"],
                  no_offset_fold_regression=all(v["new_dog"] >= v["old_dog"] for v in late),
                  all_easy_ranks_preserved=all(v["easy_rank_changed"] == 0 for v in grouped),
                  no_new_rejects=all(v["new_rejects"] == 0 for v in grouped))
    return dict(pooled=result, groups=fold_reports, guards=guards, direction_proof=direction_proof,
                visual_sources=len(selected), cache_chunks=chunks, clean_visual_phi_max_error=visual_error,
                presented_image_count=len(ids), highest_rate_hz=float(changed.max()),
                direction_sha256=prior.original.seal_array(direction),
                qualifies_separate_ownTRAIN_behavior_screen=all(guards.values()))


def run(registration, digest, output):
    cpu, wall = process_time(), perf_counter()
    output = prior.fresh(output)
    registration = prior.original.fixed(registration, digest)
    lock = read(checked(registration))
    require({k:v for k,v in lock.items() if k != "recorded_at"} == plan(), "Exact late projection lock required")
    try:
        with prior.original.reserve(prior.original.WORK / "cpu_fit_slots", timeout=60), prior.original.threadpool_limits(limits=1):
            result = evaluate(lock["input_refs"])
        return save_new(output, dict(schema=SCHEMA, registration=registration,
            status="verified_late_only_target_free_projection", **result,
            human_outcomes_opened=False, held_outcomes_opened=False, model_promoted=False,
            new_native_paths=0, process_seconds=process_time()-cpu,
            wall_seconds=perf_counter()-wall, recorded_at=now()))
    except Exception as error:
        save_new(output, dict(schema=SCHEMA, registration=registration, status="technical_stop_preserved",
            error_type=type(error).__name__, error=str(error), human_outcomes_opened=False,
            held_outcomes_opened=False, new_native_paths=0, process_seconds=process_time()-cpu,
            wall_seconds=perf_counter()-wall, recorded_at=now()))
        raise


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    register_parser, run_parser = sub.add_parser("register"), sub.add_parser("run")
    for action in (register_parser, run_parser):
        action.add_argument("--output", type=Path, required=True)
    run_parser.add_argument("--registration", type=Path, required=True)
    run_parser.add_argument("--digest", required=True)
    args = vars(parser.parse_args())
    print(register(**args) if args.pop("action") == "register" else run(**args))

