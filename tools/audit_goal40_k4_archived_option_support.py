"""Audit the extra K4 choice support from an already verified paired Wang pilot."""
from argparse import ArgumentParser
from functools import lru_cache
import json
from pathlib import Path
from time import process_time

from tools import audit_goal39_image_choice_localization as grouped
from tools import audit_goal39_k4_aggregate_support_bound as bound
from tools import audit_goal39_k4_w0_choice_support as support
from tools import audit_goal39_human_image_signal as humans
from tools import goal39_k4_archive as archive
import numpy as np

from behavioral.research.case_locked_readout import apply_policy
from decision.readout import causal_rates
from tools.compare_goal38_sensory_reporting import save_new
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


OUT = archive.WORK / "pooled_human_fit_20261112_v40"
PILOT = archive.WORK / "kaggle_parallel_vision/goal38-k4-dominant-evidence-20261111t181400z/verified_native_R3_01.json"
PILOT_SHA = "59fcae6a28d4624aeb5b67ee0c0be2c232c0e097d634ba0bc75c130b3433d55f"
SCHEMA = "goal40_K4_W0_and_measured_dominant_input_support_v1"
K = len(archive.CLASSES)
N = archive.TRAIN_IMAGES
FOCAL = (("cup", "pear"), ("pear", "cup"))


def register(output):
    pilot = archive.bound({"path": str(PILOT), "sha256": PILOT_SHA})
    prior = grouped.OUT / "k4_aggregate_support_01.json"
    require(read(prior)["status"] == "ownTRAIN_observed_support_aggregate_bound_complete",
            "The exact preceding aggregate support bound is required")
    return save_new(output, dict(schema=SCHEMA, status="locked_before_archive_union_analysis",
        source=bind(__file__), grouped=bind(grouped.__file__), bounds=bind(bound.__file__),
        archive_adapter=bind(archive.__file__), trial_loader=bind(humans.__file__),
        readout=bind(Path(apply_policy.__code__.co_filename)), prior=bind(prior), pilot=bind(pilot),
        method="Compare the already observed W0 R10 support with its union with three exact "
               "paired dominant-input candidate paths per source_0 ownTRAIN image. Decode candidate "
               "counts with the unchanged protected W0 20 Hz causal readout, not the pilot's fixed-clock readout. "
               "Report class/noise aggregate support bounds, human wrong choices outside observed support, "
               "and exploratory 92% reciprocal cup/pear human counts across three source groups and "
               "two seed-0 participant halves. No union weight is a fitted or feasible shared model.",
        scope="OwnTRAIN only. The union uses different sensory schedules and is never one R13 model. "
              "An unobserved option does not establish zero latent probability. Reject states remain distinct.",
        held_outcomes_allowed=False, recorded_at=now()))


def path_outcome(row):
    c = int(row["choice"])
    tie, timeout = bool(row["tie"]), bool(row["timeout"])
    require(-1 <= c < K and int(c >= 0) + int(tie) + int(timeout) == 1,
            "Actual unique decision, tie or timeout required")
    return c if c >= 0 else K + int(timeout)


def count_pilot(pairs, data):
    ids = {int(index): i for i, index in enumerate(data["ids"])}
    original = {}
    with checked(data["provenance"]["native_endpoints"]).open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["index"] in ids and row["repeat"] in (0, 1, 2):
                key = row["index"], row["repeat"]
                require(key not in original, "Duplicate original paired stream")
                original[key] = row
    policy = data["provenance"]["readout"]

    @lru_cache(maxsize=12)
    def read_candidate(path, sha):
        with np.load(checked(dict(path=path, sha256=sha)), allow_pickle=False) as payload:
            counts, clock = payload["pool_counts"], payload["time_ms"]
            require(counts.shape == (20, K, 30000) and counts.dtype.kind in "ui"
                    and clock.shape == (30000,), "Actual K4 population count geometry changed")
            decoded = apply_policy(causal_rates(counts, dt_ms=.1, pool_size=240, window_ms=50.),
                                   clock, policy, window_ms=1000.)
            return tuple(path_outcome(dict(choice=c, tie=t, timeout=o))
                         for c, t, o in zip(decoded["choice"], decoded["tie"], decoded["timeout"], strict=True))

    pilot = np.zeros((N, K + 2), dtype=int)
    matched = np.zeros_like(pilot)
    transitions = np.zeros((K + 2, K + 2), dtype=int)
    for pair in pairs:
        index, repeat = pair["index"], pair["repeat"]
        i = ids[index]
        row = original.pop((index, repeat))
        measured = pair["measured_candidate"]
        baseline, candidate = pair["baseline"], measured["path"]
        physical = row["physical_native_path"]
        require(repeat in (0, 1, 2) and pair["source_id"] == row["source_id"] == data["sources"][i]
                and pair["noise_level"] == row["noise_level"] == data["noise"][i]
                and pair["label"] == row["label"] == data["labels"][i]
                and all(baseline[k] == physical[k] for k in ("ref", "version", "batch", "slot", "seed"))
                and candidate["repeat"] == repeat and candidate["version"] == 1
                and all(candidate[k] == baseline[k] for k in ("slot", "seed")),
                "Original identity or paired physical stream changed")
        artifact = measured["activity"]
        code = read_candidate(artifact["path"], artifact["sha256"])[candidate["slot"]]
        base_code = path_outcome(row)
        pilot[i, code] += 1
        matched[i, base_code] += 1
        transitions[base_code, code] += 1
    require(not original and np.all(pilot.sum(1) == 3) and np.all(matched.sum(1) == 3)
            and int(transitions.sum()) == N * 3, "Expected three complete paired paths per TRAIN image")
    return pilot, matched, transitions, read_candidate.cache_info().misses


def summarize(data, pilot, matched, inner, individual):
    label, noise, counts = (data[key] for key in ("labels", "noise", "full"))
    protected = np.rint(data["native"] * archive.NATIVE_REPEATS).astype(int)
    require(np.all(protected >= matched) and np.array_equal(individual.sum(0), counts),
            "The paired protected counts or original human counts changed")
    human = np.pad(counts / archive.HUMANS_PER_IMAGE, ((0, 0), (0, 2)))
    wrong = counts.copy()
    wrong[np.arange(N), label] = 0
    scenarios = dict(protected=protected, paired_protected=matched, candidate=pilot, union=protected + pilot)
    by_state = {}
    for name, values in scenarios.items():
        probability = values / values.sum(1, keepdims=True)
        cells = [bound.cell_bound(human[(label == c) & (noise == level)],
                                  probability[(label == c) & (noise == level)], c)
                 for c in range(K) for level in archive.LEVELS]
        by_state[name] = dict(
            choice_jsd_lower_bound=float(np.mean([v["jsd_lower_bound"] for v in cells])),
            accuracy_mae_lower_bound=float(np.mean([v["accuracy_error_lower_bound"] for v in cells])),
            empirical_choice_jsd=float(np.mean([v["observed_jsd"] for v in cells])) if name != "union" else None,
            empirical_accuracy_mae=float(np.mean([v["observed_accuracy_error"] for v in cells])) if name != "union" else None,
            human_wrong_trials_missing=int(np.where(values[:, :K] == 0, wrong, 0).sum()),
            raw_ties=int(values[:, K].sum()) if name != "union" else None,
            raw_timeouts=int(values[:, K + 1].sum()) if name != "union" else None)
    halves = np.random.default_rng(0).permutation(archive.HUMANS_PER_IMAGE).reshape(2, -1)
    focal = []
    for stimulus, rival in FOCAL:
        a, b = archive.CLASSES.index(stimulus), archive.CLASSES.index(rival)
        cell = (label == a) & (noise == .92)
        focal.append(dict(stimulus=stimulus, response=rival, noise=.92, images=int(cell.sum()),
            human_trials=int(counts[cell, b].sum()),
            human_by_source_group=[int(counts[cell & (inner == fold), b].sum()) for fold in range(3)],
            human_by_participant_half=[int(individual[half][:, cell, b].sum()) for half in halves],
            protected_paths=int(protected[cell, b].sum()), candidate_paths=int(pilot[cell, b].sum()),
            protected_image_support=int((protected[cell, b] > 0).sum()),
            candidate_image_support=int((pilot[cell, b] > 0).sum()),
            images_where_candidate_added_rival=int(((pilot[cell, b] > 0) & (protected[cell, b] == 0)).sum())))
    return dict(human_wrong_trials=int(wrong.sum()), by_observed_support=by_state,
        images_with_added_unique_option=int(np.any((pilot[:, :K] > 0) & (protected[:, :K] == 0), axis=1).sum()),
        new_image_option_pairs=int(((pilot[:, :K] > 0) & (protected[:, :K] == 0)).sum()), focal=focal)


def run(registration, digest, output):
    start = process_time()
    lock = read(registration)
    require(bind(registration)["sha256"] == digest and lock["schema"] == SCHEMA
            and lock["status"] == "locked_before_archive_union_analysis"
            and lock["held_outcomes_allowed"] is False and lock["source"] == bind(__file__)
            and lock["readout"] == bind(Path(apply_policy.__code__.co_filename))
            and lock["grouped"] == bind(grouped.__file__) and lock["bounds"] == bind(bound.__file__)
            and lock["archive_adapter"] == bind(archive.__file__) and lock["trial_loader"] == bind(humans.__file__),
            "Use the exact prospectively registered sources")
    previous = read(checked(lock["prior"]))
    pilot = read(archive.bound(lock["pilot"], PILOT_SHA))
    require(pilot["schema"] == "goal38_K4_dominance_verified_native_R3_v1" and pilot["status"] == "verified"
            and pilot["native_paths"] == len(pilot["pairs"]) == 1680 and not pilot["human_outcomes_used"]
            and pilot["technical_anchors_used_as_data"] == 0, "Independently verified paired native bank required")
    data = archive.load()
    _, _, _, _, inner, _ = grouped.prepare(data, K, N)
    protocol = read(checked(data["provenance"]["protocol"]))
    context = protocol["tasks"][archive.TASK]["folds"]["source"][0]
    individual = humans.responses(checked(data["provenance"]["trials"]), archive.TASK, data["ids"],
                                  data["sources"], data["noise"], data["labels"], set(context["train_ids"]))
    candidate, matched, transitions, batches = count_pilot(pilot["pairs"], data)
    metrics = summarize(data, candidate, matched, inner, individual)
    recovered = metrics["by_observed_support"]["protected"]
    merged = metrics["by_observed_support"]["union"]
    for key, prior_key in (("choice_jsd_lower_bound", "jsd_lower_bound"),
                           ("accuracy_mae_lower_bound", "accuracy_error_lower_bound")):
        np.testing.assert_allclose(recovered[key], previous["metrics"][prior_key], rtol=0., atol=1e-14)
        require(merged[key] <= recovered[key] + 1e-14, "Expanded empirical support cannot tighten the bound")
    margin = previous["margin_reference"]
    return save_new(output, dict(schema=SCHEMA, status="ownTRAIN_archived_union_verified",
        registration=bind(registration), images=N, human_rows=int(individual.sum()),
        protected_actual_paths=N * 10, paired_existing_candidate_paths=1680, verified_candidate_batches=batches,
        candidate_changes_on_paired_streams=int(transitions.sum() - np.trace(transitions)),
        transition_labels=[*archive.CLASSES, "tie", "timeout"], paired_transitions=transitions.tolist(),
        metrics=metrics, margin_reference=margin,
        union_floor_exceeds_original_margin=dict(choice_jsd=merged["choice_jsd_lower_bound"] > margin["choice_jsd"],
                                                accuracy_mae=merged["accuracy_mae_lower_bound"] > margin["accuracy_mae"]),
        interpretation=lock["scope"], held_outcomes_read=False, model_promoted=False,
        new_native_paths=0, process_seconds=process_time()-start, recorded_at=now()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    lock = sub.add_parser("register")
    score = sub.add_parser("run")
    score.add_argument("--registration", type=Path, required=True)
    score.add_argument("--sha256", required=True)
    for command in (lock, score):
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(args.output.resolve().parent == OUT.resolve(), "Use the Goal 40 work directory")
    print(register(args.output) if args.action == "register" else run(args.registration, args.sha256, args.output))

