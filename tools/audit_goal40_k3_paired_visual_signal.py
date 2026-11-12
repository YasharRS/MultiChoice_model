"""Compare one cached K3 STDP checkpoint with the protected regional representation."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from time import perf_counter, process_time

from tools import audit_goal39_image_choice_localization as probe
from tools import audit_goal39_raw_regional_signal as raw
from tools import audit_goal40_k3_regional_onset as scope

import numpy as np
from threadpoolctl import threadpool_limits

from bridge import frozen_case_data, paired_learning_data
from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


SCHEMA = "goal40_K3_archived_paired_visual_signal_v1"
TASK = "3class"
PAIRED = probe.WORK / "kaggle_parallel_vision/20261031t201300z-paired-learning-cache-v1/verified_01/comparison.json"
PAIRED_SHA = "45eb41b3bee7a1d0540d78f01287eaafff3634228ed5ad927bf14ec774eef0ed"
CHECKPOINT = "e686a2f2c9f603d6f725914d8624ac07d141f7ce8ce18f582c2fabe79fc13152"
PRIOR = probe.OUT / "raw_regional_signal_01.json"
SCOPE = scope.OUT / "k3_regional_onset_registration_01.json"
SCOPE_SHA = "15fe7a6f554a74f1880fc458946867784a32be9211e85494d5b7a1015694ccdc"
INPUT_MATCH_KEYS = ("row_index", "canonical_index", "split", "source_id", "label", "noise_level", "input")
ARMS = ("protected", "class_stdp")
SOURCE_FILES = (Path(__file__), Path(probe.__file__), Path(raw.__file__), Path(scope.__file__),
                Path(scope.human.__file__), Path(scope.protected.__file__), Path(scope.archive.__file__),
                Path(frozen_case_data.__file__), Path(paired_learning_data.__file__))


def register(output):
    scope.source_scope(output)
    start = process_time()
    scope_ref = bind(SCOPE)
    require(scope_ref["sha256"] == SCOPE_SHA, "Original outcome-blind source scope changed")
    original = read(checked(scope_ref))
    prior_ref = read(probe.ROOT / "research/GOAL39_EXECUTION_20261112.json")["references"]["raw_regional_signal_01"]
    require(checked(prior_ref) == PRIOR.resolve(), "Original regional score reference differs")
    prior = read(checked(prior_ref))
    prior_lock = read(checked(prior["registration"]))
    require(prior["status"] == "ownTRAIN_raw_region_signal_complete" and not prior["held_outcomes_read"]
            and prior_lock["manifests"][TASK] == original["inputs"]["visual_manifest"]
            and prior_lock["fixed_ridge"] == probe.RIDGE and prior_lock["permutations"] == probe.PERMUTATIONS,
            "Use the original Goal39 regional probe and frozen visual checkpoint")
    paired_ref = bind(PAIRED)
    require(paired_ref["sha256"] == PAIRED_SHA, "Unexpected alternative visual archive")
    alternate = read(checked(paired_ref))
    identity = alternate["cases"]["class_stdp"]
    require(identity["checkpoint_sha256"] == CHECKPOINT and identity["learning_family"] == "multiwinner_class_modulated"
            and not alternate["human_data_used"], "Unexpected checkpoint or supervision")
    protected_plan = scope.protected.load_plan(scope.archive.REGISTRATION, scope.archive.REGISTRATION_SHA256)
    return save_new(output, dict(
        schema=SCHEMA, status="locked_before_scoring", source_files=[bind(p) for p in SOURCE_FILES],
        scope=scope_ref, prior=prior_ref, paired=paired_ref, protected=prior_lock["manifests"][TASK],
        choice_counts=protected_plan["inputs"]["counts"], frozen_schedule=protected_plan["inputs"]["frozen_inputs"],
        candidate_checkpoint=CHECKPOINT, context="original protocol_01 source_0 ownTRAIN",
        images=420, original_human_rows=8400,
        representation="Same 3600 regional first-event features, summarized in three cumulative physical epochs.",
        fixed_epochs=probe.EPOCHS, fixed_ridge=probe.RIDGE, permutations=probe.PERMUTATIONS, seed=probe.SEED,
        primary="Conditional wrong-alternative Brier. Reuse the identical original Goal39 probe and 499 within-class, "
                "within-inner-fold permutations of whole source profiles for both frozen checkpoints.",
        gate="Positive pooled and each inner-source-fold wrong-alternative gains over both the protected checkpoint "
             "and class/noise. Require candidate tail fraction at most .05 against its class/noise shuffle "
             "and no worse pooled difficulty Brier versus either comparator.",
        limitations="The class-conditioned probe and shared shuffle benchmark are diagnostic. The candidate shuffle "
                    "tail is for image-response association under the registered exchangeability scheme. "
                    "The comparison does not identify a learning-family effect or qualify a connector or native model.",
        targets_loaded=False, held_outcomes_allowed=False,
        registration_process_seconds=process_time()-start, recorded_at=now()))


def compare(reports):
    result = {}
    for component in probe.COMPONENTS:
        reference, candidate = (reports[arm][component] for arm in ARMS)
        np.testing.assert_allclose(candidate["baseline_loss"], reference["baseline_loss"], rtol=0., atol=1e-12)
        result[component] = dict(
            pooled_gain_over_protected=reference["probe_loss"]-candidate["probe_loss"],
            pooled_gain_over_class_noise=candidate["gain"],
            fold_gains_over_protected=[a-b for a, b in zip(candidate["fold_gains"], reference["fold_gains"], strict=True)],
            fold_gains_over_class_noise=candidate["fold_gains"],
            candidate_shuffle_tail_fraction=candidate["permutation_tail_fraction"])
    primary, difficulty = result["wrong_alternative"], result["difficulty"]
    passed = bool(primary["pooled_gain_over_protected"] > 0. and primary["pooled_gain_over_class_noise"] > 0.
                  and min(primary["fold_gains_over_protected"]) > 0.
                  and min(primary["fold_gains_over_class_noise"]) > 0.
                  and primary["candidate_shuffle_tail_fraction"] <= .05
                  and difficulty["pooled_gain_over_protected"] >= -1e-12
                  and difficulty["pooled_gain_over_class_noise"] >= -1e-12)
    return result, passed


def matching_features(lock, ids, sources, labels, noise, lengths):
    references = {}
    matrices = {}
    prior_rows = None
    for name, loader, case, expected in (
        ("protected", frozen_case_data.load_case, "trained", raw.MANIFESTS[TASK][1]),
        ("class_stdp", paired_learning_data.load_case, "class_stdp", CHECKPOINT),
    ):
        proof = checked(lock["protected" if name == "protected" else "paired"])
        archive = loader(proof, case, "test_noisy", "regional_sum")
        rows = archive["rows"]
        require(len(rows) == 540 and tuple(archive["classes"]) == scope.protected.CLASSES
                and archive["provenance"]["checkpoint_sha256"] == expected, "Archive visual identity differs")
        current = [tuple(rows[i][field] for field in INPUT_MATCH_KEYS) for i in ids]
        for row, i, src, label, level in zip(current, ids, sources, labels, noise, strict=True):
            require((row[0], row[3], row[4], row[5]) == (i, src, label, level),
                    "The checkpoint cache does not match the human stimulus")
        if name == "protected":
            prior_rows = current
        else:
            require(current == prior_rows, "The checkpoints did not see identical pixels in identical order")
        references[name] = archive["provenance"]
        matrices[name] = raw.raw_epochs(archive["matrices"]["times"], ids, lengths)
        require(matrices[name].shape == (420, 10800) and np.isfinite(matrices[name]).all(),
                "Original regional feature geometry differs")
        del archive
    require(not np.array_equal(matrices["protected"], matrices["class_stdp"]),
            "Distinct checkpoints yielded duplicate regional summaries")
    return matrices, references


def run(registration, digest, output):
    scope.source_scope(output)
    start, wall = process_time(), perf_counter()
    targets_opened = False
    try:
        lock = read(registration)
        require(bind(registration)["sha256"] == digest and lock["schema"] == SCHEMA
                and lock["status"] == "locked_before_scoring" and lock["source_files"] == [bind(p) for p in SOURCE_FILES]
                and lock["candidate_checkpoint"] == CHECKPOINT and lock["held_outcomes_allowed"] is False,
                "Use the exact prospective checkpoint-comparison registration")
        refs = read(checked(lock["scope"]))["inputs"]
        earlier = read(checked(lock["prior"]))["tasks"][TASK]
        with reserve(probe.WORK/"cpu_fit_slots", timeout=30), threadpool_limits(limits=1):
            ids, sources, labels, noise, cell, inner, allowed = scope.stimulus_rows(refs["protocol"], refs["worker"])
            blocks = defaultdict(list)
            for source in sorted(allowed):
                indices = np.flatnonzero(sources == source)
                indices = indices[np.argsort(noise[indices])]
                require(len(set(inner[indices])) == 1, "A source profile crossed inner folds")
                blocks[int(labels[indices[0]]), int(inner[indices[0]])].append(indices)
            shuffled = probe.permutations(list(blocks.values()), len(ids))
            require(np.all(cell[shuffled] == cell[None, :]) and np.all(inner[shuffled] == inner[None, :]),
                    "A shuffle left its class/noise or inner-fold group")
            lengths = np.diff(np.rint(np.linspace(50., 1050., 31) / .1)) * .0001
            with np.load(checked(lock["frozen_schedule"]), allow_pickle=False) as schedule:
                np.testing.assert_array_equal(schedule["bin_lengths_seconds"], lengths)
                np.testing.assert_array_equal(schedule["index"], ids)
            matrices, provenance = matching_features(lock, ids, sources, labels, noise, lengths)
            targets_opened = True
            responses = scope.human.responses(checked(refs["trials"]), TASK, ids, sources, noise, labels, allowed)
            target = responses.mean(0)
            with np.load(checked(lock["choice_counts"]), allow_pickle=False) as source:
                weights = source["full"]
            np.testing.assert_array_equal(np.flatnonzero(weights.sum(1)), ids)
            np.testing.assert_allclose(weights[ids] / weights[ids].sum(1, keepdims=True), target, rtol=0., atol=1e-12)
            reports = {name: probe.evaluate_stage(matrices[name], target[shuffled], labels, cell, inner)
                       for name in ARMS}
        for component in probe.COMPONENTS:
            expected = earlier["outcomes"][component]
            observed = reports["protected"][component]
            for field in ("gain", "permutation_tail_fraction", "null_q95", "baseline_loss", "probe_loss", "fold_gains"):
                np.testing.assert_allclose(observed[field], expected[field], rtol=0., atol=1e-12)
        comparison, supported = compare(reports)
        return save_new(output, dict(schema=SCHEMA, status="ownTRAIN_diagnostic_complete",
            registration=bind(registration), images=len(ids), sources=len(allowed),
            human_rows=len(ids)*len(responses), original_regional_metrics_reproduced=True,
            checkpoint_provenance=provenance, reports=reports, comparison=comparison,
            supports_visual_followup=supported, held_outcomes_read=False, native_paths=0, new_GPU_jobs=0,
            process_seconds=process_time()-start, wall_seconds=perf_counter()-wall, recorded_at=now()))
    except Exception as error:
        save_new(output, dict(schema=SCHEMA, status="execution_failed", registration=bind(registration),
            error_type=type(error).__name__, error=str(error), ownTRAIN_targets_opened=targets_opened,
            held_outcomes_read=False, native_paths=0, process_seconds=process_time()-start,
            wall_seconds=perf_counter()-wall, recorded_at=now()))
        raise


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    lock = sub.add_parser("register")
    execute = sub.add_parser("run")
    for command in (lock, execute):
        command.add_argument("--output", required=True, type=Path)
    execute.add_argument("--registration", required=True, type=Path)
    execute.add_argument("--sha256", required=True)
    args = parser.parse_args()
    print(register(args.output) if args.action == "register" else run(args.registration, args.sha256, args.output))
