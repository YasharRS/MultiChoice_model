"""Score the prospectively registered K4 Conv2 ownTRAIN assay against raw Conv3."""
from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter, process_time

# The original scorer sets thread limits before importing its numerical libraries.
from tools import audit_goal39_image_choice_localization as probe
from tools import audit_goal39_raw_regional_signal as raw
from tools import goal39_k4_archive as archive
from tools.audit_goal40_k4_global_sensory_signal import partition

import numpy as np
from scipy import sparse
from threadpoolctl import threadpool_limits

from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


OUT = probe.WORK / "pooled_human_fit_20261112_v40"
LOCK = probe.ROOT / "research/GOAL40_K4_CONV2_LAYER_ASSAY_20261112.json"
LOCK_SHA = "2959d1d0c36fe088847874483494127dcda0a912bafbfed11003002ad11b367e"
SCHEMA = "goal40_K4_exact_conv2_layer_signal_v1"
BANK_SCHEMA = "goal40_K4_conv2_bank_review_v1"
ARMS = ("protected_raw_Conv3", "protected_raw_Conv2")
EPOCHS = [[start, end] for start, end in probe.EPOCHS]
SHAPE = (3, 400, 3, 3)
N = archive.TRAIN_IMAGES
PEOPLE = archive.HUMANS_PER_IMAGE
FEATURES = int(np.prod(SHAPE))
EXACT_METRICS = ("gain", "baseline_loss", "probe_loss", "fold_gains", "null_q95",
                 "permutation_tail_fraction")


def source_ref(record, key):
    return dict(path=record[key + "_path"], sha256=record[key + "_sha256"])


def reviewed_bank(proof_path, digest, lock_ref, lock):
    path = proof_path.resolve(strict=True)
    receipt = bind(path)
    require(receipt["sha256"] == digest, "Use the independently sealed terminal Conv2 bank proof")
    proof = read(path)
    require(proof["schema"] == BANK_SCHEMA and proof["status"] == "verified_exact_cuda_conv2_bank"
            and proof["registration"] == lock_ref and proof["observed_parent"] == lock["observed_parent"]
            and proof["checkpoint_sha256"] == archive.CHECKPOINT_SHA256
            and proof["epochs"] == EPOCHS and proof["images"] == proof["exact_conv3_rows"] == N
            and proof["held_outcomes_opened"] is False and proof["raw_human_uploaded"] is False
            and isinstance(proof["chunks"], list) and proof["chunks"],
            "Exact ownTRAIN Conv2 bank, all-row parity and scope proof required")
    parent = read(checked(lock["observed_parent"]))
    fixture = read(checked(parent["provenance"]["fixture"]))
    require(parent["classification"] == "exact_cuda_conv3_parity_verified"
            and parent["runtime_cuda_verified"] is True and parent["fixture_passed"] is True
            and parent["forwards_completed"] == parent["exact_rows"] == 5
            and parent["human_outcomes_opened"] is False
            and proof["original_order_sha256"] == fixture["sample_order_sha256"]
            and fixture["model"]["checkpoint_sha256"] == archive.CHECKPOINT_SHA256
            and fixture["epochs"] == EPOCHS, "Exact original image order or T4 canary identity changed")
    return proof, receipt, fixture["model"]


def source_plan(lock, model):
    localization = read(checked(lock["original_choice_localization"]))
    raw_report = read(checked(lock["original_raw_regional"]))
    prior = read(checked(lock["original_conditional_context"]))
    localization_lock = read(checked(localization["registration"]))
    raw_lock = read(checked(raw_report["registration"]))
    require(localization["schema"] == probe.SCHEMA
            and localization["status"] == "ownTRAIN_image_association_complete"
            and raw_report["schema"] == raw.SCHEMA
            and raw_report["status"] == "ownTRAIN_raw_region_signal_complete"
            and prior["status"] == "ownTRAIN_diagnostic_complete"
            and all(item["held_outcomes_read"] is False for item in (localization, raw_report, prior))
            and localization_lock["source"] == bind(probe.__file__)
            and localization_lock["adapters"][archive.TASK] == bind(archive.__file__)
            and raw_lock["source"] == bind(raw.__file__)
            and localization_lock["fixed_epoch_bins"] == EPOCHS
            and localization_lock["shuffle_seed"] == probe.SEED == 0
            and raw_lock["fixed_ridge"] == localization_lock["fixed_ridge"] == probe.RIDGE == 1.
            and raw_lock["permutations"] == localization_lock["permutations"] == probe.PERMUTATIONS == 499,
            "The sealed original grouped ridge, shuffle or Conv3 study differs")
    metadata = localization["tasks"][archive.TASK]["provenance"]
    protocol = read(archive.bound(metadata["protocol"], archive.PROTOCOL_SHA256))
    inspection = read(checked(metadata["source_inspection"]))
    features = inspection["features"]
    fold = protocol["tasks"][archive.TASK]["folds"]["source"][0]
    samples = features["samples"]
    allowed = set(fold["train_ids"])
    ids = [i for i, row in enumerate(samples) if row["source_id"] in allowed]
    lengths = np.asarray(features["lengths_s"])
    ticks = np.rint(np.linspace(50., 1050., 31) / .1)
    np.testing.assert_array_equal(lengths, np.diff(ticks * .1) / 1000.)
    require(inspection["status"] == "verified_inputs_no_fit" and inspection["task"] == archive.TASK
            and tuple(features["classes"]) == archive.CLASSES
            and features["case_identity"]["checkpoint_sha256"] == archive.CHECKPOINT_SHA256
            and fold["fold"] == 0 and fold["train_signature"] == metadata["train_signature"] == archive.TRAIN_SIGNATURE
            and len(samples) == archive.IMAGES and len(ids) == N and len(allowed) == 112
            and not allowed & set(fold["validation_ids"])
            and metadata["trials"]["sha256"] == protocol["dataset"]["trials_sha256"]
            and raw_report["tasks"][archive.TASK]["feature_count"] == FEATURES,
            "Original K4 source_0 identity, outcome table or clock differs")
    manifest = raw_lock["manifests"][archive.TASK]
    cache_path = archive.bound(manifest, raw.MANIFESTS[archive.TASK][0])
    cache = read(cache_path)
    require(cache["schema"] == "verified_frozen_SNN_cases_v1" and cache["status"] == "verified"
            and cache["task"] == archive.TASK and tuple(cache["classes"]) == archive.CLASSES
            and cache["cases"]["trained"] == model, "Raw Conv3 is not from the same protected frozen SNN")
    for name in ("jobs_manifest", "inventory", "input_audit"):
        checked(dict(path=cache[name], sha256=cache[name + "_sha256"]))
    spec = cache["splits"]["test_noisy"]
    frozen_rows = read(checked(source_ref(spec, "samples")))
    require(spec["n"] == len(frozen_rows) == archive.IMAGES
            and all(row["row_index"] == i and row["split"] == "test_noisy"
                    and all(row[key] == samples[i][key] for key in archive.SOURCE_FIELDS)
                    for i, row in enumerate(frozen_rows)),
            "Original archived raw Conv3 stimulus metadata does not align")
    refs = dict(protocol=metadata["protocol"], visual_inspection=metadata["source_inspection"],
                frozen_raw_Conv3=manifest, prior_raw_registration=raw_report["registration"],
                prior_localization_registration=localization["registration"],
                ownTRAIN_trials=metadata["trials"], ownTRAIN_target=metadata["targets"])
    return (cache, frozen_rows, metadata, samples, ids, lengths, protocol,
            raw_report["tasks"][archive.TASK]["outcomes"], refs)


def frozen_conv3(cache, frozen_rows, ids, lengths):
    """Stream the matching raw first-event rows into the original epoch operator."""
    index = {sample: row for row, sample in enumerate(ids)}
    seen = set()
    output = np.empty((N, FEATURES), dtype=np.float64)
    for chunk in cache["chunks"]:
        rows = read(checked(source_ref(chunk, "rows")))
        selected = [(offset, row["row_index"]) for offset, row in enumerate(rows)
                    if row["split"] == "test_noisy" and row["row_index"] in index]
        if not selected:
            continue
        require(len(rows) == chunk["n"], "Archived Conv3 chunk row count differs")
        offsets, sample_indices = zip(*selected, strict=True)
        require(not seen.intersection(sample_indices) and len(set(sample_indices)) == len(sample_indices),
                "Duplicate archived Conv3 row in ownTRAIN")
        seen.update(sample_indices)
        for offset, sample in selected:
            actual, expected = rows[offset], frozen_rows[sample]
            require(all(actual[key] == expected[key] for key in archive.SOURCE_FIELDS)
                    and actual["input"] == expected["input"], "Archived Conv3 chunk does not match selected JPEGs")
        with np.load(checked(dict(path=chunk["array_path"], sha256=chunk["sha256"])), allow_pickle=False) as data:
            stored = data["trained__regional_sum"]
            require(stored.dtype == np.uint8 and stored.shape == (len(rows), 30, 400, 3, 3),
                    "Archived Conv3 regional first-event storage differs")
            regional = stored[np.asarray(offsets)]
        matrix = sparse.csr_matrix(regional.reshape(-1, 3600), dtype=np.float64)
        output[[index[sample] for sample in sample_indices]] = raw.raw_epochs(
            matrix, np.arange(len(selected)), lengths)
    require(seen == set(ids) and np.isfinite(output).all(), "Incomplete ownTRAIN archived raw Conv3 reference")
    return output


def exact_conv2(proof, frozen_rows, ids):
    index = {sample: row for row, sample in enumerate(ids)}
    seen = set()
    paths = set()
    output = np.empty((N, FEATURES), dtype=np.float32)
    for chunk in proof["chunks"]:
        rows = chunk["rows"]
        indices = [row["index"] for row in rows]
        path = checked(chunk["artifact"])
        require(rows and path not in paths and len(set(indices)) == len(indices)
                and not seen.intersection(indices) and set(indices) <= set(index),
                "A verified Conv2 chunk has duplicate, unknown or outer-held indices")
        paths.add(path)
        seen.update(indices)
        for row in rows:
            expected = frozen_rows[row["index"]]
            require(all(row[key] == expected[key] for key in archive.SOURCE_FIELDS)
                    and row["jpeg_sha256"] == expected["input"]["image_sha256"]
                    and expected["input"]["kind"] == "original_TEST_file",
                    "Conv2 and protected Conv3 did not see identical presented JPEGs")
        with np.load(path, allow_pickle=False) as data:
            values = data["conv2_epoch_regional"]
            if "indices" in data:
                stored = data["indices"]
                require(stored.dtype.kind in "iu", "Conv2 stored sample indices must be integers")
                np.testing.assert_array_equal(stored, indices)
        require(values.shape == (len(indices), *SHAPE) and values.dtype == np.float32
                and np.isfinite(values).all() and (values >= 0.).all() and (values <= 100.).all()
                and (np.diff(values, axis=1) >= 0.).all(), "Invalid verified Conv2 first-event epoch summaries")
        output[[index[sample] for sample in indices]] = values.reshape(len(indices), FEATURES)
    require(seen == set(ids) and np.isfinite(output).all(), "Verified Conv2 and raw Conv3 coverage differs")
    return output


def reproduce_reference(reference, recorded):
    for endpoint in probe.COMPONENTS:
        for field in EXACT_METRICS:
            np.testing.assert_allclose(reference[endpoint][field], recorded[endpoint][field], atol=1e-12, rtol=0.)
        current = reference[endpoint]["cells"]
        original = recorded[endpoint]["cells"]
        require(len(current) == len(original) == 20, "Original raw Conv3 did not cover all class/noise cells")
        for actual, expected in zip(current, original, strict=True):
            require(all(actual[field] == expected[field] for field in ("label", "noise", "images")),
                    "Original raw Conv3 cell identities differ")
            np.testing.assert_allclose(actual["wrong_mass"], expected["wrong_mass"], atol=1e-12, rtol=0.)
            if expected["gain"] is None:
                require(actual["gain"] is None, "An empty original wrong-response cell changed")
            else:
                np.testing.assert_allclose(actual["gain"], expected["gain"], atol=1e-12, rtol=0.)


def compare(scores):
    comparison = {}
    for endpoint in probe.COMPONENTS:
        reference, candidate = (scores[arm][endpoint] for arm in ARMS)
        np.testing.assert_allclose(reference["baseline_loss"], candidate["baseline_loss"], atol=1e-12, rtol=0.)
        comparison[endpoint] = dict(
            pooled_gain_vs_Conv3=reference["probe_loss"] - candidate["probe_loss"],
            pooled_gain_vs_class_noise=candidate["gain"],
            three_group_gains_vs_Conv3=[new - old for new, old in
                                       zip(candidate["fold_gains"], reference["fold_gains"], strict=True)],
            three_group_gains_vs_class_noise=candidate["fold_gains"],
            shuffle_tail_vs_class_noise=candidate["permutation_tail_fraction"])
    rival, difficulty = (comparison[key] for key in ("wrong_alternative", "difficulty"))
    gates = dict(
        pooled_wrong_Brier_positive_vs_both=min(rival["pooled_gain_vs_Conv3"],
                                               rival["pooled_gain_vs_class_noise"]) > 0.,
        all_group_wrong_Brier_positive_vs_both=min(rival["three_group_gains_vs_Conv3"] +
                                                  rival["three_group_gains_vs_class_noise"]) > 0.,
        conditional_shuffle_tail_at_most_05=rival["shuffle_tail_vs_class_noise"] <= .05,
        pooled_difficulty_Brier_nonworse_vs_both=min(difficulty["pooled_gain_vs_Conv3"],
                                                    difficulty["pooled_gain_vs_class_noise"]) >= -1e-12)
    return comparison, gates


def assay(proof_path, proof_sha, output):
    output = output.resolve()
    require(output.parent == OUT.resolve() and not output.exists(), "Use a new Goal40 assay output")
    lock_ref = bind(LOCK)
    lock = read(archive.bound(lock_ref, LOCK_SHA))
    require(lock["schema"] == "goal40_K4_prospective_exact_conv2_layer_assay_v1"
            and lock["status"] == "prospective_before_full_extraction_or_human_scoring"
            and lock["held_outcomes_allowed"] is False and lock["raw_human_uploaded"] is False
            and lock["wang_paths_added"] == 0 and lock["original_acceptance_unchanged"] is True,
            "Original prospective layer-assay protocol required")
    proof, proof_ref, model = reviewed_bank(proof_path, proof_sha, lock_ref, lock)
    start, wall = process_time(), perf_counter()
    targets_opened = False
    try:
        with reserve(probe.WORK / "cpu_fit_slots", timeout=30), threadpool_limits(limits=1):
            cache, frozen_rows, metadata, samples, ids, lengths, protocol, prior, refs = source_plan(lock, model)
            labels, _, cell, inner, train, permutations = partition(samples, ids, protocol)
            require(permutations.shape == (500, N) and np.array_equal(permutations[0], np.arange(N)),
                    "Original whole-source profile permutations differ")
            matrices = {ARMS[0]: frozen_conv3(cache, frozen_rows, ids, lengths),
                        ARMS[1]: exact_conv2(proof, frozen_rows, ids)}
            require(not np.array_equal(*matrices.values()), "Conv2 and Conv3 cannot be the same copied bank")
            print("Verified original ownTRAIN source split and all 560 Conv2 and Conv3 pairs", flush=True)
            targets_opened = True
            original = archive.original_targets(checked(metadata["trials"]), samples, train)
            with np.load(checked(metadata["targets"]), allow_pickle=False) as target:
                pooled = target["full"]
            np.testing.assert_array_equal(np.flatnonzero(original.sum(1)), ids)
            np.testing.assert_array_equal(original[ids].sum(1), np.full(N, PEOPLE))
            np.testing.assert_allclose(pooled, original / original.sum(), atol=1e-12, rtol=0.)
            responses = (original[ids] / PEOPLE)[permutations]
            scores = {}
            for name, x in matrices.items():
                scores[name] = probe.evaluate_stage(x, responses, labels, cell, inner)
                if name == ARMS[0]:
                    reproduce_reference(scores[name], prior)
                print(f"{name}: fixed grouped ridge and 499 shuffles complete", flush=True)
        comparison, gates = compare(scores)
        return save_new(output, dict(schema=SCHEMA, status="ownTRAIN_diagnostic_complete", registration=lock_ref,
            verified_Conv2_bank=proof_ref, source=bind(__file__), inputs=refs,
            task=archive.TASK, context="source_0", images=N, sources=len(train), original_human_rows=int(original.sum()),
            feature_count_per_arm=FEATURES, epochs=EPOCHS, ridge=probe.RIDGE, shuffle_seed=probe.SEED,
            grouped_permutations=probe.PERMUTATIONS, original_Conv3_metrics_reproduced=True,
            scores=scores, comparison=comparison, gates=gates, supports_causal_class_blind_followup=all(gates.values()),
            held_outcomes_read=False, human_fit_accepted=False, model_promoted=False, new_Wang_paths=0,
            scope_note="Class-conditioned grouped ownTRAIN association. The shuffle tail measures association versus "
                       "class/noise. Gains over Conv3 are paired descriptive contrasts. A pass only licenses a "
                       "separate causal class-blind connector check.",
            process_seconds=process_time()-start, wall_seconds=perf_counter()-wall, recorded_at=now()))
    except Exception as error:
        save_new(output, dict(schema=SCHEMA, status="execution_failed", registration=lock_ref,
            verified_Conv2_bank=proof_ref, source=bind(__file__), error_type=type(error).__name__, error=str(error),
            ownTRAIN_targets_opened=targets_opened, held_outcomes_read=False, new_Wang_paths=0,
            process_seconds=process_time()-start, wall_seconds=perf_counter()-wall, recorded_at=now()))
        raise


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("proof", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--proof-sha256", required=True)
    args = parser.parse_args()
    print(assay(args.proof, args.proof_sha256, args.output))

