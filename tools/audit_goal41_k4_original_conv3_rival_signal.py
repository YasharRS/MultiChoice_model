"""Compare cached original and W0 Conv3 regional rival information on exact ownTRAIN pixels."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path, PurePosixPath
from time import perf_counter, process_time

from tools import audit_goal39_image_choice_localization as probe
from tools import audit_goal40_k4_conv2_layer_signal as layer
from tools import audit_goal40_k4_global_sensory_signal as global_sensory
from tools import goal39_k4_archive as archive

import numpy as np
from scipy import sparse
from threadpoolctl import threadpool_limits

from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


SCHEMA = "goal41_K4_original_checkpoint_regional_rival_signal_v1"
OUT = archive.WORK / "pooled_human_fit_20261112_v41"
CASES = ("trained", "original")
FILES = dict(
    prior_layer=(layer.OUT / "k4_conv2_layer_signal_01.json",
                 "9bb648087ced6eed84415a76b750bc18991264e96d313111cedeb8e104c8606e"),
    layer_registration=(layer.LOCK, layer.LOCK_SHA),
    original_jpegs=(probe.OUT / "k4_presented_images_01/manifest.json",
                    "5604a5ca9a4c2f456e2c8dc640bea79c929701881f5efdd7ad6ec64e45c56162"),
)
SOURCES = (Path(__file__), Path(layer.__file__), Path(layer.raw.__file__), Path(probe.__file__),
           Path(global_sensory.__file__), Path(archive.__file__))


def fresh(output):
    path = Path(output).resolve()
    require(path.parent == OUT.resolve() and not path.exists(), "Use a fresh Goal41 output")
    return path


def register(output):
    start = process_time()
    output = fresh(output)
    refs = {key: bind(path) for key, (path, _) in FILES.items()}
    require(all(refs[key]["sha256"] == digest for key, (_, digest) in FILES.items()),
            "The verified layer or exact presented JPEG proof changed")
    previous = read(checked(refs["prior_layer"]))
    require(previous["status"] == "ownTRAIN_diagnostic_complete"
            and previous["registration"] == refs["layer_registration"]
            and previous["images"] == layer.N and previous["original_human_rows"] == layer.N * layer.PEOPLE
            and previous["held_outcomes_read"] is False and previous["original_Conv3_metrics_reproduced"] is True,
            "Exact archived protected Conv3 ownTRAIN comparator required")
    cache = read(archive.bound(previous["inputs"]["frozen_raw_Conv3"], layer.raw.MANIFESTS[archive.TASK][0]))
    identities = {case: cache["cases"][case] for case in CASES}
    require(cache["human_data_used"] is False
            and identities["trained"]["checkpoint_sha256"] == archive.CHECKPOINT_SHA256
            and identities["original"]["checkpoint_sha256"] == global_sensory.CHECKPOINT
            and identities["original"]["profile"] == identities["trained"]["profile"] == "gray_background"
            and identities["original"]["model_settings"] == identities["trained"]["model_settings"]
            and identities["original"]["channel_threshold_sha256"] is None
            and identities["trained"]["channel_threshold_sha256"] is not None,
            "Archived original or W0 checkpoint/activation identity changed")
    return save_new(output, dict(
        schema=SCHEMA, status="locked_before_ownTRAIN_target_access", inputs=refs, models=identities,
        source_files=[bind(path) for path in SOURCES], expected_scope=previous["inputs"], task=archive.TASK,
        context="source_0", images=layer.N, sources=112, original_human_rows=layer.N * layer.PEOPLE,
        fixed_epochs=layer.EPOCHS, fixed_ridge=probe.RIDGE, shuffle_seed=probe.SEED, shuffles=probe.PERMUTATIONS,
        primary="Conditional wrong-option Brier against both exact trained W0 Conv3 and complementary-source class/noise.",
        guards="Positive pooled and all three inner-group rival gains against both comparators, whole-source shuffle "
               "tail at most .05 versus class/noise, pooled difficulty no worse than both controls.",
        novelty="Same exact regional cumulative first-event features and grouped estimator for two archived checkpoints. "
                "The earlier global-temporal original arm compared physical Hz after a different fixed connector.",
        interpretation="The two archived checkpoints also differ in per-channel thresholds. This comparison cannot "
                       "isolate a learning-family or threshold effect. A pass would support a separate label-blind "
                       "connector check while a native model remains unqualified.",
        targets_opened=False, held_outcomes_allowed=False, raw_human_uploaded=False, new_native_paths=0,
        registration_process_seconds=process_time()-start, recorded_at=now()))


def matched_epochs(cache, frozen_rows, ids, lengths, jpeg_ref):
    pixels = read(checked(jpeg_ref))
    images = {row["index"]: row for row in pixels["rows"]}
    require(pixels["status"] == "original_JPEGs_verified" and pixels["version"] == 32
            and len(pixels["rows"]) == len(images) == layer.N and images.keys() == set(ids),
            "Original SHA-verified JPEG support differs")
    position = {sample: offset for offset, sample in enumerate(ids)}
    matrices = {case: np.empty((layer.N, layer.FEATURES), dtype=np.float64) for case in CASES}
    row_hashes = {case: {} for case in CASES}
    seen, chunks = set(), []
    for chunk in cache["chunks"]:
        rows_ref = layer.source_ref(chunk, "rows")
        rows = read(checked(rows_ref))
        selected = [(offset, row["row_index"]) for offset, row in enumerate(rows)
                    if row["split"] == "test_noisy" and row["row_index"] in position]
        if not selected:
            continue
        require(len(rows) == chunk["n"], "Frozen rows and regional archive size differ")
        offsets, indices = zip(*selected, strict=True)
        require(not seen.intersection(indices) and len(set(indices)) == len(indices), "Duplicate ownTRAIN cache row")
        seen.update(indices)
        for offset, sample in selected:
            actual, expected, jpeg = rows[offset], frozen_rows[sample], images[sample]
            old = actual["input"]
            require(old == expected["input"] and old["kind"] == "original_TEST_file"
                    and all(actual[k] == expected[k] == jpeg[k] for k in archive.SOURCE_FIELDS)
                    and old["image_sha256"] == jpeg["sha256"]
                    and PurePosixPath(jpeg["relative_path"])
                    == PurePosixPath("4-class/4-class/test_noisy") / old["relative_path"],
                    "Archived original and trained regional rows do not match the presented image")
            checked(dict(path=jpeg["path"], sha256=jpeg["sha256"]))
        array_ref = dict(path=chunk["array_path"], sha256=chunk["sha256"])
        with np.load(checked(array_ref), allow_pickle=False) as data:
            for case in CASES:
                regional = data[f"{case}__regional_sum"]
                require(regional.shape == (len(rows), 30, 400, 3, 3) and regional.dtype == np.uint8,
                        "Unexpected archived regional first-event geometry")
                selected_regional = regional[np.asarray(offsets)]
                row_hashes[case].update((sample, sha256(values.tobytes()).hexdigest())
                                        for sample, values in zip(indices, selected_regional, strict=True))
                matrix = sparse.csr_matrix(selected_regional.reshape(-1, 3600), dtype=np.float64)
                matrices[case][[position[i] for i in indices]] = layer.raw.raw_epochs(
                    matrix, np.arange(len(indices)), lengths)
        chunks.append(dict(rows=rows_ref, arrays=array_ref, selected=len(indices)))
    require(seen == position.keys() and all(np.isfinite(x).all() for x in matrices.values())
            and all(h.keys() == position.keys() for h in row_hashes.values())
            and not np.array_equal(matrices["trained"], matrices["original"]), "Incomplete or duplicate checkpoint arrays")
    row_digests = {case: sha256("".join(hashes[i] for i in ids).encode("ascii")).hexdigest()
                   for case, hashes in row_hashes.items()}
    return matrices, row_digests, chunks


def run(registration, digest, output):
    output = fresh(output)
    receipt = bind(registration)
    lock = read(archive.bound(receipt, digest))
    require(lock["schema"] == SCHEMA and lock["status"] == "locked_before_ownTRAIN_target_access"
            and lock["source_files"] == [bind(path) for path in SOURCES]
            and lock["held_outcomes_allowed"] is False and lock["targets_opened"] is False,
            "Use exact prospective ownTRAIN checkpoint lock")
    start, wall = process_time(), perf_counter()
    targets_opened = False
    try:
        with reserve(archive.WORK / "cpu_fit_slots", timeout=30), threadpool_limits(limits=1):
            previous = read(checked(lock["inputs"]["prior_layer"]))
            layer_lock = read(checked(lock["inputs"]["layer_registration"]))
            cache, frozen_rows, metadata, samples, ids, lengths, protocol, prior, refs = layer.source_plan(
                layer_lock, lock["models"]["trained"])
            require(refs == lock["expected_scope"] and all(cache["cases"][c] == lock["models"][c] for c in CASES),
                    "Exact protected comparator or original checkpoint changed")
            labels, _, cell, inner, train, permutations = layer.partition(samples, ids, protocol)
            matrices, row_digests, chunks = matched_epochs(cache, frozen_rows, ids, lengths,
                                                          lock["inputs"]["original_jpegs"])
            require(permutations.shape == (probe.PERMUTATIONS+1, layer.N)
                    and np.array_equal(permutations[0], np.arange(layer.N)), "Source-profile shuffle shape differs")
            targets_opened = True
            target = archive.original_targets(checked(metadata["trials"]), samples, train)
            with np.load(checked(metadata["targets"]), allow_pickle=False) as old:
                np.testing.assert_allclose(old["full"], target / target.sum(), atol=1e-12, rtol=0.)
            np.testing.assert_array_equal(np.flatnonzero(target.sum(1)), ids)
            np.testing.assert_array_equal(target[ids].sum(1), np.full(layer.N, layer.PEOPLE))
            responses = (target[ids] / layer.PEOPLE)[permutations]
            scores = {case: probe.evaluate_stage(matrices[case], responses, labels, cell, inner) for case in CASES}
            layer.reproduce_reference(scores["trained"], prior)
            layer.reproduce_reference(scores["trained"], previous["scores"]["protected_raw_Conv3"])
            comparison, gates = layer.compare(dict(zip(layer.ARMS, (scores[case] for case in CASES), strict=True)))
        return save_new(output, dict(
            schema=SCHEMA, status="ownTRAIN_diagnostic_complete", registration=receipt, source=bind(__file__),
            task=archive.TASK, context="source_0", images=len(ids), sources=len(train),
            original_human_rows=int(target.sum()), selected_raw_row_sha256_in_order=row_digests,
            rehashed_chunks=chunks, models=lock["models"], exact_W0_comparator_reproduced=True,
            scores=scores, comparison=comparison, gates=gates, supports_causal_class_blind_followup=all(gates.values()),
            ownTRAIN_targets_opened=True, held_outcomes_read=False, new_native_paths=0, model_promoted=False,
            human_fit_accepted=False, process_seconds=process_time()-start, wall_seconds=perf_counter()-wall,
            recorded_at=now()))
    except Exception as error:
        save_new(output, dict(schema=SCHEMA, status="execution_failed", registration=receipt, source=bind(__file__),
            error_type=type(error).__name__, error=str(error), ownTRAIN_targets_opened=targets_opened,
            held_outcomes_read=False, new_native_paths=0, process_seconds=process_time()-start,
            wall_seconds=perf_counter()-wall, recorded_at=now()))
        raise


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("register").add_argument("--output", type=Path, required=True)
    score = sub.add_parser("run")
    score.add_argument("--registration", type=Path, required=True)
    score.add_argument("--sha256", required=True)
    score.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(register(args.output) if args.action == "register" else run(args.registration, args.sha256, args.output))
