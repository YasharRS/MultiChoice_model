"""Compare the threshold-only K4 Conv3 cache on the original source_0 ownTRAIN grouping."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from time import perf_counter, process_time

from tools import audit_goal41_k4_original_conv3_rival_signal as previous
from tools import audit_goal41_k4_early_spatial_cue as early
from tools import audit_goal41_k4_static_visual_head as static
import numpy as np
from scipy import sparse


OUT = previous.OUT.with_name("pooled_human_fit_20261112_v42")
SCHEMA = "goal42_K4_physical_initial_regional_rival_signal_v1"
REPORT_SHA = "4bb6ca88745b1076657c9c85e78dd280cff2db1821c41baac75d2f1d64aeb537"
REGISTRATION_SHA = "fc3cc86cb39d33da9797340f3190a8313543f938af706a0da6bb288a80ee7ea2"
CHANNEL_THRESHOLD_SHA = "28df293fdd3fae95fcbc226fb882db6e533bc8b272446409626db0c0a7e6c210"
CASES = ("trained", "original", "physical_initial")
SOURCES = tuple(Path(module.__file__) for module in (previous, early, static))


def fresh(path):
    path = Path(path).resolve()
    previous.require(path.parent == OUT.resolve() and not path.exists(), "Use a fresh Goal42 output")
    return path


def design():
    report_ref = previous.bind(previous.OUT / "k4_original_conv3_rival_signal_01.json")
    old = previous.read(previous.archive.bound(report_ref, REPORT_SHA))
    registration = previous.read(previous.archive.bound(old["registration"], REGISTRATION_SHA))
    previous.require(old["status"] == "ownTRAIN_diagnostic_complete"
                     and old["exact_W0_comparator_reproduced"] is True and old["held_outcomes_read"] is False
                     and old["images"] == 560 and old["sources"] == 112 and old["original_human_rows"] == 11200
                     and old["models"] == registration["models"] and registration["fixed_ridge"] == 1.
                     and registration["shuffles"] == 499
                     and registration["source_files"] == [previous.bind(path) for path in previous.SOURCES],
                     "Exact original-versus-W0 grouped comparison required")
    cache_ref = registration["expected_scope"]["frozen_raw_Conv3"]
    cache = previous.read(previous.archive.bound(cache_ref, previous.layer.raw.MANIFESTS["4class"][0]))
    identities = {case: cache["cases"][case] for case in CASES}
    trained, original, physical = (identities[case] for case in CASES)
    previous.require(cache["source_split_disjoint"] is True and cache["all_original_TEST_pixels_and_features_match"] is True
                     and cache["human_data_used"] is False and old["models"] == dict(trained=trained, original=original)
                     and {key: value for key, value in physical.items() if key != "channel_threshold_sha256"}
                     == {key: value for key, value in original.items() if key != "channel_threshold_sha256"}
                     and physical["channel_threshold_sha256"] == trained["channel_threshold_sha256"] == CHANNEL_THRESHOLD_SHA
                     and original["channel_threshold_sha256"] is None and trained["checkpoint_sha256"] != physical["checkpoint_sha256"]
                     and all(row["model_settings"] == trained["model_settings"] and row["profile"] == "gray_background"
                             for row in identities.values()), "Threshold-only comparison or exact case identities changed")
    design_record = dict(
        schema=SCHEMA, status="locked_before_targets", source_files=[previous.bind(path)
            for path in (Path(__file__), *SOURCES, *previous.SOURCES[1:])],
        prior_report=report_ref, prior_registration=old["registration"], frozen_cache=cache_ref,
        original_source_scope=registration["expected_scope"], jpeg_manifest=registration["inputs"]["original_jpegs"],
        layer_registration=registration["inputs"]["layer_registration"], models=identities, task="4class",
        context="source_0", images=560, sources=112, original_human_rows=11200,
        fixed_epochs=previous.layer.EPOCHS, fixed_ridge=previous.probe.RIDGE, shuffle_seed=previous.probe.SEED,
        shuffles=previous.probe.PERMUTATIONS,
        method="All three cached cases on the same 560 verified JPEGs, first-event raw Conv3 regional counts "
               "and the exact original physical cumulative epochs, grouped ridge and whole-source permutations.",
        primary="Physical_initial must improve conditional wrong-option Brier pooled and in all three "
                "source groups against exact trained W0 and complementary-source class/noise baseline. "
                "Preserve original permutation tail and difficulty guards.",
        focal="At .92, separately improve the conditional binary reciprocal Brier over both "
              "exact W0 and class/noise, for Cup→Pear and Pear→Cup. No fitted setting, pooling or window selection.",
        attribution="Original versus physical_initial changes only cached channel thresholds. "
                    "Physical_initial versus trained preserves activation thresholds and varies the checkpoint. "
                    "Same method for all three. The original comparator is diagnostic, not selected.",
        outcome_scope="Sealed original source_0 ownTRAIN aggregate choices only after cue and registrations lock. "
                      "No new training, imagery, native execution or outside-fold outcomes.",
        targets_opened=False, held_outcomes_allowed=False, new_native_paths=0,
    )
    return design_record, old


def physical_epochs(chunks, ids, lengths):
    position = {sample: offset for offset, sample in enumerate(ids)}
    output = np.empty((len(ids), previous.layer.FEATURES), dtype=float)
    hashes = {}
    for chunk in chunks:
        rows = previous.read(previous.checked(chunk["rows"]))
        selected = [(offset, row["row_index"]) for offset, row in enumerate(rows)
                    if row["split"] == "test_noisy" and row["row_index"] in position]
        previous.require(len(selected) == chunk["selected"], "Selected JPEG-proof chunk support changed")
        offsets, indices = zip(*selected, strict=True)
        previous.require(not hashes.keys() & set(indices), "Physical_initial duplicate ownTRAIN row")
        with np.load(previous.checked(chunk["arrays"]), allow_pickle=False) as file:
            raw = file["physical_initial__regional_sum"]
            previous.require(raw.shape == (len(rows), 30, 400, 3, 3) and raw.dtype == np.uint8,
                             "Physical_initial archived first-event geometry changed")
            selected_values = raw[np.asarray(offsets)]
        hashes.update((sample, sha256(values.tobytes()).hexdigest())
                      for sample, values in zip(indices, selected_values, strict=True))
        matrix = sparse.csr_matrix(selected_values.reshape(-1, 3600), dtype=np.float64)
        output[[position[i] for i in indices]] = previous.layer.raw.raw_epochs(
            matrix, np.arange(len(indices)), lengths)
    previous.require(set(hashes) == set(ids) and np.isfinite(output).all(), "Incomplete physical_initial cache")
    return output, sha256("".join(hashes[i] for i in ids).encode("ascii")).hexdigest()


def run(registration, digest, output):
    output = fresh(output)
    pretarget = fresh(output.with_name(output.stem + "_pretarget.json"))
    receipt = previous.bind(registration)
    lock = previous.read(previous.archive.bound(receipt, digest))
    start, wall, opened = process_time(), perf_counter(), False
    try:
        with previous.reserve(previous.archive.WORK / "cpu_fit_slots", timeout=30), previous.threadpool_limits(limits=1):
            expected, old = design()
            previous.require({key: value for key, value in lock.items() if key != "recorded_at"} == expected,
                             "Prospective physical_initial comparison registration changed")
            layer_lock = previous.read(previous.checked(lock["layer_registration"]))
            cache, rows, metadata, samples, ids, lengths, protocol, recorded_w0, refs = previous.layer.source_plan(
                layer_lock, lock["models"]["trained"])
            previous.require(refs == lock["original_source_scope"], "Original ownTRAIN protocol changed")
            labels, noise, cells, inner, sources, shuffled = previous.layer.partition(samples, ids, protocol)
            matrices, digests, chunks = previous.matched_epochs(cache, rows, ids, lengths, lock["jpeg_manifest"])
            matrices["physical_initial"], digests["physical_initial"] = physical_epochs(chunks, ids, lengths)
            previous.require(digests["trained"] == old["selected_raw_row_sha256_in_order"]["trained"]
                             and digests["original"] == old["selected_raw_row_sha256_in_order"]["original"]
                             and len(set(digests.values())) == len(CASES) and len(chunks) == 20,
                             "Comparator raw feature identities changed or physical_initial duplicated")
            evidence = previous.save_new(pretarget, dict(
                registration=receipt, selected_raw_row_sha256_in_order=digests, rehashed_chunks=chunks,
                exact_original_JPEGs=len(ids), source_groups=len(set(inner)),
                feature_design_sha256={key: sha256(value.tobytes()).hexdigest() for key, value in matrices.items()},
                ownTRAIN_targets_opened=False, held_outcomes_read=False, recorded_at=previous.now()))
            opened = True
            target, observations = early.own_train_targets(metadata["targets"], ids)
            scores = {key: previous.probe.evaluate_stage(x, target[shuffled], labels, cells, inner)
                      for key, x in matrices.items()}
            for case in ("trained", "original"):
                previous.layer.reproduce_reference(scores[case], old["scores"][case])
            previous.layer.reproduce_reference(scores["trained"], recorded_w0)
            comparison, gates = previous.layer.compare(dict(zip(previous.layer.ARMS, (
                scores["trained"], scores["physical_initial"]), strict=True)))
            foci = {key: static.focal(x, target, labels, cells, inner, noise) for key, x in matrices.items()}
            focal = {name: row["probe"] < min(row["class_noise"], foci["trained"][name]["probe"])
                     for name, row in foci["physical_initial"].items()}
            gates["both_focal_directions_improve_vs_W0_and_class_noise"] = all(focal.values())
        return previous.save_new(output, dict(
            schema=SCHEMA, status="ownTRAIN_diagnostic_complete", registration=receipt, pretarget=evidence,
            original_and_W0_comparators_reproduced=True, exact_JPEGs=len(ids), ownTRAIN_sources=len(sources),
            ownTRAIN_observations=observations, scores=scores, physical_initial_vs_W0_and_class_noise=comparison,
            highest_noise_reciprocal=foci, focal_directions=focal, gates=gates,
            qualifies_causal_connector_probe=all(gates.values()), native_connector_qualified=False,
            human_fit_accepted=False, ownTRAIN_targets_opened=True, held_outcomes_read=False, new_native_paths=0,
            process_seconds=process_time()-start, wall_seconds=perf_counter()-wall, recorded_at=previous.now()))
    except Exception as error:
        previous.save_new(output, dict(schema=SCHEMA, status="execution_failed", registration=receipt,
            error_type=type(error).__name__, error=str(error), ownTRAIN_targets_opened=opened,
            held_outcomes_read=False, new_native_paths=0, process_seconds=process_time()-start,
            wall_seconds=perf_counter()-wall, recorded_at=previous.now()))
        raise


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    register = sub.add_parser("register")
    execute = sub.add_parser("run")
    for action in (register, execute):
        action.add_argument("--output", type=Path, required=True)
    execute.add_argument("--registration", type=Path, required=True)
    execute.add_argument("--sha256", required=True)
    args = parser.parse_args()
    if args.action == "register":
        prospective, _ = design()
        print(previous.save_new(fresh(args.output), dict(**prospective, recorded_at=previous.now())))
    else:
        print(run(args.registration, args.sha256, args.output))
