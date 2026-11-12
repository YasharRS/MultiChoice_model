"""Compare archived gray Conv3 potentials and first spikes on identical K4 ownTRAIN JPEGs."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path, PurePosixPath
from time import perf_counter, process_time

from tools import audit_goal41_k4_original_conv3_rival_signal as prior
from tools import audit_goal41_k4_early_spatial_cue as early
from tools import audit_goal41_k4_static_visual_head as static
from tools import audit_goal42_temporal_rank_feasibility as clock

import numpy as np


OUT = prior.OUT.with_name("pooled_human_fit_20261112_v43")
LEGACY = prior.archive.WORK / ("kaggle_fast_vision/20261028t213755z/extract/"
                             "artifact_backups/4class-gray/09c321bbc4c7/v1")
SCHEMA = "goal43_K4_legacy_Conv3_potential_vs_spikes_v1"
ORIGINAL_REPORT_SHA = "4bb6ca88745b1076657c9c85e78dd280cff2db1821c41baac75d2f1d64aeb537"
CHECKPOINT = "62d5b9ba66ed2aeee618247a32ed1d31f5d2fa3d7eb3e0b3a2e897d987178be7"
PARAMETERS = "e10b1dcb690c85eff0574346b9341fc3ffa36e67669652036ebbb96226986549"
FILES = {
    "features": ("fast_feature_manifest-057d80834f41b1.json",
                 "1978f6723a025ff154253fef7a7a1a6f172c088bf3699f58d08a4fc72f82b81f"),
    "run_manifest": ("run_manifest-ac6907a27e03dc.json",
                     "662ad9db6720ff9375489fe04d48de4930a611201d47461e6075146bb8c5120e"),
    "samples": ("samples_test_noisy-6f142b92178398.json",
                "fcd1a77c9268e68659431c5a227d4e3bdc715d054d927b58389d08d335b19916"),
    "potential": ("temporal_potentials_test_noi-dbb52b16865544.npy",
                  "702958db3d24a2afa6326235a831ea3042ace7515396e0be1aa4dcf0bc064c22"),
    "spike": ("temporal_event_counts_test_n-8ab69fd4aebf8d.npy",
              "34fde0086ee8b8ec27ff9084bf64518c79e69d9dc9441ffdc99e6bfdfc33dbd0"),
    "model": ("model-c9ac9921ea2cbf.py",
              "6b55ed9fa68aaa9f654d00039454f7fce9d70e9b93044b69ad6165e877f7e02f"),
    "workflow": ("workflow-5f0bc195a3c45e.py",
                 "b72715d246f6e0eab6fccc5b63414e20862dcc43aa3f1471526a0acf0e38dd84"),
}
SOURCES = (Path(__file__), *prior.SOURCES, Path(early.__file__), Path(static.__file__),
           Path(clock.__file__), Path(prior.layer.partition.__code__.co_filename))
EPS = 1e-12
LOW_NOISE = (.68, .74)
WINDOW_MS = 250
COMPONENTS = ("wrong_alternative", "difficulty")


def fresh(path):
    path = path.resolve()
    prior.require(path.parent == OUT.resolve() and not path.exists(), "Use a fresh Goal43 output")
    return path


def record(path, digest):
    ref = prior.bind(path)
    prior.archive.bound(ref, digest)
    return ref


def design():
    old_ref = record(prior.OUT / "k4_original_conv3_rival_signal_01.json", ORIGINAL_REPORT_SHA)
    old = prior.read(prior.checked(old_ref))
    old_lock = prior.read(prior.checked(old["registration"]))
    prior.require(old["status"] == "ownTRAIN_diagnostic_complete"
                  and old["held_outcomes_read"] is False and old["exact_W0_comparator_reproduced"] is True
                  and old["images"] == 560 and old["sources"] == 112 and old["original_human_rows"] == 11200
                  and old_lock["models"] == old["models"] and old_lock["fixed_ridge"] == 1.
                  and old_lock["shuffles"] == 499, "Require the verified Goal41 W0 comparator")
    refs = {name: record(LEGACY / file, digest) for name, (file, digest) in FILES.items()}
    features = prior.read(prior.checked(refs["features"]))
    legacy = prior.read(prior.checked(refs["run_manifest"]))
    case, = features["conditions"]
    identity = legacy["identity"]
    outputs = {"run_manifest": case["run_manifest"],
               "samples": case["cache_directory"] + "/samples_test_noisy.json",
               "potential": case["cache_directory"] + "/temporal_potentials_test_noisy.npy",
               "spike": case["cache_directory"] + "/temporal_event_counts_test_noisy.npy"}
    model = prior.checked(refs["model"]).read_text(encoding="utf-8")
    workflow = prior.checked(refs["workflow"]).read_text(encoding="utf-8")
    prior.require(features["schema"] == "vision_fast_features_v1"
                  and features["status"] == "features_complete" and features["run_id"] == "20261028t213755z"
                  and features["kernel_slug"] == "yshahir/vision-x-4class-gray-20261028t213755z"
                  and features["expected_input_versions"]["eth-animal"] == {
                      "owner": "yasharrs", "version": 32, "version_id": 18624252}
                  and features["snn_training"] is False and features["wang_fitting"] is False
                  and identity["task_id"] == case["task"] == prior.archive.TASK
                  and tuple(identity["class_names"]) == prior.archive.CLASSES
                  and identity["preprocessing"]["profile"] == case["profile"] == "gray_background"
                  and identity["preprocessing"]["timesteps"] == 30
                  and identity["preprocessing"]["time_units"] == "ordered_latency_bins_not_ms"
                  and case["checkpoint_sha256"] == identity["checkpoint"]["checkpoint_sha256"] == CHECKPOINT
                  and case["parameter_sha256"] == identity["checkpoint"]["parameter_sha256"] == PARAMETERS
                  and case["geometry"] == [30, 400, 15, 15] and case["counts"]["test_noisy"] == 720
                  and all(features["files"][key]["sha256"] == refs[name]["sha256"]
                          and features["files"][key]["bytes"] == Path(refs[name]["path"]).stat().st_size
                          for name, key in outputs.items())
                  and identity["implementation"]["model.py"] == refs["model"]["sha256"]
                  and identity["implementation"]["workflow.py"] == refs["workflow"]["sha256"]
                  and "self.conv1_t, self.conv2_t, self.conv3_t = 10, 60, 2" in model
                  and "model = VisionModel()" in workflow
                  and all(f"model.conv{layer}_t" not in workflow for layer in (1, 2, 3))
                  and "self.potentials.amax(dim=(-2, -1))" in model,
                  "Legacy forward, extraction provenance or stored arrays changed")
    return dict(schema=SCHEMA, status="locked_before_targets", inputs=refs, prior_report=old_ref,
                prior_registration=old["registration"], model_scope=old["models"],
                original_scope=old_lock["expected_scope"], layer_registration=old_lock["inputs"]["layer_registration"],
                jpeg_manifest=old_lock["inputs"]["original_jpegs"],
                sources=[prior.bind(path) for path in dict.fromkeys(SOURCES)],
                legacy_forward=dict(checkpoint_sha256=CHECKPOINT, parameter_sha256=PARAMETERS,
                                    thresholds=[10, 60, 2], preprocessing=identity["preprocessing"],
                                    environment=legacy["environment"]),
                window_after_modeled_onset_ms=WINDOW_MS, early_easy_noise=list(LOW_NOISE),
                feature_rule="Exactly one 400-vector per archived arm, the duration-weighted mean of the stored "
                             "per-channel potential or first-event count over modeled 50–300 ms. "
                             "Identical clock, operator, width, TRAIN centering/RMS and fixed ridge.",
                comparators="Exact historical W0 protected regional three-epoch Conv3, co-produced legacy "
                            "first-event spatial counts, and complementary-source class/noise. Potential "
                            "uses spatial max and spike uses spatial sum, as archived. W0 forward differs.",
                primary="Conditional wrong-option Brier, positive pooled and in every original inner source "
                        "group versus all three comparators. The 499 whole-source shuffles assess the "
                        "candidate's association versus complementary-source class/noise at one-sided .05.",
                focal="At .92, the separate conditional binary Cup→Pear and Pear→Cup scores must each improve "
                      "versus W0, legacy spikes and complementary-source class/noise.",
                protections="Difficulty Brier pooled and across the balanced eight .68/.74 class/noise cells "
                            "must be nonworse than W0, legacy spikes and complementary-source class/noise.",
                limits="One predeclared probe; no window or feature selection. Raw pooled potentials are neither "
                       "isolated subthreshold voltage nor a native Poisson input. Representation cannot be "
                       "isolated from spatial aggregation. A pass can only motivate a spike-compatible test.",
                task="4class", context="source_0", expected_images=560, expected_sources=112,
                expected_ownTRAIN_observations=11200, ridge=1., shuffle_seed=prior.probe.SEED,
                shuffles=499, ownTRAIN_targets_opened=False, held_outcomes_allowed=False, new_native_paths=0)


def early_mean(values, overlap):
    active = overlap > 0
    prior.require(values.ndim == 3 and values.shape[1] == len(overlap) and active.any(),
                  "Ordered image, bin and channel geometry required")
    return np.einsum("t,itc->ic", overlap[active] / overlap.sum(), values[:, active], dtype=np.float64)


def exact_legacy_rows(lock, ids, samples):
    legacy = prior.read(prior.checked(lock["inputs"]["run_manifest"]))["identity"]["manifest"]["test_noisy"]
    archived = prior.read(prior.checked(lock["inputs"]["samples"]))
    jpeg = prior.read(prior.checked(lock["jpeg_manifest"]))
    originals = {row["index"]: row for row in jpeg["rows"]}
    prior.require(jpeg["status"] == "original_JPEGs_verified" and jpeg["version"] == 32
                  and set(originals) == set(ids) and len(jpeg["rows"]) == len(ids)
                  and len(legacy) == len(archived) == len(samples) == 720,
                  "Original and historical JPEG manifests have different support")
    fields = (*prior.archive.SOURCE_FIELDS, "relative_path")
    keys = {tuple(row[key] for key in fields): index for index, row in enumerate(legacy)}
    prior.require(len(keys) == len(legacy) and all(
        all(old[key] == row[key] for key in fields) and row["split"] == "test_noisy"
        and row["class_name"] == prior.archive.CLASSES[row["label"]]
        for old, row in zip(legacy, archived, strict=True)), "Historical sample/cache order differs")
    indices = []
    for index in ids:
        jpeg_row = originals[index]
        relative = PurePosixPath(jpeg_row["relative_path"]).relative_to("4-class/4-class/test_noisy")
        keys_for_row = (*[samples[index][key] for key in prior.archive.SOURCE_FIELDS], str(relative))
        chosen = keys[keys_for_row]
        prior.require(all(jpeg_row[key] == samples[index][key] for key in prior.archive.SOURCE_FIELDS)
                      and legacy[chosen]["file_sha256"] == jpeg_row["sha256"],
                      "Historical input JPEG differs from the selected presented stimulus")
        prior.checked(dict(path=jpeg_row["path"], sha256=jpeg_row["sha256"]))
        indices.append(chosen)
    prior.require(len(indices) == len(set(indices)) == len(ids), "Historical JPEG mapping is not one-to-one")
    return np.asarray(indices, dtype=np.int64)


def gates(scores, focal):
    candidate, spike, w0 = (scores[name] for name in ("potential", "spike", "W0"))
    reference_comparisons = {
        "vs_W0": prior.layer.compare(dict(zip(prior.layer.ARMS, (w0, candidate), strict=True))),
        "vs_legacy_spike": prior.layer.compare(dict(zip(prior.layer.ARMS, (spike, candidate), strict=True))),
    }
    for endpoint in COMPONENTS:
        np.testing.assert_allclose(
            [scores[arm][endpoint]["baseline_loss"] for arm in scores],
            candidate[endpoint]["baseline_loss"], atol=EPS, rtol=0.)
    focus = {}
    for name, row in focal["potential"].items():
        focus[name] = bool(row["probe"] < min(row["class_noise"], focal["W0"][name]["probe"],
                                             focal["spike"][name]["probe"]))
    easy = {}
    for name, report in scores.items():
        cells = [row["gain"] for row in report["difficulty"]["cells"] if row["noise"] in LOW_NOISE]
        prior.require(len(cells) == 8 and all(value is not None for value in cells),
                      "Expected all eight fixed easier class/noise cells")
        easy[name] = float(np.mean(cells))
    acceptance = {name: rows[1] for name, rows in reference_comparisons.items()}
    acceptance["both_focal_directions"] = all(focus.values())
    acceptance["easier_difficulty_nonworse_vs_all"] = easy["potential"] >= max(0., easy["spike"], easy["W0"]) - EPS
    passed = (all(all(acceptance[key].values()) for key in reference_comparisons)
              and acceptance["both_focal_directions"] and acceptance["easier_difficulty_nonworse_vs_all"])
    return dict(comparisons={name: rows[0] for name, rows in reference_comparisons.items()},
                acceptance=acceptance, focal_gates=focus, easier_difficulty_gain_vs_class_noise=easy,
                qualifies_separate_spike_compatible_probe=bool(passed))


def run(registration, digest, output):
    output = fresh(output)
    pretarget = fresh(output.with_name(output.stem + "_pretarget.json"))
    registration = record(registration, digest)
    lock = prior.read(prior.checked(registration))
    start, wall, opened = process_time(), perf_counter(), False
    try:
        with prior.reserve(prior.archive.WORK / "cpu_fit_slots", timeout=900), prior.threadpool_limits(limits=1):
            prior.require({k: v for k, v in lock.items() if k != "recorded_at"} == design(),
                          "Prospective historical potential registration changed")
            layer_lock = prior.read(prior.checked(lock["layer_registration"]))
            cache, rows, metadata, samples, ids, lengths, protocol, known_w0, refs = prior.layer.source_plan(
                layer_lock, lock["model_scope"]["trained"])
            prior.require(refs == lock["original_scope"], "Original held-source scope changed")
            labels, noise, cells, inner, sources, shuffled = prior.layer.partition(samples, ids, protocol)
            indices = exact_legacy_rows(lock, ids, samples)
            ticks = np.rint(np.linspace(500, 10500, 31)).astype(np.int64)
            overlap = clock.window_overlap(ticks, WINDOW_MS)
            matrices = {"W0": prior.layer.frozen_conv3(cache, rows, ids, lengths)}
            for arm, dtype in (("potential", np.float32), ("spike", np.uint16)):
                raw = np.load(prior.checked(lock["inputs"][arm]), allow_pickle=False, mmap_mode="r")
                prior.require(raw.shape == (720, 30, 400) and raw.dtype == dtype,
                              "Historical representation changed")
                matrices[arm] = early_mean(raw[indices], overlap)
                prior.require(matrices[arm].shape == (560, 400) and np.isfinite(matrices[arm]).all()
                              and np.any(matrices[arm] != 0.), "Invalid matched historical features")
            prior.require(not np.array_equal(matrices["potential"], matrices["spike"])
                          and shuffled.shape == (500, 560), "Paired assay arms or permutations differ")
            receipt = prior.save_new(pretarget, dict(
                registration=registration, jpeg_exact_matches=len(indices), ownTRAIN_sources=len(sources),
                original_ownTRAIN_indices_sha256=sha256(np.asarray(ids, dtype=np.int64).tobytes()).hexdigest(),
                legacy_indices_sha256=sha256(indices.tobytes()).hexdigest(), window_overlap_ticks=overlap.tolist(),
                frozen_feature_sha256={key: sha256(matrix.tobytes()).hexdigest() for key, matrix in matrices.items()},
                shuffles_sha256=sha256(shuffled.tobytes()).hexdigest(), ownTRAIN_targets_opened=False,
                held_outcomes_read=False, recorded_at=prior.now()))
            opened = True
            target, observations = early.own_train_targets(metadata["targets"], ids)
            scores, focal = {}, {}
            for key, matrix in matrices.items():
                scores[key] = prior.probe.evaluate_stage(matrix, target[shuffled], labels, cells, inner)
                focal[key] = static.focal(matrix, target, labels, cells, inner, noise)
                print(f"Finished original source_0 grouping and permutations: {key}", flush=True)
            original = prior.read(prior.checked(lock["prior_report"]))
            prior.layer.reproduce_reference(scores["W0"], known_w0)
            prior.layer.reproduce_reference(scores["W0"], original["scores"]["trained"])
            outcome = gates(scores, focal)
        return prior.save_new(output, dict(
            schema=SCHEMA, status="ownTRAIN_diagnostic_complete", registration=registration, pretarget=receipt,
            exact_W0_comparator_reproduced=True, exact_presented_JPEGs=len(indices), ownTRAIN_sources=len(sources),
            ownTRAIN_observations=observations, scores=scores, highest_noise_reciprocal=focal, **outcome,
            ownTRAIN_targets_opened=True, held_outcomes_read=False, new_native_paths=0, native_qualified=False,
            human_fit_accepted=False, process_seconds=process_time()-start, wall_seconds=perf_counter()-wall,
            recorded_at=prior.now()))
    except Exception as error:
        prior.save_new(output, dict(schema=SCHEMA, status="execution_failed", registration=registration,
            error_type=type(error).__name__, error=str(error), ownTRAIN_targets_opened=opened,
            held_outcomes_read=False, new_native_paths=0, process_seconds=process_time()-start,
            wall_seconds=perf_counter()-wall, recorded_at=prior.now()))
        raise


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    register, execute = sub.add_parser("register"), sub.add_parser("run")
    for action in (register, execute):
        action.add_argument("--output", type=Path, required=True)
    execute.add_argument("--registration", type=Path, required=True)
    execute.add_argument("--sha256", required=True)
    args = parser.parse_args()
    if args.action == "register":
        print(prior.save_new(fresh(args.output), dict(**design(), recorded_at=prior.now())))
    else:
        print(run(args.registration, args.sha256, args.output))
