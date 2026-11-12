"""Screen one archived legacy K4 v31_reference full-trace representation on ownTRAIN."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from time import perf_counter, process_time

from tools import audit_goal43_k4_legacy_conv3_potentials as prior
from tools import audit_goal43_k4_teaching_map_projection as matched

import numpy as np


p = prior.prior
layer = p.layer
probe = p.probe
LEGACY = prior.LEGACY.parents[2] / "4class-reference/acc49394ac47/v1"
SCHEMA = "goal43_K4_reference_full_trace_potential_vs_spikes_v1"
FILES = {
    "features": ("fast_feature_manifest-057d80834f41b1.json",
                 "e87ed899f8b2e499f3c5f56ad80752ef2738a3869d55bb323f78ba951f1d9e52"),
    "run_manifest": ("run_manifest-39e16d75171e79.json",
                     "3f252e1f1013dbc8f95cfbd462c51c3c4873e4ba696de48816b9df3864ec0782"),
    "samples": ("samples_test_noisy-034de8de476740.json",
                "fcd1a77c9268e68659431c5a227d4e3bdc715d054d927b58389d08d335b19916"),
    "potential": ("temporal_potentials_test_noi-d4bbae01542006.npy",
                  "ab1a4f7cd4ad34f668aef1dcab2a129fd19be5ddab8b9ec4d0d25d2d63592fd3"),
    "spike": ("temporal_event_counts_test_n-8e69b93ef7f43c.npy",
              "64c9c733d3f8466ce7526f2bd1ab74d72c44cb25cef103cd2143d2a04c52cf5b"),
    "model": prior.FILES["model"],
    "workflow": prior.FILES["workflow"],
}
SOURCES = (Path(__file__), Path(prior.__file__), Path(matched.__file__), *p.SOURCES,
           Path(prior.early.__file__), Path(prior.static.__file__))


def plan():
    ref = prior.record(p.OUT / "k4_original_conv3_rival_signal_01.json", prior.ORIGINAL_REPORT_SHA)
    previous = p.read(p.checked(ref))
    old_lock = p.read(p.checked(previous["registration"]))
    p.require(previous["status"] == "ownTRAIN_diagnostic_complete"
              and previous["images"] == 560 and previous["sources"] == 112
              and previous["original_human_rows"] == 11200 and previous["exact_W0_comparator_reproduced"]
              and not previous["held_outcomes_read"] and old_lock["shuffles"] == 499
              and old_lock["fixed_ridge"] == 1. and old_lock["fixed_epochs"] == layer.EPOCHS,
              "Exact protected W0 comparator or fixed epoch design changed")
    refs = {name: prior.record(LEGACY / filename, digest) for name, (filename, digest) in FILES.items()}
    features = p.read(p.checked(refs["features"]))
    archive = p.read(p.checked(refs["run_manifest"]))
    case, = features["conditions"]
    identity = archive["identity"]
    files = dict(run_manifest=case["run_manifest"], samples=case["cache_directory"] + "/samples_test_noisy.json",
                 potential=case["cache_directory"] + "/temporal_potentials_test_noisy.npy",
                 spike=case["cache_directory"] + "/temporal_event_counts_test_noisy.npy")
    model = p.checked(refs["model"]).read_text(encoding="utf-8")
    workflow = p.checked(refs["workflow"]).read_text(encoding="utf-8")
    encoder = identity["preprocessing"]
    p.require(features["schema"] == "vision_fast_features_v1" and features["run_id"] == "20261028t213755z"
              and features["job"] == "4class-reference" and features["status"] == "features_complete"
              and features["kernel_slug"] == "yasharrshahir/vision-x-4class-reference-20261028t213755z"
              and features["expected_input_versions"]["eth-animal"] == {
                  "owner": "yasharrs", "version": 32, "version_id": 18624252}
              and not features["snn_training"] and not features["wang_fitting"]
              and identity["task_id"] == case["task"] == "4class" and tuple(identity["class_names"]) == p.archive.CLASSES
              and case["profile"] == encoder["profile"] == "v31_reference" and encoder["timesteps"] == 30
              and encoder["image_padding_value"] == 0 and encoder["time_units"] == "ordered_latency_bins_not_ms"
              and case["checkpoint_sha256"] == identity["checkpoint"]["checkpoint_sha256"] == prior.CHECKPOINT
              and case["parameter_sha256"] == identity["checkpoint"]["parameter_sha256"] == prior.PARAMETERS
              and case["geometry"] == [30, 400, 15, 15] and case["counts"]["test_noisy"] == 720
              and case["representations"] == ["temporal_potentials", "temporal_event_counts"]
              and all(features["files"][name]["sha256"] == refs[arm]["sha256"]
                      and features["files"][name]["bytes"] == Path(refs[arm]["path"]).stat().st_size
                      for arm, name in files.items())
              and all(identity["implementation"][key + ".py"] == refs[key]["sha256"] for key in ("model", "workflow"))
              and "self.conv1_t, self.conv2_t, self.conv3_t = 10, 60, 2" in model
              and "model = VisionModel()" in workflow and all(f"model.conv{i}_t" not in workflow for i in (1, 2, 3))
              and "self.potentials.amax(dim=(-2, -1))" in model and "self.events.sum(dim=(-2, -1))" in model,
              "Exact archived v31_reference encoder, forward or extraction pair changed")
    return dict(schema=SCHEMA, status="locked_before_full_trace_ownTRAIN_scoring",
                source_files=[p.bind(path) for path in dict.fromkeys(SOURCES)], inputs=refs,
                prior_report=ref, original_scope=old_lock["expected_scope"], layer_registration=old_lock["inputs"]["layer_registration"],
                jpeg_manifest=old_lock["inputs"]["original_jpegs"], model_scope=old_lock["models"],
                legacy_forward=dict(checkpoint_sha256=prior.CHECKPOINT, parameter_sha256=prior.PARAMETERS,
                                    thresholds=[10, 60, 2], preprocessing=encoder, environment=archive["environment"]),
                scope="Exactly 560 original v32 JPEGs and 112 protocol_01 source_0 ownTRAIN sources; sealed aggregates only.",
                fixed_epochs=layer.EPOCHS, fixed_ridge=probe.RIDGE, shuffle_seed=probe.SEED, shuffles=probe.PERMUTATIONS,
                feature_rule="Use original duration-weighted means for the three fixed 0:5, 5:15 and 15:30 ordered "
                             "bin intervals. Raw Conv3 potential is the stored spatial max per bin; use it directly. "
                             "Co-produced spikes are spatial-sum first-crossing counts; cumulatively integrate them "
                             "once as in the original spike representation. Both new arms have 1200 features.",
                controls="Protected W0 regional three-epoch counts and the complementary-source class/noise "
                         "diagnostic; co-produced legacy spatial-sum first spikes. No concatenated or retuned arm.",
                guards="Exact existing W0 pooled and all-group wrong-choice, both reciprocal binary high-noise, "
                       "pooled and easy difficulty gates against all comparators. Also require nonfocal "
                       "wrong-mass-weighted gain over every comparator and paired tails at most .05.",
                null="Identical original 499 whole-source profile target permutations across arms. Paired null "
                     "tests joint profile exchangeability and is not a conditional-independence test.",
                limits="Different checkpoint, physical thresholds and preprocessing than W0. Potential vs "
                       "co-produced spikes additionally changes spatial max vs sum; no mechanistic voltage isolation. "
                       "Late representation cannot justify a causal prefix claim, raw potential never drives Wang, "
                       "and no native, held or model-promotion action follows this assay.",
                ownTRAIN_targets_opened=False, held_outcomes_allowed=False)


def summaries(values, weights, cumulative):
    if cumulative:
        values = np.cumsum(values, axis=1, dtype=np.float64)
    return np.concatenate([np.average(values[:, a:b], weights=weights[a:b], axis=1)
                           for a, b in layer.EPOCHS], axis=1)


def predictions(matrices, shuffled_targets, labels, cells, groups):
    result = {name: np.empty_like(shuffled_targets) for name in (*matrices, "class_noise")}
    for name, features in matrices.items():
        for train, valid, baseline, operator in probe.prediction_operators(features, labels, cells, groups):
            observed = shuffled_targets[:, train]
            prior_prediction = baseline @ observed
            result["class_noise"][:, valid] = prior_prediction
            result[name][:, valid] = probe.probabilities(operator @ observed, prior_prediction)
    return result


def run(registration, digest, output):
    out = prior.fresh(output)
    pretarget = prior.fresh(out.with_name(out.stem + "_pretarget.json"))
    registration = prior.record(registration, digest)
    lock = p.read(p.checked(registration))
    cpu, wall, opened = process_time(), perf_counter(), False
    try:
        with p.reserve(p.archive.WORK / "cpu_fit_slots", timeout=120), p.threadpool_limits(limits=1):
            p.require({k: v for k, v in lock.items() if k != "recorded_at"} == plan(),
                      "Prospective full-trace experiment changed")
            layer_lock = p.read(p.checked(lock["layer_registration"]))
            cache, rows, metadata, samples, ids, lengths, protocol, known, scope = layer.source_plan(
                layer_lock, lock["model_scope"]["trained"])
            p.require(scope == lock["original_scope"], "Original source_0 scope differs")
            labels, noise, cells, groups, sources, shuffled = layer.partition(samples, ids, protocol)
            indices = prior.exact_legacy_rows(lock, ids, samples)
            matrices = {"W0": layer.frozen_conv3(cache, rows, ids, lengths)}
            support = {}
            for arm, dtype in (("potential", np.float32), ("spike", np.uint16)):
                values = np.load(p.checked(lock["inputs"][arm]), allow_pickle=False, mmap_mode="r")
                p.require(values.shape == (720, 30, 400) and values.dtype == dtype, "Paired archive geometry differs")
                original = values[indices]
                p.require(np.isfinite(original).all() and np.all(original >= 0), "Invalid archive voltage or counts")
                if arm == "spike":
                    p.require(np.all(original.sum(1, dtype=np.int64) <= 225), "Repeated first spikes in legacy cache")
                matrix = summaries(original, lengths, cumulative=(arm == "spike"))
                p.require(matrix.shape == (560, 1200) and np.isfinite(matrix).all(), "Fixed epoch geometry changed")
                support[arm] = dict(nonzero=int(np.count_nonzero(np.any(matrix != 0., axis=1))),
                    unique_focal={str(label): len(np.unique(matrix[(labels == label) & (noise == .92)], axis=0))
                                  for label in (2, 3)})
                p.require(support[arm]["nonzero"] == 560 and min(support[arm]["unique_focal"].values()) > 1,
                          "Paired full-trace cue is degenerate")
                matrices[arm] = matrix
            p.require(len(sources) == 112 and shuffled.shape == (500, 560), "Original profile permutation geometry changed")
            freeze = p.save_new(pretarget, dict(registration=registration, exact_presented_JPEGs=len(indices),
                source_groups=len(sources), support=support,
                feature_hashes={name: sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
                                for name, value in matrices.items()},
                archive_indices_sha256=sha256(indices.tobytes()).hexdigest(),
                profile_shuffle_sha256=sha256(shuffled.tobytes()).hexdigest(), ownTRAIN_targets_opened=False,
                held_outcomes_opened=False, recorded_at=p.now()))
            opened = True
            target, observations = prior.early.own_train_targets(metadata["targets"], ids)
            outcomes = matched.summarize(predictions(matrices, target[shuffled], labels, cells, groups),
                                         labels, cells, groups, noise, target[shuffled])
            for key in ("comparisons", "acceptance"):
                outcomes[key]["vs_matched_legacy_spike"] = outcomes[key].pop("vs_W0_plus_teaching_spike")
            layer.reproduce_reference(outcomes["scores"]["W0"], known)
            old = p.read(p.checked(lock["prior_report"]))
            layer.reproduce_reference(outcomes["scores"]["W0"], old["scores"]["trained"])
        return p.save_new(out, dict(schema=SCHEMA, status="verified_grouped_ownTRAIN_full_trace_screen",
            registration=registration, pretarget=freeze, exact_presented_JPEGs=len(ids), sources=len(sources),
            original_human_rows=observations, exact_W0_reproduced=True, **outcomes,
            ownTRAIN_targets_opened=True, held_outcomes_opened=False, native_qualified=False,
            human_fit_accepted=False, new_native_paths=0, process_seconds=process_time()-cpu,
            wall_seconds=perf_counter()-wall, recorded_at=p.now()))
    except Exception as error:
        p.save_new(out, dict(schema=SCHEMA, status="execution_failed", registration=registration,
            error_type=type(error).__name__, error=str(error), ownTRAIN_targets_opened=opened,
            held_outcomes_opened=False, new_native_paths=0, process_seconds=process_time()-cpu,
            wall_seconds=perf_counter()-wall, recorded_at=p.now()))
        raise


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    register, execute = actions.add_parser("register"), actions.add_parser("run")
    for action in (register, execute):
        action.add_argument("--output", type=Path, required=True)
    execute.add_argument("--registration", type=Path, required=True)
    execute.add_argument("--sha256", required=True)
    args = parser.parse_args()
    if args.action == "register":
        print(p.save_new(prior.fresh(args.output), dict(**plan(), recorded_at=p.now())))
    else:
        print(run(args.registration, args.sha256, args.output))
