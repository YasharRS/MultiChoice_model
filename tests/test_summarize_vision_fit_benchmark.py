"""Downloaded-byte/provenance checks without Kaggle or model deserialization."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest

from tools import summarize_vision_fit_benchmark as summary


@pytest.fixture
def bundle(tmp_path):
    root = tmp_path / "opaque-backup"
    root.mkdir()
    files, payloads = [], {}
    def add(name, value, raw=False):
        data = value if raw else json.dumps(value).encode()
        path = root / ("opaque-" + str(len(files)) + ".bin")
        path.write_bytes(data)
        item = dict(name=name, local_path=str(path), backup_status="verified",
                    downloaded_bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
        files.append(item)
        payloads[name] = value
        return item["sha256"]
    remote = dict(kernel_slug="owner/diagnostic", account="owner", tasks=["4class"], profiles=["v31_reference"],
        bundle_sha256=summary.SOURCE, expected_checkpoint_sha256={"4class": summary.CHECKPOINT},
        expected_counts={"4class": summary.COUNTS}, diagnostic=True, status="complete")
    add("remote_job_manifest.json", remote)
    identity = dict(task_id="4class", class_names=summary.CLASSES,
        checkpoint=dict(task_id="4class", checkpoint_sha256=summary.CHECKPOINT, parameter_sha256="e" * 64),
        preprocessing=dict(profile="v31_reference", timesteps=30, image_padding_value=0, spike_padding_value=0),
        source_bundle_sha256=summary.SOURCE, snn_training=False, diagnostic=True,
        manifest={split: [dict(label=i % 4, noise_level=0) for i in range(count)]
                  for split, count in (("train_clean", 1496), ("test_clean", 144))})
    add("fit_benchmark/feature_identity.json", identity)
    marker = dict(schema_version=2, geometry=[30, 400, 15, 15], identity=identity,
        identity_sha256=hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest(),
        parameter_sha256="e" * 64, file_sha256={})
    for name in ([f"{representation}_{split}.npy" for representation in summary.REPRESENTATIONS
                  for split in ("train_clean", "test_clean")] + ["samples_train_clean.json", "samples_test_clean.json"]):
        marker["file_sha256"][name] = add("fit_benchmark/cache/" + name, b"opaque cached feature or sample data", raw=True)
    add("fit_benchmark/cache/complete.json", marker)
    timing = dict(images=1640, transform_seconds=59.35, conv3_wall_seconds=34.29,
                  conv3_cuda_event_milliseconds=34290., extraction_total_seconds=99.23)
    add("fit_benchmark/extraction_timing.json", timing)
    for representation in summary.REPRESENTATIONS:
        hashes = {}
        for name in ("train_x.npy", "train_y.npy", "test_x.npy", "test_y.npy"):
            hashes[name] = add("fit_benchmark/data/" + representation + "/" + name, b"opaque feature data", raw=True)
        def case(identifier, family=summary.RAW_LR, **changes):
            result = dict(candidate=dict(id=identifier, learner="lr"), status="converged", valid=True,
                objective_family=family, accuracy=.972222, train_accuracy=.99, n_iter=[10, 11, 12, 13],
                max_iter=2000, convergence_warnings=[], fit_seconds=29.03, wall_seconds=31.5,
                process_cpu_seconds=30.2, train_objective=dict(total=10.),
                cpu_samples=[dict(elapsed_seconds=10., cpu_percent=140., rss_bytes=1000000)],
                threadpools_during_fit=[dict(num_threads=6)])
            result.update(changes)
            return result
        results = [case("lr_raw_primal_dense_default"), case("lr_raw_primal_dense_t1", fit_seconds=26.53),
                   case("lr_scaled_primal_dense_t1", family=summary.SCALED_LR),
                   case("lr_raw_dual_csr_t1", status="nonconverged", valid=False, accuracy=.99999,
                        n_iter=[2000] * 4, convergence_warnings=["did not converge"])]
        report = dict(schema="vision_fit_benchmark_v1", status="complete", train_samples=1496, test_samples=144,
            feature_statistics=dict(shape=[1496, 12000], dtype="float64", density=.4, zero_columns=500),
            timeout_seconds=60, files=hashes, candidate_order=[r["candidate"]["id"] for r in results], results=results,
            comparisons=[dict(first=results[0]["candidate"]["id"], second=results[1]["candidate"]["id"],
                              objective_family=summary.RAW_LR, train_prediction_agreement=1.,
                              test_prediction_agreement=1., max_abs_train_score_delta=.0001, objective_relative_delta=1e-7)])
        add("fit_benchmark/results/" + representation + "/benchmark.json", report)
    # Opaque models are hashed and never deserialized.
    add("fit_benchmark/results/model.joblib", b"not a valid pickle", raw=True)
    inventory = dict(schema="vision_artifact_inventory_v1", account="owner", ref="owner/diagnostic",
        version_number=1, local_directory=str(root), session_status="COMPLETE", backup_complete=True, files=files)
    path = tmp_path / "inventory.json"
    def save():
        path.write_text(json.dumps(inventory))
    def change(name, mutate):
        value = deepcopy(payloads[name])
        mutate(value)
        payloads[name] = value
        item = next(item for item in files if item["name"] == name)
        data = json.dumps(value).encode()
        Path(item["local_path"]).write_bytes(data)
        item.update(downloaded_bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
        save()
    save()
    return dict(root=root, path=path, inventory=inventory, change=change, save=save, output=tmp_path / "summary")


def run(bundle):
    return summary.summarize_inventory(bundle["path"], bundle["output"])


def test_complete_inventory_maps_short_filenames_and_preserves_scope(bundle):
    result = run(bundle)
    assert result["provenance_valid"] and result["status"] == "complete"
    assert len(result["representations"]) == 2
    assert result["identity"]["feature_geometry"] == [30, 400]
    assert result["representations"][0]["results"][0]["accuracy"] == .972222
    assert result["representations"][0]["results"][0]["cpu_peak_percent"] == 140.
    assert (bundle["output"] / "summary.json").is_file()
    assert (bundle["output"] / "timings.csv").is_file()
    text = (bundle["output"] / "report.md").read_text(encoding="utf-8")
    assert "different training histories" in text and "does not replace" in text


def test_nonconverged_accuracy_never_enters_summary_csv_or_report(bundle):
    result = run(bundle)
    case = result["representations"][0]["results"][-1]
    assert not case["valid"] and case["accuracy"] is None and case["train_accuracy"] is None
    assert ".99999" not in (bundle["output"] / "timings.csv").read_text()


def test_iteration_cap_rejects_even_claimed_converged_accuracy(bundle):
    bundle["change"]("fit_benchmark/results/temporal_potentials/benchmark.json",
        lambda report: report["results"][0].update(n_iter=[2000] * 4))
    result = run(bundle)
    case = result["representations"][0]["results"][0]
    assert not case["valid"] and case["accuracy"] is None
    assert not result["representations"][0]["comparisons"]


def test_cuda_gradient_gate_rejects_claimed_convergence(bundle):
    def mutate(report):
        report["results"][0].update(gradient_infinity_norm=.02, gradient_absolute_tolerance=1e-4)
        report["results"][0]["candidate"].update(learner="torch_lr", experimental=True)
    bundle["change"]("fit_benchmark/results/temporal_potentials/benchmark.json", mutate)
    result = run(bundle)
    assert result["representations"][0]["results"][0]["accuracy"] is None


@pytest.mark.parametrize("name,mutate,error", [
    ("remote_job_manifest.json", lambda value: value.update(bundle_sha256="wrong"), "source hash"),
    ("remote_job_manifest.json", lambda value: value.update(kernel_slug="other/run"), "another notebook"),
    ("fit_benchmark/feature_identity.json", lambda value: value.update(class_names=["pear", "cow", "cup", "car"]), "class mapping"),
    ("fit_benchmark/feature_identity.json", lambda value: value["checkpoint"].update(checkpoint_sha256="wrong"), "checkpoint"),
    ("fit_benchmark/cache/complete.json", lambda value: value.update(geometry=[30, 400, 14, 14]), "geometry"),
    ("fit_benchmark/feature_identity.json", lambda value: value["preprocessing"].update(profile="gray_background"), "preprocessing"),
    ("fit_benchmark/results/temporal_potentials/benchmark.json", lambda value: value.update(train_samples=1400), "sample count"),
])
def test_wrong_provenance_invalidates_all_scores(bundle, name, mutate, error):
    bundle["change"](name, mutate)
    result = run(bundle)
    assert not result["provenance_valid"] and not result["representations"]
    assert error in result["errors"][0]


def test_corrupted_download_is_rejected_before_json_or_model_use(bundle):
    item = bundle["inventory"]["files"][0]
    Path(item["local_path"]).write_bytes(b"corrupted")
    result = run(bundle)
    assert not result["provenance_valid"] and "SHA256" in result["errors"][0]


def test_unverified_file_and_incomplete_backup_are_rejected(bundle):
    bundle["inventory"]["backup_complete"] = False
    bundle["save"]()
    assert "incomplete" in run(bundle)["errors"][0]
    bundle["inventory"]["backup_complete"] = True
    bundle["inventory"]["files"][0]["backup_status"] = "partial"
    bundle["save"]()
    assert "verified downloaded" in run(bundle)["errors"][0]


def test_paths_cannot_escape_the_inventory_backup_root(bundle, tmp_path):
    outside = tmp_path / "outside.json"
    outside.write_text("{}")
    bundle["inventory"]["files"][0]["local_path"] = str(outside)
    bundle["save"]()
    assert "outside" in run(bundle)["errors"][0]


def test_missing_representation_and_wrong_data_hash_reject_summary(bundle):
    bundle["change"]("fit_benchmark/results/temporal_potentials/benchmark.json",
                     lambda report: report["files"].update({"train_x.npy": "0" * 64}))
    assert "data hash" in run(bundle)["errors"][0]


def test_changed_objective_never_enters_same_objective_comparisons(bundle):
    def mutate(report):
        report["comparisons"][0]["second"] = "lr_scaled_primal_dense_t1"
    bundle["change"]("fit_benchmark/results/temporal_potentials/benchmark.json", mutate)
    result = run(bundle)
    assert result["provenance_valid"]
    assert not result["representations"][0]["comparisons"]
    case = result["representations"][0]["results"][2]
    assert "different LR regularization" in case["objective_scope"]


def test_incomplete_cache_integrity_manifest_rejects_summary(bundle):
    bundle["change"]("fit_benchmark/cache/complete.json", lambda marker: marker.update(file_sha256={}))
    result = run(bundle)
    assert not result["provenance_valid"] and "integrity manifest" in result["errors"][0]


def test_startup_only_cpu_zero_has_no_meaningful_peak(bundle):
    bundle["change"]("fit_benchmark/results/temporal_potentials/benchmark.json",
        lambda report: report["results"][0].update(cpu_samples=[
            dict(elapsed_seconds=.0001, cpu_percent=0., rss_bytes=1000)]))
    result = run(bundle)
    case = result["representations"][0]["results"][0]
    assert case["valid"] and case["accuracy"] == .972222
    assert case["cpu_peak_percent"] is None
    assert case["cpu_average_percent"] == pytest.approx(100 * 30.2 / 29.03)
    assert "Ten-second sampling can miss fast fits" in (bundle["output"] / "report.md").read_text(encoding="utf-8")


def test_actual_interval_cpu_zero_and_valid_zero_accuracy_remain_zero(bundle):
    bundle["change"]("fit_benchmark/results/temporal_potentials/benchmark.json",
        lambda report: report["results"][0].update(accuracy=0., process_cpu_seconds=0.,
            cpu_samples=[dict(elapsed_seconds=10., cpu_percent=0., rss_bytes=1000)]))
    result = run(bundle)
    case = result["representations"][0]["results"][0]
    assert case["valid"] and case["accuracy"] == 0.
    assert case["cpu_peak_percent"] == 0. and case["cpu_average_percent"] == 0.
