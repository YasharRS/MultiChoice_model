"""Downloaded evidence, rather than Kaggle session status, determines completion."""
import csv
import json
import zipfile

from tools.collect_kaggle_vision_results import (
    CHECKPOINTS, INPUT_VERSIONS, JOBS, NOISE, PREFIXES, PROFILES, REPRESENTATIONS, TASKS,
    _digest, collect, main, write_outputs,
)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def metrics(n, classes):
    per_class = n // len(classes)
    return {"n": n, "accuracy": 1.0, "class_names": classes,
            "confusion_matrix": [[per_class if i == j else 0 for j in range(len(classes))]
                                 for i in range(len(classes))],
            "recall": dict.fromkeys(classes, 1.0),
            "predicted_frequency": dict.fromkeys(classes, 1 / len(classes)),
            "zero_feature_fraction": 0.0}


def evaluations(spec):
    clean = metrics(spec["counts"][1], spec["classes"])
    clean["by_noise"] = {"0": metrics(spec["counts"][1], spec["classes"])}
    noisy = metrics(spec["counts"][2], spec["classes"])
    noisy["by_noise"] = {str(level): metrics(spec["counts"][2] // 5, spec["classes"]) for level in NOISE}
    return {"test_clean": clean, "test_noisy": noisy}


def make_outputs(root):
    for task, spec in TASKS.items():
        for profile in PROFILES:
            run_dir = root / "vision_outputs" / task / "weight" / profile / "run"
            identity = {"task_id": task, "run_kind": "full", "class_names": spec["classes"],
                        "preprocessing": {"profile": profile}, "implementation": {"model.py": "fixed"},
                        "checkpoint": {"task_id": task, "checkpoint_kind": spec["checkpoint_kind"],
                                       "checkpoint_sha256": CHECKPOINTS[task],
                                       "parameter_sha256": "1" * 64,
                                       "completion_marker": {"dataset_mode": task, "completed": True, "layer_idx": 3}},
                        "manifest": {}}
            for split, count in zip(("train_clean", "test_clean", "test_noisy"), spec["counts"]):
                identity["manifest"][split] = [{"noise_level": NOISE[i % 5] if split == "test_noisy" else 0.0}
                                                for i in range(count)]
            write_json(run_dir / "run_manifest.json", {"identity": identity, "environment": {}})
            write_json(run_dir / "cache" / "complete.json", {"schema_version": 2, "identity": identity,
                       "identity_sha256": _digest(identity), "geometry": [30, 400, 15, 15],
                       "parameter_sha256": "1" * 64})
            write_json(run_dir / "gray_control.json", {"dog_active": 0, "event_count": 0})
            valid = [{"valid": True, "capped": False, "convergence_warnings": [], "max_iter": 20000}]
            for representation in REPRESENTATIONS:
                report = {"run_kind": "full", "training_samples": spec["counts"][0], "feature_shape": [30, 400],
                          "seed": 0, "class_names": spec["classes"], "fit_data": "clean TRAIN only",
                          "probes": {}, "temporal": []}
                lr = {"status": "validated", "fit_attempts": valid, "evaluations": evaluations(spec),
                      "settings": {"C": 1.0, "solver": "liblinear", "multiclass": "OVR", "scaling": "none", "seed": 0}}
                report["probes"]["legacy_lr"] = lr
                report["probes"]["linear_svm"] = {"status": "validated", "evaluations": evaluations(spec),
                    "cross_validation": {"status": "validated", "cv_folds": 5, "seed": 0,
                        "selected_C": .03, "final_fit_attempts": valid,
                        "candidates": [{"C": c, "valid": True,
                                        "folds": [{"valid": True, "fit_attempts": valid}] * 5}
                                       for c in (.03, .1, .3, 1, 2.4, 10)]}}
                report["temporal"] = [{"prefix_bins": p, "status": "validated", "fit_attempts": valid,
                                       "evaluations": evaluations(spec)} for p in PREFIXES]
                folder = run_dir / "reports" / "settings" / representation
                write_json(folder / "report.json", report)
                write_json(folder / "historical_baseline_check.json", {"status": "investigate_difference"})
    jobs = []
    for name, contract in JOBS.items():
        manifest = {"job": name, **contract, "status": "complete", "ended_at": "2026-10-28T20:00:00Z",
                    "run_id": "test-batch", "bundle_sha256": "a" * 64,
                    "kernel_slug": contract["account"] + "/test-" + name,
                    "expected_input_versions": INPUT_VERSIONS,
                    "expected_checkpoint_sha256": {t: CHECKPOINTS[t] for t in contract["tasks"]},
                    "execution": {"evaluate": True, "smoke_sources": 0, "full_spatial": False,
                                  "snn_training": False, "wang_fitting": False, "seed": 0}}
        jobs.append(manifest)
        write_json(root / name / "remote_job_manifest.json", manifest)
    write_json(root.parent / "jobs_manifest.json", {"run_id": "test-batch", "bundle_sha256": "a" * 64,
                                                   "jobs": jobs})
    return root


def collect_batch(root):
    return collect([root], root.parent / "jobs_manifest.json")


def test_complete_evidence_includes_all_conditions_and_metrics(tmp_path):
    root = make_outputs(tmp_path / "download")
    result = collect_batch(root)
    assert result["status"] == "complete"
    assert len(result["conditions"]) == 4
    assert len(result["main_rows"]) == 16 * 7
    assert len(result["temporal_rows"]) == 48 * 7
    write_outputs(result, tmp_path / "comparison")
    assert len(list(csv.DictReader((tmp_path / "comparison/main_metrics.csv").open()))) == 112
    markdown = (tmp_path / "comparison/comparison.md").read_text()
    assert "do not isolate" in markdown
    assert "not reaction times or milliseconds" in markdown
    assert "investigate_difference" in markdown  # matching 97.22% is not a score-selection rule


def test_pinned_offline_dependency_is_allowed_without_changing_image_versions(tmp_path):
    root = make_outputs(tmp_path / "download")
    source = root / "4class-gray" / "remote_job_manifest.json"
    item = json.loads(source.read_text())
    item["expected_input_versions"]["vision-offline-dependencies"] = {"owner": "yshahir", "version": 1}
    write_json(source, item)
    prepared_path = root.parent / "jobs_manifest.json"
    prepared = json.loads(prepared_path.read_text())
    next(j for j in prepared["jobs"] if j["job"] == "4class-gray")["expected_input_versions"] = item["expected_input_versions"]
    write_json(prepared_path, prepared)
    assert collect_batch(root)["status"] == "complete"
    item["expected_input_versions"]["vision-offline-dependencies"]["version"] = 2
    write_json(source, item)
    assert collect_batch(root)["status"] == "incomplete_or_invalid"


def test_kernel_complete_never_substitutes_for_missing_reports(tmp_path):
    write_json(tmp_path / "remote_job_manifest.json", {"status": "complete"})
    result = collect([tmp_path])
    assert result["status"] == "incomplete_or_invalid"
    assert all(c["status"] == "missing" for c in result["conditions"])
    assert main(["--inputs", str(tmp_path), "--output", str(tmp_path / "comparison")]) == 2


def test_nonconverged_svm_does_not_emit_its_accuracy(tmp_path):
    root = make_outputs(tmp_path / "download")
    path = next(root.rglob("report.json"))
    report = json.loads(path.read_text())
    report["probes"]["linear_svm"]["status"] = "failed"
    report["probes"]["linear_svm"]["cross_validation"]["reason"] = "No candidate converged"
    write_json(path, report)
    result = collect_batch(root)
    assert result["status"] == "incomplete_or_invalid"
    rows = [r for r in result["main_rows"] if r["status"] == "failed"]
    assert len(rows) == 1 and "accuracy" not in rows[0]
    assert "converged" in rows[0]["reason"]


def test_zip_and_unpacked_equivalents_are_deduplicated(tmp_path):
    root = make_outputs(tmp_path / "download")
    archive = root / "vision_reports.zip"
    with zipfile.ZipFile(archive, "w") as z:
        for path in root.rglob("*.json"):
            z.write(path, path.relative_to(root).as_posix())
    result = collect_batch(root)
    assert result["status"] == "complete"
    assert len(result["main_rows"]) == 112


def test_capped_fit_cannot_be_rescued_by_validated_label(tmp_path):
    root = make_outputs(tmp_path / "download")
    path = next(root.rglob("report.json"))
    report = json.loads(path.read_text())
    report["probes"]["linear_svm"]["cross_validation"]["final_fit_attempts"][-1]["capped"] = True
    write_json(path, report)
    result = collect_batch(root)
    assert result["status"] == "incomplete_or_invalid"
    rows = [r for r in result["main_rows"] if r["status"] == "invalid_convergence"]
    assert len(rows) == 1 and "accuracy" not in rows[0]


def test_zip_traversal_is_rejected_without_extracting(tmp_path):
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("../outside.json", "{}")
    result = collect([archive])
    assert result["status"] == "incomplete_or_invalid"
    assert any("Unsafe ZIP" in e for e in result["errors"])
    assert not (tmp_path.parent / "outside.json").exists()


def test_wrong_geometry_or_changed_weights_rejects_complete(tmp_path):
    root = make_outputs(tmp_path / "download")
    path = next(root.rglob("complete.json"))
    cache = json.loads(path.read_text())
    cache["geometry"] = [30, 400, 14, 14]
    cache["parameter_sha256"] = "2" * 64
    write_json(path, cache)
    result = collect_batch(root)
    assert result["status"] == "incomplete_or_invalid"
    assert any("15x15" in e for c in result["conditions"] for e in c["errors"])


def test_reported_counts_and_noise_levels_are_checked(tmp_path):
    root = make_outputs(tmp_path / "download")
    path = next(root.rglob("report.json"))
    report = json.loads(path.read_text())
    report["probes"]["legacy_lr"]["evaluations"]["test_noisy"]["by_noise"].pop("0.68")
    report["training_samples"] = 6
    write_json(path, report)
    result = collect_batch(root)
    issues = [e for c in result["conditions"] for e in c["errors"]]
    assert any("wrong or missing noise" in e for e in issues)
    assert any("training/features/protocol" in e for e in issues)


def test_duplicate_nonidentical_run_is_not_silently_selected(tmp_path):
    root = make_outputs(tmp_path / "download")
    archive = root / "conflicting.zip"
    with zipfile.ZipFile(archive, "w") as z:
        for path in root.rglob("*.json"):
            body = path.read_text()
            if path.name == "report.json":
                report = json.loads(body)
                report["seed"] = 42
                body = json.dumps(report)
            z.writestr(path.relative_to(root).as_posix(), body)
    result = collect_batch(root)
    assert result["status"] == "incomplete_or_invalid"
    assert all("Multiple nonidentical" in c["errors"][0] for c in result["conditions"])


def test_full_reports_without_final_job_or_intended_batch_are_not_complete(tmp_path):
    root = make_outputs(tmp_path / "download")
    assert collect([root])["status"] == "incomplete_or_invalid"
    (root / "4class-gray" / "remote_job_manifest.json").unlink()
    result = collect_batch(root)
    assert result["status"] == "incomplete_or_invalid"
    assert any("three final" in e for e in result["errors"])


def test_running_job_with_complete_reports_is_still_incomplete(tmp_path):
    root = make_outputs(tmp_path / "download")
    path = root / "4class-gray" / "remote_job_manifest.json"
    manifest = json.loads(path.read_text())
    manifest.update(status="running", ended_at=None)
    write_json(path, manifest)
    result = collect_batch(root)
    assert result["status"] == "incomplete_or_invalid"
    assert any("not complete (running)" in e for e in result["errors"])


def test_unreviewed_hash_with_consistent_cache_identity_is_rejected(tmp_path):
    root = make_outputs(tmp_path / "download")
    path = next(root.rglob("run_manifest.json"))
    manifest = json.loads(path.read_text())
    manifest["identity"]["checkpoint"]["checkpoint_sha256"] = "f" * 64
    write_json(path, manifest)
    cache_path = path.parent / "cache/complete.json"
    cache = json.loads(cache_path.read_text())
    cache.update(identity=manifest["identity"], identity_sha256=_digest(manifest["identity"]))
    write_json(cache_path, cache)
    result = collect_batch(root)
    assert result["status"] == "incomplete_or_invalid"
    assert any("reviewed task-specific weights" in e for c in result["conditions"] for e in c["errors"])


def test_different_bundle_cannot_be_merged_into_the_intended_batch(tmp_path):
    root = make_outputs(tmp_path / "download")
    path = root / "4class-gray" / "remote_job_manifest.json"
    manifest = json.loads(path.read_text())
    manifest["bundle_sha256"] = "b" * 64
    write_json(path, manifest)
    result = collect_batch(root)
    assert result["status"] == "incomplete_or_invalid"
    assert any("code bundle mismatch" in e for e in result["errors"])
