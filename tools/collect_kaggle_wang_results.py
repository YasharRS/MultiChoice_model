"""Verify downloaded Wang GPU pilot artifacts without contacting Kaggle.

Execution status and scientific completeness are deliberately separate: an
errored worker can leave valid cases, but one valid case is not a complete pilot.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from decision.config import WangConfig
from decision.readout import causal_rates, pilot_conditions, summarize_readout, threshold_readout


SCHEMA = "wang_verified_comparison_v1"
NOTE = ("Twenty repetitions are a pilot. Unequal choice frequencies do not establish a persistent "
        "population bias; missing choices are not evidence of symmetry. Conditions reuse common "
        "random numbers and are not independent samples. Neural latency is simulation time, not "
        "human reaction time; the rate gap is an uncalibrated neural diagnostic. No vision or human fit is tested.")


class MissingArtifact(ValueError):
    """An artifact has not yet been downloaded, rather than failing integrity."""


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read(path):
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object: " + str(path))
    return value


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _same(expected, actual, name):
    """Compare JSON summaries with explicit numeric tolerance and no NaNs."""
    if isinstance(expected, dict):
        _require(isinstance(actual, dict), name + " is not an object")
        for key, value in expected.items():
            _require(key in actual, name + " missing " + key)
            _same(value, actual[key], name + "." + key)
    elif isinstance(expected, list):
        _require(isinstance(actual, list) and len(expected) == len(actual), name + " length mismatch")
        for index, (left, right) in enumerate(zip(expected, actual)):
            _same(left, right, f"{name}[{index}]")
    elif isinstance(expected, (int, float)) and not isinstance(expected, bool):
        _require(isinstance(actual, (int, float)) and not isinstance(actual, bool) and
                 math.isfinite(actual) and math.isclose(expected, actual, rel_tol=1e-10, abs_tol=1e-10),
                 name + " numerical mismatch")
    else:
        _require(type(expected) is type(actual) and expected == actual, name + " mismatch")


class Inventory:
    def __init__(self, path, job, deployment, run_root):
        self.path = Path(path)
        if not self.path.is_file():
            raise MissingArtifact("Artifact inventory is not available")
        self.value = _read(self.path)
        value = self.value
        _require(value.get("schema") == "vision_artifact_inventory_v1", "Unknown artifact inventory schema")
        for key, expected in (("job", job["job"]), ("account", job["account"]),
                              ("ref", job["kernel_slug"]), ("version_number", deployment["version_number"])):
            _require(value.get(key) == expected, "Inventory identity mismatch: " + key)
        identity = hashlib.sha256(job["kernel_slug"].encode()).hexdigest()[:12]
        expected_folder = (Path(run_root) / "artifact_backups" / job["job"] / identity /
                           f"v{deployment['version_number']}").resolve()
        _require(Path(value["local_directory"]).resolve() == expected_folder, "Unexpected inventory backup directory")
        self.files, self.verified, self.unavailable = {}, {}, []
        for item in value.get("files", []):
            name = item["name"]
            parts = name.split("/")
            _require(name and not name.startswith("/") and all(p not in ("", ".", "..") and ":" not in p and "\\" not in p for p in parts),
                     "Unsafe canonical artifact name")
            _require(name not in self.files, "Duplicate canonical artifact name: " + name)
            self.files[name] = item
            if item.get("backup_status") not in ("downloaded", "verified"):
                self.unavailable.append(name)
                continue
            local = Path(item.get("local_path", "")).resolve()
            _require(local.is_relative_to(expected_folder), "Artifact escaped its exact-version backup directory")
            _require(local.is_file(), "Downloaded artifact is missing: " + name)
            _require(local.stat().st_size == item.get("downloaded_bytes"), "Inventory size mismatch: " + name)
            _require(bool(re.fullmatch(r"[0-9a-f]{64}", item.get("sha256", ""))) and sha256(local) == item["sha256"],
                     "Inventory SHA256 mismatch: " + name)
            self.verified[name] = local

    def get(self, name):
        if name not in self.verified:
            raise MissingArtifact("Artifact is not downloaded: " + name)
        return self.verified[name]

    def json(self, name):
        return _read(self.get(name))

    def bound(self, name, evidence):
        path = self.get(name)
        _require(path.stat().st_size == evidence["bytes"] and sha256(path) == evidence["sha256"],
                 "Published report artifact hash mismatch: " + name)
        return path


def _source_and_identity(inventory, job, manifest, deployment):
    remote = inventory.json("remote_job_manifest.json")
    _require(remote.get("schema") == "wang_gpu_job_v1", "Unexpected remote job schema")
    for key, expected in (("job", job["job"]), ("run_id", manifest["run_id"]),
                          ("account", job["account"]), ("kernel_slug", job["kernel_slug"]),
                          ("version_number", deployment["version_number"]),
                          ("bundle_sha256", job["bundle_sha256"]), ("n_choices", job["n_choices"]),
                          ("gpu_required", True), ("vision_connected", False), ("human_fitting", False), ("snn_training", False)):
        _require(remote.get(key) == expected, "Remote job identity mismatch: " + key)
    expected_source = manifest["source_manifests"][str(job["n_choices"]) ]
    _require(remote.get("source_manifest") == expected_source, "Remote source/evidence manifest differs from prepared source")
    code_hashes = {name: value for name, value in expected_source["files"].items() if name.startswith("decision/")}
    shared = hashlib.sha256(json.dumps(code_hashes, sort_keys=True).encode()).hexdigest()
    _require(shared == manifest["shared_code_sha256"] == job["shared_code_sha256"], "Shared decision source hash mismatch")
    # These local functions are used to interpret the saved data. Do not silently
    # reinterpret an older run with a changed readout or comparison routine.
    for name in ("decision/config.py", "decision/readout.py", "decision/validation.py"):
        _require(sha256(ROOT / name) == code_hashes[name], "Collector interpretation source differs: " + name)
    prefix = "wang_code/" + job["bundle_sha256"][:16] + "/"
    _require(inventory.json(prefix + "source_manifest.json") == expected_source, "Saved source manifest differs")
    for name, expected in expected_source["files"].items():
        _require(sha256(inventory.get(prefix + name)) == expected, "Saved source/evidence bytes differ: " + name)
    local_gate = inventory.json(prefix + "validation_evidence/report.json")
    _require(local_gate.get("passed") is True and local_gate.get("status") == "passed" and
             set(local_gate.get("cases", {})) == {"2", "3", "4"} and
             all(c.get("passed") is True for c in local_gate["cases"].values()) and
             local_gate["cases"]["2"].get("supplied_script_vs_dense", {}).get("passed") is True,
             "Bundled literal-source/local parity gate did not pass")
    return remote, prefix


def _gpu_gate(inventory, prefix, k):
    import numpy as np
    from decision.validation import compare_snapshots
    gpu = inventory.json("wang_outputs/gpu_validation/report.json")
    _require(gpu.get("status") == "passed" and gpu.get("passed") is True and
             gpu.get("backend") == "cuda_standalone" and set(gpu.get("cases", {})) == {"2", str(k)} and
             gpu.get("brian2_version") == "2.10.1" and gpu.get("brian2cuda_version") == "1.0b1",
             "Exact binary/target CUDA gate is not passed")
    reference = inventory.json(prefix + "validation_evidence/replay_reference/reference_manifest.json")
    _require(gpu.get("tolerances") == reference["tolerances"], "CUDA gate tolerances differ from local reference")
    recomputed = {}
    for choice in (2, k):
        case = gpu["cases"][str(choice)]
        _require(case.get("passed") is True and case.get("batch_size") == (1 if choice == 2 else 2) and
                 all(case.get(name, {}).get("passed") is True for name in
                     ("canonical_cpu_vs_cuda_population_exact", "dense_trial0_vs_cuda_population_exact", "source_semantics")) and
                 all(case["source_semantics"].get("checks", {}).values()) and
                 (choice == 2 or case.get("distinct_replay_batch2_isolation") is True), "CUDA case failed: " + str(choice))
        role = "reference.npz" if choice == 2 else "batch2_reference.npz"
        spec = reference["cases"][str(choice)]["files"][role]
        path = inventory.get(prefix + "validation_evidence/replay_reference/" + spec["path"])
        with np.load(path, allow_pickle=False) as values:
            expected = {key: values[key] for key in values.files}
        with np.load(inventory.get(f"wang_outputs/gpu_validation/cuda_snapshot_K{choice}.npz"), allow_pickle=False) as values:
            actual = {key: values[key] for key in values.files}
        compared = compare_snapshots(expected, actual, .1)
        _require(compared["passed"], "Independent saved CPU/CUDA snapshot comparison failed: " + str(choice))
        recomputed[str(choice)] = compared
    return gpu, recomputed


def _case(inventory, config, prescribed, summary):
    import numpy as np
    name = prescribed["id"]
    _require(summary.get("condition") == prescribed, "Unexpected stimulus condition: " + name)
    _require(summary.get("config") == config.to_dict(), "Case circuit/configuration differs: " + name)
    _require(summary.get("threshold_hz") == 25.0 and summary.get("repetitions") == 20, "Case readout/repetition settings differ")
    metadata = summary.get("metadata", {})
    _same(config.to_dict(), metadata, name + ".metadata")
    _require(metadata.get("backend") == "cuda_standalone" and metadata.get("implementation") == "population_exact", "Wrong case implementation")
    base = "wang_outputs/cases/" + name + "/"
    artifacts = summary.get("artifacts", {})
    _require({"activity.npz", "readout.npz", "population_activity.png"}.issubset(artifacts), "Case artifacts are incomplete")
    for filename, evidence in artifacts.items():
        _require(PurePosixPath(filename).name == filename, "Unsafe case artifact name")
        inventory.bound(base + filename, evidence)
    with np.load(inventory.get(base + "activity.npz"), allow_pickle=False) as data:
        _require(all(data[key].dtype.kind in "biuf" and np.isfinite(data[key]).all() for key in data.files), "Nonfinite or nonnumeric activity arrays")
        counts, times = data["pool_counts"], data["time_ms"]
        ticks = round(config.duration_ms / config.dt_ms)
        _require(counts.shape == (20, config.n_choices, ticks) and times.shape == (ticks,), "Incomplete full-replica count/time geometry")
        _require(np.allclose(times, np.arange(ticks) * config.dt_ms, rtol=0, atol=1e-8), "Unexpected simulation clock")
        _require(np.all(counts <= config.pool_size), "Impossible spike counts within one population/tick")
        rates = causal_rates(counts, dt_ms=config.dt_ms, pool_size=config.pool_size)
        _require(data["causal_rates_hz"].shape == rates.shape and
                 np.allclose(data["causal_rates_hz"], rates, rtol=1e-10, atol=1e-10), "Saved causal rates disagree with raw counts")
        identical = all(np.array_equal(counts[0], row) for row in counts[1:])
        _require(summary.get("replica_count_traces_all_identical") is identical, "Replica independence diagnostic differs")
    readout = threshold_readout(rates, times, stimulus_on_ms=config.stim_on_ms)
    with np.load(inventory.get(base + "readout.npz"), allow_pickle=False) as saved:
        _require(set(saved.files) == set(readout), "Readout fields differ")
        for key, expected in readout.items():
            actual = saved[key]
            _require(actual.shape == expected.shape and actual.shape == (20,) and
                     np.allclose(actual, expected, rtol=1e-10, atol=1e-8, equal_nan=True), "Recomputed trial readout differs: " + key)
    recomputed = summarize_readout(readout, config.n_choices, favored_pool=prescribed["favored_pool"])
    _same(recomputed, summary, name + ".summary")
    _require(set(summary.get("sensitivity", {})) == {"15", "20", "25", "30"}, "Missing threshold sensitivity outcomes")
    for bound in (15, 20, 25, 30):
        view = readout if bound == 25 else threshold_readout(rates, times, threshold_hz=bound, stimulus_on_ms=config.stim_on_ms)
        _same(summarize_readout(view, config.n_choices, favored_pool=prescribed["favored_pool"]),
              summary["sensitivity"][str(bound)], name + ".sensitivity." + str(bound))
    gaps = readout["confidence_rate_gap_hz"][readout["choice"] >= 0]
    return dict(condition=prescribed, summary=recomputed, verified=True,
                confidence_rate_gap_hz_quantiles=np.quantile(gaps, [.1, .5, .9]).tolist() if len(gaps) else None,
                mean_population_rates_hz=rates.mean(axis=(0, 2)).tolist(),
                peak_mean_population_rates_hz=rates.mean(axis=0).max(axis=1).tolist(),
                replica_count_traces_all_identical=identical,
                plots={key: str(inventory.get(base + key)) for key in artifacts if key.endswith(".png")})


def collect_job(job, manifest, deployment, run_root):
    result = dict(job=job["job"], account=job["account"], ref=job["kernel_slug"],
                  version=deployment.get("version_number"), n_choices=job["n_choices"],
                  verification_status="unavailable", scientific_status="unavailable", cases=[], errors=[], warnings=[])
    try:
        _require(deployment.get("ref") == job["kernel_slug"] and deployment.get("account") == job["account"] and
                 deployment.get("version_number") == job.get("expected_version_number", 1), "Deployment ref/account/version differs")
        inventory = Inventory(Path(run_root) / "artifact_inventory" / (job["job"] + ".json"), job, deployment, run_root)
        result.update(inventory=str(inventory.path), inventory_sha256=sha256(inventory.path),
                      inventory_files_verified=len(inventory.verified), inventory_files_missing=len(inventory.unavailable),
                      backup_complete=inventory.value.get("backup_complete") is True,
                      session_status=inventory.value.get("session_status"))
        remote, prefix = _source_and_identity(inventory, job, manifest, deployment)
        result["execution_status"] = remote["status"]
        config = WangConfig(n_choices=job["n_choices"], batch_size=20, seed=job["seed"])
        report = inventory.json("wang_outputs/report.json")
        _require(report.get("schema") == "wang_gpu_pilot_v1" and report.get("config") == config.to_dict() and
                 report.get("backend") == "cuda_standalone" and report.get("cpu_fallback") is False and
                 all(report.get(key) is False for key in ("vision_connected", "human_fitting", "snn_training")), "Pilot config or scope differs")
        _same(dict(run_id=manifest["run_id"], ref=job["kernel_slug"], version=deployment["version_number"],
                   bundle_sha256=job["bundle_sha256"], source_reference_sha256=job["original_reference_sha256"]),
              report.get("provenance"), "pilot provenance")
        gpu, comparison = _gpu_gate(inventory, prefix, config.n_choices)
        _require(report.get("gpu_validation") == gpu, "Controller and standalone GPU reports differ")
        result.update(gpu_validation_passed=True, independently_recomputed_cuda_parity=comparison,
                      source_verified=True, config=report["config"], pilot_status=report["status"],
                      execution_reason=report.get("reason") or report.get("error"))
        for name, evidence in report.get("artifacts", {}).items():
            _require(not name.startswith("/") and all(part not in ("", ".", "..") and ":" not in part and "\\" not in part
                         for part in name.split("/")), "Unsafe published report artifact name")
            try:
                inventory.bound("wang_outputs/" + name, evidence)
            except MissingArtifact as exc:
                result["warnings"].append(str(exc))
        prescribed = {c["id"]: c for c in pilot_conditions(config.n_choices)}
        _require(job.get("conditions_expected") == len(prescribed), "Prepared condition total differs")
        pilot = inventory.json("wang_outputs/pilot_result.json")
        _require(pilot.get("backend") == "cuda_standalone" and pilot.get("condition_total") == len(prescribed), "Pilot condition total/backend differs")
        result["worker_error"] = pilot.get("error")
        # Durable summary files remain usable even if the worker was stopped
        # before appending its last completed case to the controller report.
        summaries = {}
        for source in (report.get("conditions", []), pilot.get("conditions", [])):
            names = [value.get("condition", {}).get("id") for value in source]
            _require(len(set(names)) == len(names), "Duplicate reported conditions")
            for value, name in zip(source, names):
                _require(name in prescribed, "Unexpected reported condition")
                if name in summaries:
                    _require(summaries[name] == value, "Controller/worker summaries disagree")
                summaries[name] = value
        for canonical in inventory.verified:
            match = re.fullmatch(r"wang_outputs/cases/([^/]+)/summary\.json", canonical)
            if match:
                name = match.group(1)
                _require(name in prescribed, "Unexpected saved condition")
                value = inventory.json(canonical)
                if name in summaries:
                    _require(summaries[name] == value, "Saved and reported condition summaries disagree")
                summaries[name] = value
        for name, condition in prescribed.items():
            if name in summaries:
                try:
                    result["cases"].append(_case(inventory, config, condition, summaries[name]))
                except MissingArtifact as exc:
                    result["warnings"].append(str(exc))
        result["conditions_verified"] = len(result["cases"])
        result["conditions_expected"] = len(prescribed)
        result["missing_conditions"] = [name for name in prescribed if name not in {c["condition"]["id"] for c in result["cases"]}]
        claimed_complete = remote["status"] == "complete" or report["status"] == "complete" or pilot["status"] == "complete"
        all_complete = all(value == "complete" for value in (remote["status"], report["status"], pilot["status"]))
        complete_lists = all({value.get("condition", {}).get("id") for value in source} == set(prescribed)
                             for source in (report.get("conditions", []), pilot.get("conditions", [])))
        if claimed_complete and (not all_complete or not complete_lists or report.get("condition_total") != len(prescribed)):
            raise ValueError("Complete execution claim is inconsistent or omits prescribed conditions")
        result["verification_status"] = "verified"
        result["scientific_status"] = "complete" if all_complete and not result["missing_conditions"] else "partial"
        if not result["backup_complete"]:
            result["warnings"].append("The artifact backup is incomplete; this comparison covers verified local files only.")
    except MissingArtifact as exc:
        result["warnings"].append(str(exc))
        result["scientific_status"] = "partial" if result["cases"] else "unavailable"
    except (ValueError, KeyError, TypeError, OSError, EOFError, zipfile.BadZipFile) as exc:
        result.update(verification_status="invalid", scientific_status="invalid")
        result["errors"].append(type(exc).__name__ + ": " + str(exc))
    return result


def _markdown(comparison):
    lines = ["# Verified Wang GPU pilot comparison", "", f"Run: `{comparison['run_id']}`. Scientific status: **{comparison['status']}**.",
             "", NOTE, "", "| Choices | Execution | Verified conditions | Scientific status |", "|---|---|---|---|"]
    for job in comparison["jobs"]:
        lines.append(f"| {job['n_choices']} | {job.get('execution_status', 'unavailable')} | {len(job['cases'])}/{job.get('conditions_expected', 2 + 2 * job['n_choices'])} | {job['scientific_status']} |")
    for job in comparison["jobs"]:
        lines += ["", f"## {job['n_choices']} choices", "", f"Notebook: [{job['ref']}](https://www.kaggle.com/code/{job['ref']}) (v{job['version']})."]
        if job.get("worker_error"):
            lines += ["", "Worker failure: " + job["worker_error"].replace("\n", " ")]
        for message in job["errors"] + job["warnings"]:
            lines += ["", message]
        for case in job["cases"]:
            summary = case["summary"]
            lines += ["", f"- `{case['condition']['id']}`: choices {summary['choice_counts']}; ties {summary['ties']}/20; no decision {summary['timeouts']}/20."]
            for label, path in case["plots"].items():
                lines.append(f"  [{label}](<{Path(path).as_posix()}>)")
        if job.get("missing_conditions"):
            lines += ["", "Missing conditions: " + ", ".join(job["missing_conditions"]) + "."]
    return "\n".join(lines) + "\n"


def collect(jobs_path, state_path, output_dir):
    manifest, state = _read(jobs_path), _read(state_path)
    _require(manifest.get("stage") == "wang_gpu_pilot" and state.get("run_id") == manifest.get("run_id"), "Jobs/deployment run identity differs")
    jobs = manifest["jobs"]
    _require(len(jobs) == 2 and {(j["account"], j["n_choices"]) for j in jobs} == {("yasharrs", 3), ("yasharrshahir", 4)}, "Expected exactly the two assigned GPU pilots")
    output = Path(output_dir).resolve()
    _require(not output.exists(), "Never overwrite an existing Wang comparison")
    results = [collect_job(job, manifest, state.get("jobs", {}).get(job["job"], {}), Path(state_path).resolve().parent) for job in jobs]
    status = ("invalid" if any(j["verification_status"] == "invalid" for j in results) else
              "complete" if all(j["scientific_status"] == "complete" for j in results) else
              "partial" if any(j["cases"] for j in results) else "unavailable")
    comparison = dict(schema=SCHEMA, run_id=manifest["run_id"], status=status,
        collected_at=datetime.now(timezone.utc).isoformat(), jobs_manifest=str(Path(jobs_path).resolve()),
        jobs_manifest_sha256=sha256(jobs_path), deployment=str(Path(state_path).resolve()),
        deployment_sha256=sha256(state_path), shared_code_sha256=manifest["shared_code_sha256"],
        collector_sha256=sha256(__file__),
        readout_settings=dict(causal_window_ms=50.0, threshold_hz=25.0, sensitivity_thresholds_hz=[15, 20, 25, 30]),
        interpretation_note=NOTE, jobs=results)
    output.mkdir(parents=True)
    (output / "comparison.json").write_text(json.dumps(comparison, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    fields = ["run_id", "job", "n_choices", "condition", "pool", "favored_pool", "choice_count", "choice_probability",
              "wilson95_low", "wilson95_high", "ties", "timeouts", "unique_choices", "mean_rate_hz", "peak_mean_rate_hz", "scientific_status"]
    with (output / "comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for job in results:
            for case in job["cases"]:
                summary = case["summary"]
                for pool in range(job["n_choices"]):
                    low, high = summary["choice_probability_wilson95"][pool]
                    writer.writerow(dict(run_id=manifest["run_id"], job=job["job"], n_choices=job["n_choices"],
                        condition=case["condition"]["id"], pool=pool + 1,
                        favored_pool="" if case["condition"]["favored_pool"] is None else case["condition"]["favored_pool"] + 1,
                        choice_count=summary["choice_counts"][pool], choice_probability=summary["choice_probability"][pool],
                        wilson95_low=low, wilson95_high=high, ties=summary["ties"], timeouts=summary["timeouts"],
                        unique_choices=summary["unique_choices"], mean_rate_hz=case["mean_population_rates_hz"][pool],
                        peak_mean_rate_hz=case["peak_mean_population_rates_hz"][pool], scientific_status=job["scientific_status"]))
    (output / "report.md").write_text(_markdown(comparison), encoding="utf-8")
    return comparison


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    result = collect(args.jobs, args.state, args.output)
    print(json.dumps(dict(status=result["status"], run_id=result["run_id"],
        conditions_verified={str(j["n_choices"]): len(j["cases"]) for j in result["jobs"]})))
    return 1 if result["status"] == "invalid" else 0


if __name__ == "__main__":
    raise SystemExit(main())
