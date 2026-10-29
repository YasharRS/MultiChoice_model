"""CUDA-only orchestration gates without requiring a GPU or compiler."""
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest

from decision.config import WangConfig
from decision import runner
from decision.readout import pilot_conditions


def test_import_starts_no_model_and_imports_no_numeric_runtime():
    path = Path(runner.__file__)
    code = f"import runpy,sys; runpy.run_path({str(path)!r}); assert 'brian2' not in sys.modules and 'numpy' not in sys.modules"
    process = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=15)
    assert process.returncode == 0, process.stderr


@pytest.mark.parametrize("change", [dict(n_choices=2), dict(batch_size=1), dict(dt_ms=.5), dict(duration_ms=100), dict(stim_on_ms=100)])
def test_main_pilot_never_silently_reduces_or_changes_fidelity(change):
    with pytest.raises(ValueError):
        runner._validate_pilot_config(replace(WangConfig(3), **change))


def test_gpu_preflight_requires_linux_and_never_returns_cpu(monkeypatch):
    monkeypatch.setattr(runner.platform, "system", lambda: "Windows")
    with pytest.raises(RuntimeError, match="Linux"):
        runner.gpu_preflight()


def test_gpu_preflight_rejects_incompatible_pins(monkeypatch):
    monkeypatch.setattr(runner.platform, "system", lambda: "Linux")
    monkeypatch.setattr(runner.importlib.metadata, "version", lambda name: "2.11.0" if name == "brian2" else "1.0b1")
    with pytest.raises(RuntimeError, match="Pinned"):
        runner.gpu_preflight()


def test_gpu_preflight_requires_real_nvcc_and_gpu_tools(monkeypatch):
    monkeypatch.setattr(runner.platform, "system", lambda: "Linux")
    monkeypatch.setattr(runner.importlib.metadata, "version", lambda name: runner.PACKAGE_PINS[name])
    monkeypatch.setattr(runner.shutil, "which", lambda name: None)
    monkeypatch.setattr(runner.Path, "is_file", lambda self: False)
    with pytest.raises(RuntimeError, match="nvcc"):
        runner.gpu_preflight()


def case_result(root, config, case):
    directory = root / "cases" / case["id"]
    directory.mkdir(parents=True, exist_ok=True)
    artifacts = {}
    for name in ("activity.npz", "readout.npz", "population_activity.png"):
        path = directory / name
        path.write_bytes(b"opaque artifact fixture")
        artifacts[name] = dict(bytes=path.stat().st_size, sha256=runner._hash(path))
    return dict(condition=case, config=config.to_dict(), repetitions=20,
                choice_counts=[20] + [0] * (config.n_choices - 1), ties=0, timeouts=0, artifacts=artifacts)


def test_complete_status_requires_every_case_replica_and_saved_hash(tmp_path):
    config = WangConfig(3)
    expected = pilot_conditions(3)
    report = dict(status="complete", condition_total=8, conditions=[case_result(tmp_path, config, c) for c in expected])
    runner._validate_completed_cases(report, config, tmp_path)
    report["conditions"].pop()
    with pytest.raises(ValueError, match="missing"):
        runner._validate_completed_cases(report, config, tmp_path)
    report["status"] = "partial"
    runner._validate_completed_cases(report, config, tmp_path)
    report["conditions"][0]["repetitions"] = 19
    with pytest.raises(ValueError, match="incomplete"):
        runner._validate_completed_cases(report, config, tmp_path)


def test_cpu_reference_failure_blocks_main_gpu_pilot_and_preserves_report(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(runner, "gpu_preflight", lambda: {"status": "passed"})
    def child(mode, path, root, deadline, **kwargs):
        calls.append(mode)
        folder = Path(root) / "gpu_validation"
        folder.mkdir()
        (folder / "report.json").write_text(json.dumps(dict(status="failed", passed=False)))
        return dict(worker_exit_code=1, termination=None)
    monkeypatch.setattr(runner, "_child", child)
    root = tmp_path / "pilot"
    result = runner.run_pilot(WangConfig(3), root, validation_evidence={"reference_dir": "fixture"})
    assert result["status"] == "failed" and not result["cpu_fallback"]
    assert calls == ["validation"] and (root / "report.json").is_file()


def test_global_budget_preserves_output_reserve_and_never_starts_worker(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "_child", lambda *a, **kw: pytest.fail("Worker started after work budget expired"))
    result = runner.run_pilot(WangConfig(4), tmp_path / "pilot", deadline=runner.time.monotonic() + 100)
    assert result["status"] == "partial" and result["output_reserve_seconds"] == 300


def test_no_previous_output_is_overwritten(tmp_path):
    root = tmp_path / "old"
    root.mkdir()
    evidence = root / "completed.json"
    evidence.write_text("retained")
    with pytest.raises(FileExistsError):
        runner.run_pilot(WangConfig(3), root)
    assert evidence.read_text() == "retained"


def test_valid_controller_completion_requires_real_saved_case_provenance(tmp_path, monkeypatch):
    config = WangConfig(4)
    monkeypatch.setattr(runner, "gpu_preflight", lambda: {"status": "passed"})
    modes = []
    def child(mode, path, root, deadline, **kwargs):
        modes.append(mode)
        root = Path(root)
        if mode == "validation":
            folder = root / "gpu_validation"
            folder.mkdir()
            (folder / "report.json").write_text(json.dumps(dict(status="passed", passed=True)))
        else:
            cases = [case_result(root, config, c) for c in pilot_conditions(4)]
            (root / "pilot_result.json").write_text(json.dumps(dict(status="complete", condition_total=10, conditions=cases)))
        return dict(worker_exit_code=0, termination=None)
    monkeypatch.setattr(runner, "_child", child)
    result = runner.run_pilot(config, tmp_path / "valid", validation_evidence={"reference_dir": "fixture"})
    assert result["status"] == "complete" and len(result["conditions"]) == 10
    assert modes == ["validation", "pilot"]


def test_changed_saved_case_never_remains_valid(tmp_path):
    config = WangConfig(3)
    case = case_result(tmp_path, config, pilot_conditions(3)[0])
    (tmp_path / "cases/background_only/activity.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="absent or changed"):
        runner._validate_completed_cases(dict(status="partial", conditions=[case]), config, tmp_path)


def test_manual_build_uses_explicit_temp_directory_and_does_not_execute(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    class Device:
        def build(self, directory="output", run=True):
            # Model the real standalone API's independent, dangerous defaults.
            Path(directory).mkdir(parents=True)
            (Path(directory) / "compile_location.txt").write_text(str(run))
    intended = tmp_path / "temp" / "compiled"
    runner._compile_standalone(Device(), intended)
    assert (intended / "compile_location.txt").read_text() == "False"
    assert not (tmp_path / "output").exists()
