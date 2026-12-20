"""Offline verification of the published GPU run. No model fitting or inference."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = ROOT / "work"
REF = HERE / "reference"
TASKS = {"3class": ([39, 44, 59], 141), "4class": ([185, 194, 245, 174], 770)}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def check_file(path, expected):
    with path.open("rb") as stream:
        observed = hashlib.file_digest(stream, "sha256").hexdigest()
    if observed != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")


def verify_release(task, assets=None, inputs_only=False):
    for name, expected in read(HERE / "source_sha256.json").items():
        check_file(ROOT / name, expected)
    if assets is None:
        return
    for name, expected in read(HERE / "artifact_sha256.json").items():
        if name.startswith(task + "/") and not (inputs_only and "/raw/" in name):
            check_file(assets / name, expected)


def check_inputs(task, folder):
    from unit_causal_generator import load_capsule, events_from_neurons, bin_rates

    protocol = read(HERE / task / "protocol.json")
    sizes, distinct = TASKS[task]
    k = len(sizes)
    n = k * 180
    capsule = load_capsule(folder / "input_capsule.npz")
    pools = folder / "selected_pools.npz"
    check_file(pools, str(capsule["selected_pools_sha256"]))
    check_file(folder / "conv3_first_bin.npz", str(capsule["source_activity_sha256"]))
    with np.load(folder / "conv3_first_bin.npz", allow_pickle=False) as cache:
        first = cache["first_bin"]
        assert first.shape == (n, 90000)
        np.testing.assert_array_equal(cache["index"], np.arange(n))
        for key in ("activation_sha256", "checkpoint_sha256"):
            assert cache[key] == capsule[key]
    with np.load(pools, allow_pickle=False) as data:
        groups = [data[c + "_neuron_ids_0"] for c in capsule["classes"]]
        assert list(map(len, groups)) == sizes
        assert len(np.unique(np.concatenate(groups))) == distinct
    with np.load(REF / "aggregate_reference.npz", allow_pickle=False) as data:
        for key in ("classes", "source_id"):
            np.testing.assert_array_equal(capsule[key], data[task + "__" + key])
    events = events_from_neurons(first, pools,
        checkpoint_sha256=str(capsule["checkpoint_sha256"]),
        activation_sha256=str(capsule["activation_sha256"]))
    np.testing.assert_array_equal(events, capsule["unit_first_event_by_bin"])
    assert int(capsule["native_total_neurons"]) == 1000 * k
    assert int(capsule["native_pool_size"]) == 120 * k
    rates = bin_rates(capsule, np.arange(n), dose_scale=protocol["mu0"])
    assert rates.shape == (n, 30, k) and np.all(np.isfinite(rates))
    return rates


def check_batches(task, raw, rates):
    manifest = read(raw / "dataset_manifest.json")
    n, _, k = rates.shape
    assert manifest["task"] == task and manifest["status"] == "complete_verified"
    assert manifest["config"]["total_neurons"] == k * 1000
    assert manifest["pool_size"] == k * 120
    assert manifest["repeat_ids"] == list(range(10))
    assert len(manifest["batches"]) == (50 if k == 3 else 60)
    seeds = set()
    coverage = np.zeros((10, n), dtype=int)
    for row in manifest["batches"]:
        name = f"r{row['repeat']:02d}_b{row['batch']:02d}.npz"
        assert row["raw_file"] == name
        with np.load(raw / name, allow_pickle=False) as data:
            assert int(data["seed"]) == row["seed"] == int(data["compiled_executable_reported_seed"])
            assert row["seed"] not in seeds
            seeds.add(row["seed"])
            assert int(data["repeat"]) == row["repeat"]
            use = data["phase"] == "data"
            indices = data["image_indices_0"][use]
            assert len(indices) == row["data_images"] and np.all((indices >= 0) & (indices < n))
            np.add.at(coverage[row["repeat"]], indices, 1)
            np.testing.assert_allclose(data["input_bin_rates_hz"][use], rates[indices], rtol=0, atol=1e-11)
    np.testing.assert_array_equal(coverage, np.ones_like(coverage))
    return len(seeds)


def compare_arrays(expected, actual):
    errors = []
    with np.load(expected, allow_pickle=False) as ref, np.load(actual, allow_pickle=False) as result:
        assert set(ref.files) == set(result.files)
        for key in ref.files:
            a, b = ref[key], result[key]
            assert a.shape == b.shape and a.dtype.kind == b.dtype.kind, key
            if a.dtype.kind == "f":
                np.testing.assert_allclose(a, b, atol=2e-12, rtol=0, equal_nan=True, err_msg=key)
                finite = np.isfinite(a)
                errors.append(float(np.max(np.abs(a[finite] - b[finite]), initial=0)))
            else:
                np.testing.assert_array_equal(a, b, err_msg=key)
        return dict(paths=len(ref["choice"]), arrays=len(ref.files), max_abs_error=max(errors))


def decode(task, raw, out):
    protocol = read(HERE / task / "protocol.json")
    if task == "3class":
        sys.path.insert(0, str(WORK / "threeclass_142_locked_R10_20261122_01/native"))
        import locked_r10_analysis as reader

        summary = reader.assess(raw, REF, out, protocol)
        assert summary["acceptance"]["primary_numeric_pass"]
        assert summary["acceptance"]["native_controls_and_response_all_repeats_pass"]
        exceptions = [(r["C1_defined"], r["C1_total"]) for r in summary["repeat_guards"]
                      if not r["confidence_C1_guard_pass"]]
        assert exceptions == [(395, 418)]
        assert not summary["repeat_guards"][9]["confidence_C1_guard_pass"]
        stats = summary["fixed_reader"]
        actual = out / "locked_reader_arrays.npz"
    else:
        sys.path[:0] = [str(WORK / "unit_wang_4class_R10_20261122_01"),
                        str(WORK / "unit_local_joint_refit_20261121_01/code")]
        import r10_driver as reader

        manifest = reader.validate_dataset(raw, protocol)
        stats = reader.evaluate_streaming(raw, REF, out, protocol)
        decision = reader.task_acceptance(manifest, stats, read(out / "pooled/report.json"), protocol)
        assert decision["task_R10_primary_acceptance_passed"]
        actual = out / "pooled/evaluation_arrays.npz"
    report = compare_arrays(HERE / task / "expected.npz", actual)
    for metric in ("accuracy_MAE_pp", "DT_MAE_ms", "confidence_MAE_points"):
        report[metric] = stats[metric]
    if task == "3class":
        report["C1_exception"] = "Repeat 10 retained with 395/418 defined, below the original minimum 398."
    return report


def main():
    if not __debug__:
        raise RuntimeError("Enable Python assertions to verify the archive")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=[*TASKS, "both"], default="both")
    parser.add_argument("--assets", type=Path, help="Parent of the extracted 3class and 4class folders")
    parser.add_argument("--out", type=Path, help="New output directory, one subdirectory per task")
    parser.add_argument("--inputs-only", action="store_true", help="Skip raw batches and decoding")
    args = parser.parse_args()
    if (args.assets is None) != (args.out is None) or (args.inputs_only and args.assets is None):
        parser.error("Pass --assets and --out together for event verification or replay")
    if args.task == "both":
        for task in TASKS:
            subprocess.run([sys.executable, "-B", __file__, *sys.argv[1:], "--task", task], check=True)
        return
    task = args.task
    verify_release(task, args.assets, args.inputs_only)
    if args.assets is None:
        print(f"{task}: source and reference digests verified. No event or trace data loaded.")
        return
    folder = args.assets.resolve() / task
    out = args.out.resolve() / task
    if out.is_relative_to(args.assets.resolve()) or out.is_relative_to(ROOT):
        parser.error("Use an output directory outside the assets and repository")
    out.mkdir(parents=True, exist_ok=False)
    sys.path[:0] = [str(HERE / task), str(HERE / "runtime"), str(HERE / "runtime/native_source")]
    rates = check_inputs(task, folder)
    report = dict(task=task, images=len(rates), verified_rate_values=rates.size, new_simulations=0)
    if not args.inputs_only:
        raw = folder / "raw"
        report["batches"] = check_batches(task, raw, rates)
        report.update(decode(task, raw, out))
    result = json.dumps(report, indent=2, allow_nan=False)
    (out / "verification.json").write_text(result + "\n", encoding="utf8")
    print(result)


if __name__ == "__main__":
    main()
