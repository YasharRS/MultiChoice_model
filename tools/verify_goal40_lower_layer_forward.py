"""Replay exact frozen visual paths on a small metadata-selected ownTRAIN sample."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import os
from pathlib import Path
from time import perf_counter, process_time

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

from tools.audit_goal39_image_choice_localization import EPOCHS
from tools.audit_goal39_raw_regional_signal import MANIFESTS
from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent / "work"
OUT = WORK / "pooled_human_fit_20261112_v40"
SCHEMA = "goal40_lower_layer_exact_forward_fixture_v1"
TASKS = ("3class", "4class")
NOISE = (.68, .74, .8, .86, .92)
SCOPE = "original protocol_01 source_0 ownTRAIN only"
PROTOCOL = WORK / "pooled_human_fit_20261101/protocol_01.json"
PROTOCOL_SHA = "a66fc488cf004c2e5ac901cb6a610832ca799befbf8ab0bbff03d07472541518"
CATALOG = WORK / "pooled_human_fit_20261103_v29/visual_model_audit_20261103_01/catalog.json"
PIXEL_SHA = {
    "3class": "caeedc99b5378e8d398840e38d6479074eed69355f55f3d28692aef4d27f5100",
    "4class": "5604a5ca9a4c2f456e2c8dc640bea79c929701881f5efdd7ad6ec64e45c56162",
}
SOURCES = (Path(__file__), *(ROOT / f"vision/{name}.py" for name in (
    "model", "frozen_cases", "homeostatic_controls", "preprocessing", "layer_audit", "checkpoints",
    "balanced_retraining", "training_settings", "config")))
WATCHDOG_SECONDS = 480.


def output_scope(path):
    require(path.resolve().parent == OUT.resolve() and not path.exists(), "Use a new Goal40 output")


def selected_rows(rows, task):
    chosen, used = [], set()
    for order, noise in enumerate(NOISE):
        label = order % int(task[0])
        choices = [row for row in rows if row["label"] == label and row["noise_level"] == noise
                   and row["source_id"] not in used]
        require(len(choices) >= 25, "Too few original TRAIN stimuli in the fixture cell")
        row = min(choices, key=lambda r: sha256(
            f"goal40-lower-layer-fixture-v1|{task}|{noise:.2f}|{r['source_id']}".encode()).hexdigest())
        chosen.append(row)
        used.add(row["source_id"])
    require(set(row["label"] for row in chosen) == set(range(int(task[0]))), "Fixture omits a class")
    return chosen


def case_spec(task, protocol, model):
    pixels = bind(WORK / f"pooled_human_fit_20261112_v39/k{task[0]}_presented_images_01/manifest.json")
    frozen = bind(WORK / f"iterative_human_fit/20261031t201300z/frozen_case_analysis_{task}/verified/comparison.json")
    require(pixels["sha256"] == PIXEL_SHA[task] and frozen["sha256"] == MANIFESTS[task][0],
            "Unexpected original JPEG or Conv3 cache provenance")
    archive = read(checked(frozen))
    originals = read(checked(pixels))
    original_case = archive["cases"]["trained"]
    checkpoint, metadata = model["checkpoint"], model["metadata"]
    require(originals["status"] == "original_JPEGs_verified" and originals["version"] == 32
            and originals["raw_human_data_read"] is False and originals["protocol"]["sha256"] == PROTOCOL_SHA
            and originals["case_manifest"] == frozen and original_case["checkpoint_sha256"] == MANIFESTS[task][1]
            and original_case["checkpoint_sha256"] == checkpoint["sha256"]
            and original_case["checkpoint_metadata_sha256"] == metadata["sha256"]
            and model["model_class"] == "IncomingMassVisionModel" and model["profile"] == "gray_background",
            "Protected SNN case or original presented archive changed")
    checked(checkpoint)
    checked(metadata)
    task_protocol = protocol["tasks"][task]
    fold = task_protocol["folds"]["source"][0]
    rows = originals["rows"]
    require(set(row["source_id"] for row in rows) == set(fold["train_ids"])
            and not set(fold["train_ids"]) & set(fold["validation_ids"])
            and len(rows) == len(fold["train_ids"]) * len(NOISE)
            and Counter((row["label"], row["noise_level"]) for row in rows)
            == Counter({(label, noise): 28 for label in range(int(task[0])) for noise in NOISE})
            and archive["classes"] == task_protocol["classes"], "Original visual source partition differs")
    selection = selected_rows(rows, task)
    wanted = {row["index"] for row in selection}
    located = {}
    for chunk in archive["chunks"]:
        row_ref = dict(path=chunk["rows_path"], sha256=chunk["rows_sha256"])
        chunk_rows = read(checked(row_ref))
        for offset, row in enumerate(chunk_rows):
            index = row["row_index"]
            if row["split"] != "test_noisy" or index not in wanted:
                continue
            require(index not in located, "Duplicate archived Conv3 row")
            located[index] = dict(offset=offset, array=dict(path=chunk["array_path"], sha256=chunk["sha256"]),
                                  row_file=row_ref, row=row)
    require(set(located) == wanted, "Some original fixture rows are missing in frozen Conv3")
    checks = []
    for row in selection:
        match = located[row["index"]]
        ref = match.pop("row")
        require(all(ref[key] == row[key] for key in ("source_id", "label", "noise_level"))
                and ref["input"]["image_sha256"] == row["sha256"]
                and ref["input"]["kind"] == "original_TEST_file", "Archived presented image bytes differ")
        checked(match["array"])
        jpeg = {"path": row["path"], "sha256": row["sha256"]}
        checked(jpeg)
        checks.append(dict(index=row["index"], source_id=row["source_id"], label=row["label"],
                           noise_level=row["noise_level"], jpeg=jpeg, archived_conv3=match))
    return dict(checkpoint=checkpoint, metadata=metadata, model=original_case,
                frozen_conv3_manifest=frozen, original_JPEG_manifest=pixels, rows=checks)


def register(output):
    output_scope(output)
    start = process_time()
    protocol = bind(PROTOCOL)
    require(protocol["sha256"] == PROTOCOL_SHA, "Original protocol_01 changed")
    catalogue = bind(CATALOG)
    models = {r["task"]: r for r in read(checked(catalogue))["entries"] if r["current"]}
    original = read(checked(protocol))
    cases = {task: case_spec(task, original, models[task]) for task in TASKS}
    return save_new(output, dict(schema=SCHEMA, status="locked_before_forward", scope=SCOPE,
        source=[bind(p) for p in SOURCES], protocol=protocol, catalogue=catalogue, cases=cases,
        selection="Five samples per task, one at every original noise level. Rotate classes in their original order. "
                  "Within each class/noise cell choose smallest fixed SHA-256 of task/noise/source among unused sources.",
        encoder="Exact protected gray_background S1Transform, 30 ordered latency bins. "
                "Restore saved initial-mass channel thresholds and never recompute.",
        pooling="Conv1 and Conv2 first threshold crossings only. Disjoint 3x3 spatial regions. "
                "Three registered duration-weighted cumulative epoch means in the original 30-bin order.",
        equivalence="Exact Conv3 regional and global event array equality to the original verified GPU cache. "
                    "Keep a compact mismatch receipt if a CPU forward differs.",
        epochs=EPOCHS, single_cpu_slot=True, wall_watchdog_seconds=WATCHDOG_SECONDS,
        registration_process_seconds=process_time()-start, human_outcomes_opened=False, recorded_at=now()))


def epoch_summaries(regional, widths):
    cumulative = np.cumsum(regional, axis=0, dtype=np.float64)
    return np.stack([np.average(cumulative[a:b], axis=0, weights=widths[a:b])
                     for a, b in EPOCHS]).astype(np.float32)


def compare_conv3(actual, archive, offset):
    stats = {}
    for name in ("regional_sum", "global_sum"):
        saved = archive[f"trained__{name}"][offset]
        value = actual[name]
        require(saved.shape == value.shape and saved.dtype == value.dtype, "Frozen Conv3 cache geometry differs")
        dif = value.astype(np.int32) - saved.astype(np.int32)
        stats[name] = dict(equal=bool(np.array_equal(saved, value)), changed_entries=int(np.count_nonzero(dif)),
                           max_abs_difference=int(np.abs(dif).max()),
                           old_sum=int(saved.sum()), new_sum=int(value.sum()),
                           archived_sha256=sha256(saved.tobytes()).hexdigest(),
                           actual_sha256=sha256(value.tobytes()).hexdigest())
    return stats


def one_image(model, transform, row, widths, output):
    import torch
    from PIL import Image
    from vision.frozen_cases import event_summaries
    from vision.layer_audit import summarize_wave
    from vision.model import Conv3Activity, _latched_first_crossings

    start = perf_counter()
    checkpoint = row["archived_conv3"]
    images = checked(row["jpeg"])
    arrays = {}
    with Image.open(images) as image:
        require(image.size == (256, 256), "Original presented image geometry changed")
        spikes = transform(image)
    with torch.no_grad():
        layers = model.intermediate(spikes)
        raw, wave, _ = layers[3]
        latch, first = _latched_first_crossings(wave)
        current = event_summaries(Conv3Activity(raw, latch, first))
        layers_stats = {}
        for layer in (1, 2):
            pooled, stats = summarize_wave(layers[layer][1])
            arrays[f"conv{layer}_epoch_regional"] = epoch_summaries(pooled["regional_sum"], widths)
            layers_stats[str(layer)] = stats
    with np.load(checked(checkpoint["array"]), allow_pickle=False) as archived:
        comparison = compare_conv3(current, archived, checkpoint["offset"])
        if not all(value["equal"] for value in comparison.values()):
            for name in ("regional_sum", "global_sum"):
                arrays[f"archived_conv3_{name}"] = archived[f"trained__{name}"][checkpoint["offset"]].copy()
                arrays[f"observed_conv3_{name}"] = current[name]
    with output.open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    return dict(index=row["index"], source_id=row["source_id"], label=row["label"], noise_level=row["noise_level"],
                jpeg=row["jpeg"], archived_conv3=checkpoint["array"], conv3=comparison, earlier_layers=layers_stats,
                artifact=bind(output), wall_seconds=perf_counter()-start)


def run(registration, expected, output):
    output_scope(output)
    started, cpu = perf_counter(), process_time()
    lock = read(registration)
    require(bind(registration)["sha256"] == expected and lock["schema"] == SCHEMA
            and lock["status"] == "locked_before_forward" and lock["source"] == [bind(p) for p in SOURCES]
            and lock["human_outcomes_opened"] is False, "Exact prospective fixture lock required")
    checked(lock["protocol"])
    checked(lock["catalogue"])
    output.mkdir()
    report_path = output / "report.json"
    receipt = dict(schema=SCHEMA, status="started", registration=bind(registration), tasks={},
                   human_outcomes_opened=False, native_runs=0, snn_training=False, full_maps_saved=False)
    try:
        with reserve(WORK / "cpu_fit_slots", timeout=30):
            import torch
            from vision.checkpoints import state_sha256
            from vision.frozen_cases import SharedFrozenExtractor, restore_learned_case
            from vision.preprocessing import S1Transform

            torch.set_num_threads(1)
            torch.set_num_interop_threads(1)
            transform = S1Transform("gray_background", timesteps=30)
            receipt.update(torch_version=str(torch.__version__), threads=torch.get_num_threads(),
                           backend="cpu", preprocessing=transform.metadata())
            for task in TASKS:
                case = lock["cases"][task]
                checked(case["frozen_conv3_manifest"])
                checked(case["original_JPEG_manifest"])
                model, identity = restore_learned_case(checked(case["checkpoint"]), checked(case["metadata"]), task,
                                                       device="cpu", expected_metadata_sha256=case["metadata"]["sha256"])
                require(identity == case["model"], "Exact saved SNN identity did not restore")
                initial = SharedFrozenExtractor.activation_signature(model)
                report = receipt["tasks"][task] = dict(identity=identity, rows=[])
                # Original protected K3 and K4 both use 30 bins on 50--1050 ms with .1 ms ticks.
                widths = np.diff(np.rint(np.linspace(50., 1050., 31) / .1))
                for row in case["rows"]:
                    if perf_counter()-started > WATCHDOG_SECONDS:
                        raise TimeoutError("CPU forward fixture watchdog reached before a new stimulus")
                    checked(row["archived_conv3"]["row_file"])
                    name = output / f"k{task[0]}_{row['index']:03d}.npz"
                    values = one_image(model, transform, row, widths, name)
                    report["rows"].append(values)
                    save_new(name.with_suffix(".json"), values)
                    equal = all(value["equal"] for value in values["conv3"].values())
                    print(f"{task} noise {row['noise_level']:.2f} Conv3 equal={equal} "
                          f"seconds={values['wall_seconds']:.3f}", flush=True)
                require(state_sha256(model) == identity["parameter_sha256"]
                        and SharedFrozenExtractor.activation_signature(model) == initial,
                        "Frozen weights or physical thresholds changed during the fixture")
                report["weights_and_activation_unchanged"] = True
                del model
        rows = [row for report in receipt["tasks"].values() for row in report["rows"]]
        receipt["images_completed"] = len(rows)
        receipt["exact_conv3_replay"] = (len(rows) == 10 and
            all(value["equal"] for row in rows for value in row["conv3"].values()))
        receipt["status"] = "verified_exact_forward_fixture" if receipt["exact_conv3_replay"] else "CPU_GPU_feature_mismatch"
    except Exception as error:
        receipt.update(status="execution_failed", error_type=type(error).__name__, error=str(error))
        raise
    finally:
        receipt.update(process_seconds=process_time()-cpu, wall_seconds=perf_counter()-started, recorded_at=now())
        save_new(report_path, receipt)
    return bind(report_path)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    lock = sub.add_parser("register")
    execute = sub.add_parser("run")
    for command in (lock, execute):
        command.add_argument("--output", required=True, type=Path)
    execute.add_argument("--registration", required=True, type=Path)
    execute.add_argument("--sha256", required=True)
    args = parser.parse_args()
    print(register(args.output) if args.action == "register" else run(args.registration, args.sha256, args.output))
