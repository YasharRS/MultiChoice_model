"""Rebuild protected Goal47 sensory rates and prepare the fixed regional timing mix."""

import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import sys

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent / "work"
OUT = WORK / "pooled_human_fit_20261113_v47"
sys.path.insert(0, str(ROOT))

import numpy as np

from behavioral.research.joint_intrinsic_image_plan import load_capsule
from bridge.cumulative_kernel import CumulativeKernelEvidenceModel, frequencies
from bridge.frozen_case_data import load_case
from bridge.schedule import construct_schedule
from tools.vision_artifacts import _io_path


PANEL_SHA256 = "a6828243207d3991c420175e964047a3f38eda06ebd35ba660cca280debb254a"
FROZEN = ROOT / "research/GOAL32_FROZEN_INPUT_AUDIT_20261105.json"
FROZEN_SHA256 = "b9aecf69805acf4e1cca82cda2b68088fae031a982e9a91cc153e022420a3e00"
ENDPOINTS = WORK / "pooled_human_fit_20261111_v38/full_corpus_choice_reporting_registration_03.json"
ENDPOINTS_SHA256 = "ff1a4e1405fbae4e15f704724769cc0a33764fdedcb53805470cff5bd8f02fcb"
IDENTITIES = {"3class": "joint-2ea97de7c3e9", "4class": "case-baseline"}
VISUAL_CACHE_HASHES = {
    "3class": "94123d98c5f6323ec1e4bee26fe733df4717e021dc6ca8a9e948c9e4399410ad",
    "4class": "a79fa5996a670e2a91acf1bc824bc82cc2ca5341e5e2c9c1c0357f54cab01b98",
}
INVENTORY_PATTERNS = {
    "3class": ("goal33-Ax-native-20261104t233000z", "wang-g33ax-3c-t11.json"),
    "4class": ("20261031t201300z-current-r10-20261101t213001z", "wang-r10-4c-s?.json"),
}
COUNT_KEYS = {"index", "reference_coarse", "regional_coarse", "blank_reference_coarse", "blank_regional_coarse"}
TICKS = np.rint(np.linspace(50., 1050., 31) / .1).astype(np.int64)
TICK_SECONDS = .0001
HZ_TOLERANCE = 1e-9
MIX = "candidate_hz = 0.5 * reference_hz + 0.5 * regional_hz"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def bind(path):
    path = Path(path).resolve()
    with _io_path(path).open("rb") as stream:
        return {"path": str(path), "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}


def checked(reference):
    actual = bind(reference["path"])
    require(actual["sha256"] == reference["sha256"], f"Input hash changed: {actual['path']}")
    return _io_path(actual["path"])


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def fixed(path, digest):
    return read(checked({"path": str(path), "sha256": digest}))


def save_json(path, payload):
    with _io_path(path).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write("\n")


def task_inputs(task, panel_path):
    panel = fixed(panel_path, PANEL_SHA256)
    require(panel["status"] == "locked_before_candidate_features" and panel["context"] == "source_0",
            "Original prospectively locked source_0 panel required")
    spec = fixed(FROZEN, FROZEN_SHA256)["tasks"][task]
    endpoint_spec = fixed(ENDPOINTS, ENDPOINTS_SHA256)["tasks"][task]
    screen = panel["tasks"][task]["screen_indices"]
    confirm = panel["tasks"][task]["confirm_indices"]
    k = int(task[0])
    require(len(set(screen)) == len(set(confirm)) == 30*k and not set(screen) & set(confirm),
            "The original disjoint balanced screen and confirmation panels are required")
    indices = np.array(sorted(screen + confirm), dtype=np.int64)
    case = spec["input_settings"]["evidence_case"]
    capsule_manifest = checked(spec["manifest"])
    checkpoint = spec["SNN_checkpoint_sha256"]
    capsule = load_capsule(capsule_manifest.parent, spec["manifest"]["sha256"], task, checkpoint)
    visual_capsule = capsule.base if task == "3class" else capsule
    visual_case = visual_capsule.cases["causal-kernel"]
    base_mapping = visual_capsule.bound(visual_case["mapping_relative_path"], visual_case["mapping_sha256"])
    model = CumulativeKernelEvidenceModel.load(base_mapping)
    head = capsule.cases[case]
    scale = spec["static_clean_visual_TRAIN_q95"]
    if task == "3class":
        require(head["source_frozen_RFF_mapping_sha256"] == visual_case["mapping_sha256"],
                "Human-TRAIN t11 head is attached to another RFF basis")
        head_path = capsule.bound(head["head_path"], head["mapping_sha256"])
        weights = np.load(head_path, allow_pickle=False)
        model = replace(model, weights=weights, positive_scale95=scale)
    else:
        head_path = base_mapping
    require(head["mapping_sha256"] == spec["head_sha256"] and head["positive_scale95"] == model.positive_scale95 == scale
            and model.representation == "regional_sum" and model.inverse_rms.shape == (3600,)
            and model.weights.shape == (256, k) and model.weights.dtype == np.float64
            and model.classes == capsule.classes,
            "The RFF mapping, output head, classes, or reference TRAIN q95 changed")
    gain = capsule.gain_hz(case, spec["input_settings"]["gain"])
    contrast = spec["input_settings"]["contrast"]
    expected = (1000., .25, 596.4574827747628) if task == "3class" else (1000., 1., 283.06957658674565)
    require((spec["input_settings"]["window_ms"], contrast, gain) == expected,
            "Protected physical gain, contrast, or window changed")
    rows = capsule.samples["test_noisy"]
    for key, selected in (("screen", screen), ("confirm", confirm)):
        for label in range(k):
            group = [rows[index] for index in selected if rows[index]["label"] == label]
            sources = {item["source_id"] for item in group}
            require(len(group) == 30 and len(sources) == 6 and sources <= set(panel["tasks"][task][key+"_sources"])
                    and {(item["source_id"], item["noise_level"]) for item in group}
                    == {(source, noise) for source in sources for noise in panel["noise_levels"]},
                    "Feature row label, source, or five-noise panel coverage differs")
    return dict(task=task, panel=bind(panel_path), indices=indices, screen=screen, confirm=confirm, case=case,
                rows=rows, spec=spec, model=model, gain=gain, contrast=contrast,
                reference_raw=capsule.arrays[case]["test_noisy"][indices],
                endpoints=endpoint_spec["endpoints"],
                identity=dict(protected=IDENTITIES[task], checkpoint_sha256=checkpoint,
                              mapping_sha256=head["mapping_sha256"], head_sha256=head["mapping_sha256"],
                              RFF_basis_sha256=visual_case["mapping_sha256"],
                              RFF_metadata=bind(base_mapping.with_suffix(".json")), head=bind(head_path),
                              capsule=spec["manifest"], positive_scale95=scale, gain_hz=gain,
                              gain_multiplier=spec["input_settings"]["gain"], contrast=contrast,
                              classes=list(model.classes), RFF_seed=model.seed, RFF_gamma=model.gamma))


def archive_reference(inputs):
    task = inputs["task"]
    indices = inputs["indices"]
    wanted = set(indices.tolist())
    with checked(inputs["endpoints"]).open(encoding="utf-8-sig") as stream:
        endpoints = [row for line in stream if (row := json.loads(line))["repeat"] == 0 and row["index"] in wanted]
    require(len(endpoints) == len(wanted) and {row["index"] for row in endpoints} == wanted,
            "Missing or repeated exact archived R0 paths")
    archived = {row["index"]: row for row in endpoints}
    run, pattern = INVENTORY_PATTERNS[task]
    inventory_paths = sorted((WORK / "kaggle_parallel_vision" / run / "artifact_inventory").glob(pattern))
    require(len(inventory_paths) == (1 if task == "3class" else 3), "Missing complete protected R0 inventories")
    inventories, inventory_proofs = {}, []
    for path in inventory_paths:
        item = read(path)
        require(item["backup_complete"] and item["status"] == "backed_up" and item["version_number"] == 1
                and item["ref"] not in inventories, "Original activity artifact backup is incomplete")
        inventories[item["ref"]] = Path(item["local_directory"]).resolve(), {f["name"]: f for f in item["files"]}
        inventory_proofs.append(bind(path))

    batches, batch_proofs, result, mean_errors = {}, [], [], []
    mean_weights = np.diff(TICKS) / (TICKS[-1] - TICKS[0])
    for index in indices.tolist():
        row, stimulus = archived[index], inputs["rows"][index]
        physical = row["physical_native_path"]
        ref, batch, slot, seed = (physical[key] for key in ("ref", "batch", "slot", "seed"))
        require(row["task"] == task and row["split"] == "test_noisy" and row["candidate"] == IDENTITIES[task]
                and row["slot"] == row["expected_slot"] == slot and 0 <= slot < 20
                and row["batch"] == batch and row["native_seed"] == seed == 2026110201
                and physical["version"] == 1 and ref in inventories
                and all(row[key] == stimulus[key] for key in ("source_id", "label", "noise_level")),
                "Protected R0 task, stimulus, slot, seed, or path changed")
        if (ref, batch) not in batches:
            directory, files = inventories[ref]
            suffix = f"/batches/batch_{batch:04d}/activity.npz"
            entries = [f for name, f in files.items() if name.endswith(suffix)]
            require(len(entries) == 1, "Missing exact protected batch activity")
            entry = entries[0]
            path = Path(entry["local_path"]).resolve()
            require(path.is_relative_to(directory) and entry["currently_published"]
                    and entry["backup_status"] in ("verified", "downloaded"),
                    "Protected batch activity is outside its preserved inventory")
            file_ref = {"path": str(path), "sha256": entry["sha256"]}
            require(_io_path(path).stat().st_size == entry["downloaded_bytes"], "Archived batch byte count changed")
            with np.load(checked(file_ref), allow_pickle=False) as archive:
                delivered = archive["input_evidence"]
                require(delivered.dtype == np.float64 and delivered.shape == (20, 30, int(task[0]))
                        and float(archive["gain_hz"]) == inputs["gain"],
                        "Protected batch used another precision, geometry, or gain")
            batches[ref, batch] = delivered * inputs["gain"]
            batch_proofs.append(file_ref)
        rate = batches[ref, batch][slot]
        mean_errors.append(float(np.max(np.abs(mean_weights @ rate - row["input_mean_hz"]))))
        result.append(rate)
    require(max(mean_errors) <= HZ_TOLERANCE, "Archived rate means disagree with protected endpoints")
    return np.stack(result), [archived[i] for i in indices.tolist()], dict(
        endpoints=inputs["endpoints"], inventories=inventory_proofs, activity_batches=batch_proofs,
        max_endpoint_mean_absolute_error_Hz=max(mean_errors), archived_reference_physical_paths=len(result))


def archived_counts(inputs):
    task = inputs["task"]
    path = WORK / f"iterative_human_fit/20261031t201300z/frozen_case_analysis_{task}/verified/comparison.json"
    proof = {"path": str(path), "sha256": VISUAL_CACHE_HASHES[task]}
    checked(proof)
    cache = load_case(path, "trained", "test_noisy", "regional_sum")
    require(cache["provenance"]["checkpoint_sha256"] == inputs["identity"]["checkpoint_sha256"],
            "Archived first-event cache belongs to another SNN")
    indices = inputs["indices"]
    require(all(all(cache["rows"][i][key] == inputs["rows"][i][key]
                    for key in ("source_id", "label", "noise_level")) for i in indices),
            "Protected endpoint and archived visual row ordering differs")
    matrix = cache["matrices"]["times"][(indices[:, None]*30 + np.arange(30)).ravel()]
    require(matrix.shape == (len(indices)*30, 3600) and np.all(matrix.data == np.rint(matrix.data))
            and np.all((matrix.data >= 0) & (matrix.data <= 25)),
            "Malformed archived 5x5 regional first-event counts")
    return matrix.toarray().astype(np.uint16).reshape(len(indices), 30, 400, 9), proof


def rates(raw, gain, contrast):
    if contrast != 1.:
        raw = contrast * raw + (1. - contrast) * raw.mean(axis=-1, keepdims=True)
    hz = raw * gain
    require(hz.dtype == np.float64 and np.isfinite(hz).all() and np.all(hz >= 0)
            and np.all(hz * TICK_SECONDS <= 1.), "Additional Poisson rates exceed the simulator domain")
    return hz


def evaluate(model, counts):
    return model.transform(counts.reshape(len(counts), 30, 400, 3, 3))


def verify_baseline(inputs, reference, original_counts):
    raw = inputs["reference_raw"]
    exact_replay = rates(raw, inputs["gain"], inputs["contrast"])
    np.testing.assert_array_equal(exact_replay, reference, err_msg="Original R0 rate bins changed at the byte level")
    raw_replay = evaluate(inputs["model"], original_counts)
    replay_hz = rates(raw_replay, inputs["gain"], inputs["contrast"])
    error = float(np.max(np.abs(replay_hz - reference)))
    require(error <= HZ_TOLERANCE, "The unchanged Conv3 counts did not regenerate protected native Hz")
    return dict(max_rebuilt_raw_absolute_error=float(np.max(np.abs(raw_replay - raw))),
                max_rebuilt_absolute_error_Hz=error, original_native_Hz_bit_exact=True,
                independent_native_means_agree=True)


def numeric_feature_payload(receipt_path, inputs):
    receipt = read(receipt_path)
    require(receipt["schema"] == "goal47_verified_regional_s1_features_v1" and receipt["status"] == "verified"
            and receipt["panel"]["sha256"] == inputs["panel"]["sha256"] and receipt["task"] == inputs["task"]
            and receipt["exact_original_jpeg_and_regional_counts"] is True
            and receipt["s1_support_and_bin_budgets_preserved"] is True
            and receipt["weights_unchanged"] is True
            and receipt["first_events_only"] is True and receipt["verified_blank_zero"] is True
            and receipt["bin_count"] == 30 and receipt["geometry"] == [400, 3, 3]
            and receipt["human_data_uploaded"] is False and receipt["held_outcomes_read"] is False,
            "Verified regional feature receipt differs from the exact locked task and panel")
    with np.load(checked(receipt["features"]), allow_pickle=False) as archive:
        require(set(archive.files) == COUNT_KEYS, "Unexpected arrays in the extracted sensory package")
        result = {key: archive[key] for key in COUNT_KEYS}
    i = result["index"]
    require(i.dtype == np.int64 and i.ndim == 1 and len(set(i.tolist())) == len(i)
            and set(i.tolist()) == set(inputs["indices"].tolist()), "Extracted feature indices differ from the locked panels")
    order = np.argsort(i)
    for key in ("reference_coarse", "regional_coarse", "blank_reference_coarse", "blank_regional_coarse"):
        a = result[key]
        blank = key.startswith("blank_")
        shape = (30, 400, 9) if blank else (len(i), 30, 400, 9)
        require(a.shape == shape and a.dtype == np.uint16 and np.all(a.sum(axis=-3, dtype=np.int32) <= 25)
                and (not blank or not np.any(a)), f"Invalid first-event regional counts or blank activity: {key}")
        if not blank:
            result[key] = a[order]
    return result, receipt["downstream_Conv3"]


def independent_projection(model, counts, expected):
    """Replay one image with a dense summation of cumulative counts."""
    omega = frequencies(3600, 128, model.seed)
    totals = np.cumsum(counts.reshape(30, 3600), axis=0, dtype=np.float64)
    angle = ((totals * model.inverse_rms) @ omega) * np.sqrt(2. * model.gamma)
    phi = np.concatenate((np.cos(angle) - 1., np.sin(angle)), axis=-1) / np.sqrt(128.)
    direct = np.maximum(phi @ model.weights, 0.)
    np.testing.assert_allclose(expected, direct, atol=1e-12, rtol=0)
    # Removing all later events must leave every earlier bin byte-identical.
    truncated = counts.copy()
    truncated[15:] = 0
    np.testing.assert_array_equal(evaluate(model, truncated[None])[0, :15], expected[:15])
    return float(np.max(np.abs(expected - direct)))


def rate_audit(indices, endpoints, reference, regional, candidate):
    rows = []
    delta = np.abs(candidate - reference)
    for at, (index, endpoint) in enumerate(zip(indices, endpoints, strict=True)):
        latency = endpoint["L_s"]
        if latency is None:
            require(endpoint["choice"] < 0, "Missing decision time for a unique protected decision")
            commit_tick = None
        else:
            exact = latency / TICK_SECONDS + TICKS[0]
            commit_tick = round(exact)
            require(endpoint["choice"] >= 0 and abs(commit_tick - exact) <= 1e-7
                    and TICKS[0] <= commit_tick < 30000, "Protected decision time is not a physical tick")
        until = TICKS[-1] if commit_tick is None else commit_tick
        widths = np.diff(TICKS)
        prefix = np.clip(until - TICKS[:-1], 0, widths)
        changes = np.max(delta[at], axis=1) > HZ_TOLERANCE
        changed_ticks = TICKS[:-1][changes]
        rows.append(dict(index=int(index), physical_native_path=endpoint["physical_native_path"],
                         reference_decision_tick=commit_tick,
                         first_changed_tick=int(changed_ticks[0]) if len(changed_ticks) else None,
                         changed_ticks_in_sensory_window=int(widths @ changes),
                         changed_ticks_before_decision=None if commit_tick is None else int(prefix @ changes),
                         max_candidate_reference_absolute_Hz=float(delta[at].max()),
                         integrated_absolute_difference_Hz_seconds=float(widths @ delta[at].sum(axis=1) * TICK_SECONDS),
                         prefix_absolute_difference_Hz_seconds=float(prefix @ delta[at].sum(axis=1) * TICK_SECONDS),
                         reference_mean_Hz=(widths @ reference[at] / widths.sum()).tolist(),
                         regional_mean_Hz=(widths @ regional[at] / widths.sum()).tolist(),
                         candidate_mean_Hz=(widths @ candidate[at] / widths.sum()).tolist()))
    return rows


def final_count_diagnostic(original, regional):
    reference_totals = original.sum(axis=1, dtype=np.int32)
    regional_totals = regional.sum(axis=1, dtype=np.int32)
    difference = regional_totals - reference_totals
    absolute = np.abs(difference)
    return dict(images_with_changed_final_counts=int(np.any(difference != 0, axis=(1, 2)).sum()),
                total_signed_first_event_difference=int(difference.sum()),
                total_absolute_channel_region_difference=int(absolute.sum()),
                largest_per_image_absolute_channel_region_difference=int(absolute.sum(axis=(1, 2)).max()),
                largest_absolute_channel_region_difference=int(absolute.max()))


def run(task, panel_path, receipt_path, output, preflight):
    inputs = task_inputs(task, panel_path)
    reference, endpoints, archive = archive_reference(inputs)
    original_counts, original_cache = archived_counts(inputs)
    parity = verify_baseline(inputs, reference, original_counts)
    report = dict(schema="goal47_verified_regional_timing_rates_v1", task=task, identity=inputs["identity"],
                  panel=inputs["panel"], original_visual_cache=original_cache, original_native=archive, parity=parity,
                  converter=bind(__file__), count_precision="uint16", rate_precision="float64", rate_unit="Hz",
                  window_ticks=TICKS.tolist(), tick_ms=.1, physical_rate_mix=MIX,
                  raw_human_records_included=False, human_response_targets_included=False,
                  human_outcomes_read=False, per_image_normalization=False, mapping_refit=False)
    if preflight:
        report.update(status="archived_reference_rate_preflight_passed")
        save_json(output / f"rate_reference_preflight_{task}.json", report)
        return report

    data, downstream = numeric_feature_payload(receipt_path, inputs)
    np.testing.assert_array_equal(data["reference_coarse"], original_counts,
                                  err_msg="Extracted reference first-event counts disagree with the protected cache")
    regional_raw = evaluate(inputs["model"], data["regional_coarse"])
    audit_index = int(np.argmax(np.abs(regional_raw - inputs["reference_raw"]).max(axis=(1, 2))))
    direct_error = independent_projection(inputs["model"], data["regional_coarse"][audit_index], regional_raw[audit_index])
    regional = rates(regional_raw, inputs["gain"], inputs["contrast"])
    candidate = .5 * reference + .5 * regional
    require(np.isfinite(candidate).all() and np.all(candidate >= 0.) and np.all(candidate*TICK_SECONDS <= 1.),
            "The fixed timing mixture violates the physical rate domain")
    blank_reference = rates(evaluate(inputs["model"], data["blank_reference_coarse"][None]),
                            inputs["gain"], inputs["contrast"])[0]
    blank_regional = rates(evaluate(inputs["model"], data["blank_regional_coarse"][None]),
                           inputs["gain"], inputs["contrast"])[0]
    blank_candidate = .5 * blank_reference + .5 * blank_regional
    require(not np.any(blank_reference) and not np.any(blank_regional) and not np.any(blank_candidate),
            "Blank input must produce exactly zero additional sensory Hz")
    clock = construct_schedule(candidate[:1], 1., offset_ms=1050.)
    expected = np.repeat(candidate[:1].transpose(1, 0, 2), np.diff(TICKS), axis=0)
    np.testing.assert_array_equal(clock[TICKS[0]:TICKS[-1]], expected)
    require(not np.any(clock[:TICKS[0]]) and not np.any(clock[TICKS[-1]:]), "Changed physical sensory window")
    rows = rate_audit(inputs["indices"], endpoints, reference, regional, candidate)
    screen = set(inputs["screen"])
    summary = {}
    for panel, subset in (("screen", screen), ("confirm", set(inputs["confirm"]))):
        local = [row for row in rows if row["index"] in subset]
        summary[panel] = dict(images=len(local),
                              changed=sum(row["changed_ticks_in_sensory_window"] > 0 for row in local),
                              unique_original_decisions=sum(row["reference_decision_tick"] is not None for row in local),
                              changed_before_original_decision=sum((row["changed_ticks_before_decision"] or 0) > 0 for row in local))
    eligible = summary["screen"]["changed_before_original_decision"] > 0
    arrays = dict(index=inputs["indices"], tick_edges=TICKS, reference_raw=inputs["reference_raw"],
                  reference_hz=reference, regional_hz=regional, candidate_hz=candidate,
                  blank_reference_hz=blank_reference, blank_candidate_hz=blank_candidate)
    path = output / f"rates_{task}.npz"
    with _io_path(path).open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    with np.load(_io_path(path), allow_pickle=False) as saved:
        require(set(saved.files) == set(arrays), "Written rate package schema changed")
        for name, expected in arrays.items():
            np.testing.assert_array_equal(saved[name], expected)
    report.update(status="rate_package_verified" if eligible else "ineligible_no_predecision_rate_change",
                  rates=bind(path), features_receipt=bind(receipt_path),
                  independent_projection_max_error=direct_error, zero_blank_rate_verified=True,
                  independent_projection_index=int(inputs["indices"][audit_index]),
                  extraction_downstream_Conv3=downstream,
                  final_Conv3_first_event_counts=final_count_diagnostic(original_counts, data["regional_coarse"]),
                  fixed_clock_verified=True,
                  serialized_rates_verified=True,
                  screen_count=len(inputs["screen"]), confirm_count=len(inputs["confirm"]),
                  screen_indices=inputs["screen"], confirm_indices=inputs["confirm"],
                  maximum_candidate_rate_hz=float(candidate.max()), timing_change_summary=summary,
                  per_image_timing=rows)
    save_json(output / f"rates_{task}.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=tuple(IDENTITIES), required=True)
    parser.add_argument("--panel", type=Path, default=OUT / "panel_01.json")
    parser.add_argument("--features-receipt", type=Path)
    parser.add_argument("--output-directory", type=Path, default=OUT)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    receipt = args.features_receipt or OUT / f"features_{args.task}.json"
    result = run(args.task, args.panel, receipt, args.output_directory.resolve(), args.preflight)
    print(json.dumps({key: result[key] for key in ("status", "task", "parity")}), flush=True)
