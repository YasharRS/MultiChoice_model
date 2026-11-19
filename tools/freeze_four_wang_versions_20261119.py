"""Freeze existing reproduction conditions. No simulation, fitting, or network calls."""
import ast
import base64
import csv
import hashlib
import io
import json
import re
import subprocess
import zipfile
import zlib
from pathlib import Path

B = Path(r"C:\Users\YRS\Documents\ChatGPT\Multi alternative decision making project")
OLD = Path(r"C:\Users\YRS\Documents\ChatGPT\Multi Alternative Decision-Making")
R = Path(__file__).resolve().parents[1]
O = B / "output/filtered_wang_fit_20261118_01"
D = R / "research/reproduction/four_wang_versions_20261119"
OBJECTS = {}
COPIES = {}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save(relative, data, origin=None):
    assert not re.search(rb"KGAT_[A-Za-z0-9]{16,}|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----", data), relative
    path = D / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            # Only regenerate unpublished metadata produced during this construction.
            allowed = {"common_conditions.json", "byte_exact_copies.json", "manifest.json"}
            tracked = subprocess.run(["git", "ls-files", "--error-unmatch", str(path)], cwd=R,
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
            assert relative in allowed and not origin and not tracked, "Frozen bundle file changed: " + relative
            path.write_bytes(data)
    else:
        path.write_bytes(data)
    pin = {"bundle_path": relative, "sha256": sha(data), "bytes": len(data)}
    if origin:
        COPIES[relative] = dict(pin, original_path=str(origin))
    return pin


def save_json(relative, value):
    return save(relative, (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8"))


def copy_pin(pin, relative):
    source = Path(pin["path"])
    data = source.read_bytes()
    if pin.get("sha256"):
        assert sha(data) == pin["sha256"], source
    return save(relative, data, source)


def notebook_literals(data):
    result = {}
    nb = json.loads(data)
    assert all(not c.get("outputs") for c in nb["cells"])
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = cell["source"]
        tree = ast.parse("".join(source) if isinstance(source, list) else source)
        for node in tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                try:
                    result[node.targets[0].id] = ast.literal_eval(node.value)
                except (ValueError, TypeError):
                    pass
    return result


def safe_name(name):
    assert "\\" not in name and not name.startswith("/") and ".." not in Path(name).parts, name


def capsule_sources(pin, task):
    data = Path(pin["path"]).read_bytes()
    assert sha(data) == pin["sha256"]
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        names = z.namelist()
        manifest = json.loads(z.read("hosted_manifest.json"))
        assert len(names) == len(set(names))
        assert set(names) == set(manifest["files"]) | {"hosted_manifest.json"}
        sources = {}
        configs = {}
        member_pins = {}
        for name, expected in manifest["files"].items():
            safe_name(name)
            payload = z.read(name)
            assert sha(payload) == expected, name
            member_pins[name] = {"sha256": expected, "bytes": len(payload)}
            if name.endswith(".py"):
                sources[name] = payload
            elif name.endswith(".json"):
                # Original capsules declare aggregate-only targets; no human trial table.
                configs[name] = save(f"shared/{task}/base_configs/{expected[:12]}_{Path(name).name}", payload)
        manifest_pin = save(f"shared/{task}/hosted_manifest.json", z.read("hosted_manifest.json"))
    return sources, configs, member_pins, manifest_pin


def main():
    access = read(O / "version_access_01/access.json")
    shared = access["shared_assets"]
    capsules = {}
    for task, name in [("3class", "t11_original_input_capsule"), ("4class", "W0_original_input_capsule")]:
        p = dict(shared[name])
        if not p.get("sha256"):
            p["sha256"] = sha(Path(p["path"]).read_bytes())
        capsules[task] = (p, *capsule_sources(p, task))
    versions = []
    for item in access["versions"]:
        key = item["key"]
        bank = read(item["bank"]["path"])
        candidate = bank["records"][item["selected_record_index"]]
        task = candidate["task"]
        deployment = read(item["deployment"]["path"])
        nb_data = Path(item["runner_notebook"]["path"]).read_bytes()
        assert sha(nb_data) == item["runner_notebook"]["sha256"]
        literals = notebook_literals(nb_data)
        capsule, sources, base_configs, member_pins, base_manifest = capsules[task]
        assert literals["PAYLOAD_SHA256"] == capsule["sha256"]
        effective = dict(sources)
        overlays = {}
        for name, encoded in literals["OVERLAY"].items():
            safe_name(name)
            payload = zlib.decompress(base64.b64decode(encoded, validate=True))
            expected = literals["OVERLAY_SHA256"][name]
            assert sha(payload) == expected
            if name.endswith(".py"):
                effective[name] = payload
            else:
                overlays[name] = save(f"versions/{key}/overlay/{expected[:12]}_{Path(name).name}", payload)
        identity = {"base_sha256": capsule["sha256"], "overlay_sha256": literals["OVERLAY_SHA256"]}
        assert sha(json.dumps(identity, sort_keys=True, allow_nan=False).encode()) == literals["PACKAGE_SHA256"]
        assert literals["PACKAGE_SHA256"] == deployment["package_sha256"]
        source_map = {}
        for name, payload in effective.items():
            h = sha(payload)
            assert not re.search(rb"KGAT_[A-Za-z0-9]{16,}", payload)
            OBJECTS[h] = payload
            source_map[name] = h
        notebook_pin = save(f"versions/{key}/fit.ipynb", nb_data, item["runner_notebook"]["path"])
        plan = copy_pin(deployment["plan"], f"versions/{key}/paired_plan.json")
        dep = copy_pin(item["deployment"], f"versions/{key}/deployment.json")
        req = save_json(f"versions/{key}/request.json", deployment["request"])
        params = save_json(f"versions/{key}/parameters.json", {
            "task": task, "method": item["method"], "selected_record_index": item["selected_record_index"],
            "selected_record_id": candidate.get("id"), "physical_trial_identity": candidate["physical_trial_identity"],
            "intrinsic_parameters": candidate["intrinsic_parameters"], "class_gain_spec": candidate["class_gain_spec"],
            "repeat_ids": candidate["repeat_ids"], "source_identity": bank["source_identity"],
            "geometry_sha256": candidate.get("geometry_sha256", bank["source_identity"]["geometry_sha256"]),
            "protocol_sha256": candidate.get("protocol_sha256", bank["source_identity"]["protocol_sha256"]),
            "raw_circuit_choices": True, "choice_decoder_fitted": False, "accepted_final_fit": False,
        })
        literal_pin = save_json(f"versions/{key}/runner_literals.json", {
            k: v for k, v in literals.items() if k not in {"OVERLAY"}
        })
        # Copy recorded proofs, not a fresh assertion about the current machine.
        inventory = read(item["inventory"]["path"])
        proof_pins = []
        wanted = ("cuda_toolchain_probe.json", "gpu_environment.json", "native_protocol.json")
        for f in inventory["files"]:
            if any(f["name"].endswith(n) for n in wanted):
                proof_pins.append(copy_pin({"path": f["local_path"], "sha256": f["sha256"]},
                    f"versions/{key}/proofs/{f['sha256'][:12]}_{Path(f['name']).name}"))
        extra_inputs = []
        for name, pin in overlays.items():
            if Path(name).name != "import_native_cache.json":
                continue
            cache = read(D / pin["bundle_path"])
            for parent in cache["parents"]:
                entries = []
                for f in parent["files"]:
                    matches = [p for p in inventory["files"] if p["name"].endswith(f["name"])
                               and p["sha256"] == f["sha256"] and Path(p["local_path"]).is_file()]
                    assert matches, (key, f["name"])
                    p = matches[0]
                    assert Path(p["local_path"]).stat().st_size == f["bytes"]
                    entries.append({"logical_name": f["name"], "sha256": f["sha256"], "bytes": f["bytes"],
                                    "original_path": p["local_path"], "archived_in_Git": False})
                mapping = save_json(f"versions/{key}/parent_cache_paths.json", {"ref": parent["ref"],
                    "version": parent["version"], "files": entries, "remote_availability_refreshed": False})
                extra_inputs.append({"kind": "required_imported_native_cache", "parent_ref": parent["ref"],
                    "parent_version": parent["version"], "mount_path": f"/kaggle/input/notebooks/{parent['ref']}/wang_fit",
                    "files": len(entries), "bytes": sum(p["bytes"] for p in entries), "local_path_map": mapping,
                    "silently_omitting_cache_changes_execution_identity": True})
        versions.append({
            "key": key, "label": item["label"], "task": task, "parameters": params,
            "notebook": notebook_pin, "deployment": dep, "request": req, "plan": plan,
            "runner_literals": literal_pin, "package_sha256": deployment["package_sha256"],
            "capsule_sha256": capsule["sha256"], "source_paths": source_map,
            "base_config_paths": base_configs, "overlay_non_python": overlays,
            "base_manifest": base_manifest, "base_member_pins": member_pins,
            "environment_proofs": proof_pins,
            "additional_external_inputs": extra_inputs,
            "original_bank": item["bank"], "original_endpoints": item["endpoints"],
            "original_inventory": item["inventory"], "historical_private_dataset": deployment["dataset"],
            "original_native_files_present": item["present_listed_files"],
        })
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for h, payload in sorted(OBJECTS.items()):
            info = zipfile.ZipInfo(f"objects/{h}.py", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            z.writestr(info, payload, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    code_zip = save("frozen_source_objects.zip", stream.getvalue())
    included_assets = {}
    for name in ["K3_base_connector", "W0_base_connector", "K3_half_connector", "K3_RFF_basis", "W0_RFF_basis"]:
        p = shared[name]
        included_assets[name] = copy_pin(p, f"weights/{name}{Path(p['path']).suffix}")
    extra_configs = {
        "K3_working_reference": O / "K3_exploratory_working_reference_01/working_reference.json",
        "W0_connector_lock": O / "W0_intrinsic_head_lock_01/bridge_lock.json",
        "K3_half_manifest": O / "shared_K3_rank_one_half_preparation_01/inputs/export_manifest.json",
        "K3_confidence_maps": O / "interim_R3_confidence_01/3class_maps.json",
        "W0_confidence_maps": O / "interim_R3_confidence_01/4class_maps.json",
        "behavioral_protocol": R / "research/behavioral_DT3_C1_20261118/protocol.json",
        "last_registered_goal": R / "research/FILTERED_NATIVE_WANG_GOAL_20261118.json",
        "input_scaling_replay_proof": O / "shared_connector_feature_replay_01.json",
    }
    for task in ("3class", "4class"):
        extra_configs[f"{task}_RFF_metadata"] = OLD / f"work/kaggle_parallel_vision/20261031t201300z-current-r10-20261101t213001z/{task}_portable/evidence_inputs/mapping.json"
    frozen_configs = {k: copy_pin({"path": str(v)}, f"shared/{k}.json") for k, v in extra_configs.items()}
    target_summaries = {}
    for task, expected_mask in [("3class", 418), ("4class", 558)]:
        target = read(O / task / "target.json")
        allowed = ["schema", "scope", "task", "classes", "noise_levels", "observations", "participants",
                   "rows_per_image_range", "formula", "margins", "target_sha256", "input_pins", "endpoint_valid_counts"]
        summary = {k: target[k] for k in allowed if k in target}
        csv_path = B / f"output/behavioral_DT3_C1_20261118_01/data/behavioral_{task}_DT3_C1.csv"
        with csv_path.open(encoding="utf-8-sig", newline="") as f:
            c_mask = sorted({r["stimulus_id"] for r in csv.DictReader(f) if r["valid_C"].lower() in {"true", "1"}})
        assert len(c_mask) == expected_mask, (task, len(c_mask))
        summary.update({"contains_individual_or_image_level_human_outcomes": False,
                        "C1_valid_stimulus_ids": c_mask, "confidence_outside_cost": True})
        target_summaries[task] = save_json(f"shared/{task}/target_public_summary.json", summary)
    external = {}
    for key, pin in shared.items():
        if key in included_assets or key in {"K3_confidence_maps", "W0_confidence_maps", "K3_fitting_target", "W0_fitting_target"}:
            continue
        if key.startswith("supplied_figures") or key in {"error_comparison", "latest_figures_report"}:
            continue
        p = Path(pin["path"])
        if not p.is_file():
            raise FileNotFoundError(p)
        external[key] = {"original_path": str(p), "bytes": p.stat().st_size,
                         "sha256": pin.get("sha256") or sha(p.read_bytes()),
                         "archived_in_Git": False}
    for task in ["3class", "4class"]:
        p = O / task / "target.json"
        external[f"{task}_private_fitting_target"] = {"original_path": str(p), "bytes": p.stat().st_size,
            "sha256": sha(p.read_bytes()), "archived_in_Git": False, "contains_image_level_human_outcomes": True}
    common = {
        "numerics": {"dt_ms": 0.1, "integration_duration_ms": 3000, "method": "Euler", "dtype": "float64",
            "recurrent_delay_ms": 0.5, "sensory_delay_ms": 0.0, "E_refractory_ms": 2.0,
            "I_refractory_ms": 1.0, "voltage_integrates_during_refractory": True},
        "sensory_protocol": {"onset_ms": 50, "offset_ms": 550, "duration_ms": 500,
            "bins": 30, "rate_dose": "preserve_expected_events", "image_evidence_tick_compensation": True,
            "controls_keep_declared_Hz": True, "per_image_or_noise_normalization": False},
        "configuration_precedence": "Frozen native_protocol overrides legacy capsule base_job fields (20Hz, dwell50ms, 1050ms). Actual execution is >25Hz, no dwell, sensory50-550ms.",
        "input_scaling": {
            "3class": {"global_gain": 16.0, "contrast": 0.25, "gain_hz": 596.4574827747628,
                       "human_head_static_q95": 1.0730018794008156},
            "4class": {"global_gain": 8.0, "contrast": 1.0, "gain_hz": 283.06957658674565,
                       "visual_head_static_q95": 1.1304641207245285},
            "stage_order": "Frozen image evidence is already after ReLU and frozen contrast. Apply registered shared class gains once, then gainHz and per-bin event-preserving tick compensation. Do not repeat ReLU/contrast normalization.",
            "latest_K3_working_class_scaling_already_applied": False,
            "latest_K3_future_DATA_scaling_application_count_required": 1,
            "distinct_RFF_visual_base_positive_scale95": "Preserved in mapping metadata; not interchangeable with selected-head static_q95."},
        "decision": {"rule": "first_strict_threshold_crossing", "threshold_hz": 25,
            "rate_window_ms": 50, "causal_rate_window": True, "dwell_ms": 0,
            "ties_and_timeouts_remain_accuracy_errors": True},
        "geometry": {
            "3class": {"N": 3000, "NE": 2400, "NI": 600, "selective_pool_size_each": 360, "NS": 1320},
            "4class": {"N": 4000, "NE": 3200, "NI": 800, "selective_pool_size_each": 480, "NS": 1280}},
        "DT": {"slope": 1.0, "offset_s": {"3class": 0.59814051609296, "4class": 0.40484409904298024},
            "offset_frozen_on_reference": True},
        "confidence": {"raw_predictor": "winner_rate_minus_strongest_rival_at_decision",
            "primary_family": "sigmoid", "secondary_family": "histogram", "reference_only_frozen_maps": True,
            "sigmoid_formula": "100 * sigmoid(intercept + slope * log1p(gap_hz))",
            "histogram_formula": "clamped linear interpolation using frozen x/y knots",
            "aggregation_order": "map each available unique-decision path, then average",
            "refitted_for_these_comparisons": False, "outside_cost_and_choice_selection": True},
        "cost": {"formula": "max(MAE_accuracy/m_accuracy, MAE_mean_DT/m_DT)",
            "cell_weight": "equal class x noise", "confidence_in_cost": False, "RT_in_cost": False,
            "last_registered_acceptance": "both normalized errors <= 1, R10 for one locked identity, choice/bias/tie/timeout noninferiority",
            "app_goal_cleared": True},
        "environment_recorded": {"Python": "3.13.16", "Brian2": "2.10.1", "Brian2CUDA": "1.0b1",
            "CUDA": "12.8.93", "g++": "13.3.0", "GPU": "Tesla T4 x2", "driver": "580.178.04",
            "BoTorch": "0.18.1", "GPyTorch": "1.15.2", "linear_operator": "0.6.1"},
        "seed_warning": "Keep full paired plan and circuit slots. W0 repeat slots share masterseed2026110201; they are not ten independent masterseeds.",
        "model_training": "Same frozen SNN checkpoints across each task's two versions; no Conv3 retraining in these four comparisons. K3j2 composite head identity is not a full rank-one experiment.",
    }
    conditions = save_json("common_conditions.json", common)
    provenance = save_json("byte_exact_copies.json", COPIES)
    manifest = {
        "schema": "frozen_four_wang_versions_reproduction_v1", "created_date": "2026-11-19",
        "repository_base_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=R).decode().strip(),
        "versions": versions, "common_conditions": conditions, "frozen_source_archive": code_zip,
        "unique_source_payloads": len(OBJECTS), "unique_source_uncompressed_bytes": sum(map(len, OBJECTS.values())),
        "included_weights_and_bases": included_assets, "frozen_shared_configs": frozen_configs,
        "public_target_summaries": target_summaries, "external_assets": external, "byte_exact_copies": provenance,
        "limitations": {"Git_clone_alone_is_complete": False, "native_GPU_replay_performed_during_freeze": False,
            "clean_machine_reproduction_tested": False, "full_SNN_training_repeated": False,
            "private_Kaggle_availability_refreshed": False, "new_model_runs": 0,
            "raw_human_rows_committed": False, "new_Goal_created": False,
            "notebooks_are_historical_registered_trials_not_open_ended_optimizers": True},
    }
    save_json("manifest.json", manifest)
    print(json.dumps({"directory": str(D), "source_objects": len(OBJECTS), "compressed_code_bytes": code_zip["bytes"],
                      "versions": [v["key"] for v in versions], "private_human_rows_written": False}))


if __name__ == "__main__":
    main()
