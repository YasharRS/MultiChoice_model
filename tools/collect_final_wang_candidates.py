"""Verify an exact private Wang candidate and collect its unmodified native choices."""

from argparse import ArgumentParser
from hashlib import file_digest, sha256
import json
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from time import monotonic, process_time
from zipfile import ZipFile

import numpy as np

from behavioral.research import final_wang_native as engine
from behavioral.research.control_eligibility import preferred_response
from decision.config import WangConfig
from tools import collect_goal38_descriptive_native as original
from tools.build_final_wang_candidates import ARCHIVE_DIR, FLAGS, ROOT, SCHEMA, WORKER, render_worker
from tools.build_goal38_descriptive_native import checked
from tools.collect_goal37_k4_constrained_native import embedded_job, safe_member
from tools.collect_goal37_temporal_contrast import OUTPUT, endpoint_rows
from tools.collect_joint_conv3_wang_native import frozen_checkpoint, replay_verifiers
from tools.column_joint_source import verify_notebook_job
from tools.kaggle_parallel_vision import prepare_job, state_lock, write_json
from tools.protected_kinetic_api import bind, read, sha
from tools.score_goal38_descriptive_native import endpoints
from tools.verify_private_gpu_submission import verify_pinned_worker
from tools.windows_artifact_inventory import WindowsArtifactInventory


BANK_SCHEMA = "final_wang_candidate_native_bank_v1"
SOURCE_SCHEMA = "final_wang_native_source_v1"
TERMINAL = {"COMPLETE", "ERROR", "FAILED", "CANCELLED", "CANCEL_ACKNOWLEDGED"}
require = engine.require


def prepare_proof(path):
    prep = read(path)
    manifest_path = checked(prep["jobs_manifest"])
    manifest = read(manifest_path)
    job, = manifest["jobs"]
    receipt = prep["jobs"][job["job"]]
    require(prep["schema"] == SCHEMA and prep["status"] == "prepared_not_submitted" and prep["raw_human_upload"] is False
            and set(prep["jobs"]) == {job["job"]} and prep["run_id"] == job["run_id"] == manifest["run_id"]
            and manifest["stage"] == job["stage"] == engine.DATA and job["native_execution"] == engine.BACKEND
            and job["expected_version_number"] == 1 and job["new_native_image_paths"] == engine.PROTECTED[job["task"]]["images"]
            and receipt["request_id"] == job["request_id"] == job["native_plan"]["request_id"],
            "Exact immutable prepared native job required")
    engine.dispatch(job["native_plan"])
    for key in ("input_review", "protected_plan", "reference_endpoints", "pinned_parent_proof", "source_bundle", "cold_proof", "kernel"):
        checked(receipt[key])
    require(receipt["source_bundle"] == dict(path=job["bundle_path"], sha256=job["bundle_sha256"])
            and "FINAL_WANG_PAIRED_RATE_PREFLIGHT_OK" in checked(receipt["cold_proof"]).read_text(encoding="utf-8"),
            "The cold preflight does not bind this private source")
    kernel, _, fingerprint = prepare_job(job)
    verify_notebook_job(Path(job["directory"]) / kernel["code_file"], job)
    return prep, job, receipt, manifest_path, fingerprint


def terminal_auth(preparation, prep, job, manifest, fingerprint, terminal, server):
    work = Path(prep["state"]["path"]).resolve().parent
    controller_path = work / "final_wang_controller.json"
    require(terminal == work/"terminal_deployment_01.json" and server == work/"server_submission_validation_01.json",
            "Use the exact run-local terminal and official server receipts")
    state, official, controller = read(terminal), read(server), read(controller_path)
    saved = state["jobs"][job["job"]]
    proof, = official["jobs"]
    source = job["bundle_input"]
    access = saved["preflight"]["datasets"][source["ref"].split("/")[-1]]
    inventory_path = work / "artifact_inventory" / f"{job['job']}.json"
    expected = "native_artifacts_preserved" if saved["status"] == "COMPLETE" else "technical_failure_preserved"
    require(saved["status"] in TERMINAL and state["run_id"] == job["run_id"] and set(state["jobs"]) == {job["job"]}
            and Path(state["jobs_manifest"]).resolve() == manifest and controller["schema"] == "t11_confidence_r10_controller_v1"
            and controller["status"] == expected and controller["exact_status"] == saved["status"]
            and controller["preparation"] == bind(preparation) and controller["jobs_manifest"] == prep["jobs_manifest"]
            and controller["terminal"] == bind(terminal) and controller["official_server_audit"] == bind(server)
            and controller["inventory"] == bind(inventory_path) and all(a["status"] == "terminal" for a in controller["attempts"])
            and official["schema"] == "official_private_GPU_exact_submission_review_v1" and official["status"] == "verified"
            and official["jobs_manifest_sha256"] == prep["jobs_manifest"]["sha256"]
            and proof["ref"] == saved["ref"] == controller["ref"] == job["kernel_slug"]
            and proof["version"] == saved["version_number"] == controller["version"] == 1
            and proof["is_private"] is True and proof["enable_gpu"] is True and proof["requested_machine"] == "NvidiaTeslaT4"
            and proof["source_fingerprint"] == saved["source_fingerprint"] == fingerprint
            and saved["preflight"]["ok"] is True and access["is_private"] is True and access["access"] == "ok"
            and source["version"] == access["version"] == 1 and source["is_private"] is True
            and source["sha256"] == job["bundle_sha256"] and source["ref"].split("/")[0] == job["account"],
            "Exact terminal job, source, GPU, privacy or account provenance differs")
    inv = WindowsArtifactInventory(inventory_path, job, saved, work)
    require(inv.value["backup_complete"] is True and inv.value["session_status"] == saved["status"]
            and not inv.unavailable and not inv.value.get("listing_stale"), "The full terminal artifact inventory must be preserved")
    return work, saved, proof, inv, bind(controller_path)


def sources(receipt, job, inv, temp):
    prefix = "wang_code/" + job["bundle_sha256"][:16] + "/"
    with ZipFile(checked(receipt["source_bundle"])) as archive:
        encoded = archive.read("source_manifest.json")
        spec = json.loads(encoded)
        members = spec["files"]
        require(len(archive.namelist()) == len(set(archive.namelist())) and set(archive.namelist()) == set(members) | {"source_manifest.json"}
                and spec["schema"] == SOURCE_SCHEMA and all(spec[k] is False for k in FLAGS)
                and sha256(encoded).hexdigest() == job["source_manifest_sha256"]
                and inv.get(prefix+"source_manifest.json").read_bytes() == encoded
                and sha256(render_worker()).hexdigest() == members[WORKER]
                and job["descriptive_evidence"]["manifest_sha256"] == members[f"{ARCHIVE_DIR}/manifest.json"],
                "The independently rendered worker and published private source differ")
        extract = (ARCHIVE_DIR + "/", "validation_evidence/protected_kinetics/", "protected_descriptive_anchor/")
        for name, digest in members.items():
            member = safe_member(name)
            with archive.open(name) as stream:
                require(file_digest(stream, "sha256").hexdigest() == digest and sha(inv.get(prefix+name)) == digest,
                        "Published code or source member hash differs: " + name)
            if name.startswith(extract):
                dest = temp.joinpath(*member.parts)
                dest.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(name) as stream, dest.open("xb") as target:
                    copyfileobj(stream, target)
        index_member = job["synaptic_CPU_reference"]["relative_directory"] + "/index.json"
        fixture = json.loads(archive.read(index_member))
        hashes = fixture["source_hashes"]
        fixture_sources = {"decision/"+name for name in hashes}
        require(members[index_member] == job["CPU_portable_index_sha256"]
                and all(members["decision/"+name] == digest for name, digest in hashes.items()),
                "The compiled graph source differs from its original fixture")
        equivalent = {}
        for name in sorted(set(original.REPLAY_FILES) | fixture_sources | {"behavioral/research/final_wang_native.py"}):
            local = ROOT / name
            if sha(local) == members[name]:
                continue
            historical = ROOT.parent / "Multichoice_model" / name
            require(name != "behavioral/research/final_wang_native.py" and historical.is_file()
                    and sha(historical) == members[name]
                    and local.read_bytes().replace(b"\r\n", b"\n") == archive.read(name).replace(b"\r\n", b"\n"),
                    "Independent verification code differs beyond checkout newlines: " + name)
            equivalent[name] = dict(exact_historical_source=bind(historical), local_source=bind(local))
    return dict(bundle=receipt["source_bundle"], manifest_sha256=job["source_manifest_sha256"],
                generated_worker_sha256=members[WORKER], published_source_files_rehashed=len(members),
                exact_CPU_fixture_source_hashes=hashes, python_checkout_newline_equivalence=equivalent)


def protected_reference(job, receipt, capsule):
    task, plan = job["task"], job["native_plan"]
    review = read(checked(receipt["input_review"]))
    require(review["status"] == "verified_offline" and review["task"] == task and review["plan"] == receipt["protected_plan"]
            and review["endpoints"] == receipt["reference_endpoints"] and review["exact_protected_readout_replayed"] is True,
            "Protected R0 preflight differs")
    archived_plan = read(checked(receipt["protected_plan"]))
    require(plan["batches"][2:4] == archived_plan["batches"][2:4], "The original technical replay changed")
    archived = {(row["protected_ref"], row["protected_batch"]): row for row in review["actual_old_raw_groups"]}
    rows = endpoints(receipt["reference_endpoints"], task, set(range(job["new_native_image_paths"])))
    validated = set()
    mean_weights = np.diff(engine.STEPS) / (engine.STEPS[-1] - engine.STEPS[0])
    require(len(archived) == len(plan["batches"]) - 4 == len(archived_plan["batches"]) - 4,
            "Missing protected physical groups")
    for batch, archive_batch in zip(plan["batches"][4:], archived_plan["batches"][4:], strict=True):
        ref, old_index = batch["protected_ref"], batch["protected_batch"]
        group = archived[ref, old_index]
        require(all(batch[key] == archive_batch[key] for key in ("items", "protected_ref", "protected_batch", "protected_version"))
                and batch["protected_version"] == group["protected_version"] == 1
                and sorted(item["index"] for item in batch["items"]) == group["indices"],
                "Candidate image or slot order diverges from the protected R0 schedule")
        raw = engine.load_archive(checked(group["activity"]))
        _, decoded = original.decode(raw, job["n_choices"], job["decision_readout"])
        require(float(raw["gain_hz"]) == capsule.gain, "Protected physical gain differs")
        for slot, item in enumerate(batch["items"]):
            i = item["index"]
            row = rows[i]
            latency, gap = decoded["neural_latency_ms"][slot], decoded["confidence_rate_gap_hz"][slot]
            require(i not in validated and row["physical_native_path"] == dict(ref=ref, version=1, batch=old_index, slot=slot, seed=engine.SEED)
                    and all(row[k] == item[k] for k in ("index", "source_id", "label", "noise_level", "split", "repeat", "expected_slot"))
                    and row["native_seed"] == engine.SEED and row["slot"] == slot and row["batch"] == old_index
                    and row["setting"]["mapping_sha256"] == batch["setting"]["mapping_sha256"]
                    and row["choice"] == int(decoded["choice"][slot]) and row["tie"] == bool(decoded["tie"][slot])
                    and row["timeout"] == bool(decoded["timeout"][slot])
                    and row["L_s"] == (float(latency)/1000. if np.isfinite(latency) else None)
                    and row["gap_hz"] == (float(gap) if np.isfinite(gap) else None)
                    and np.array_equal(raw["input_evidence"][slot], capsule.evidence[i]),
                    "Protected native trajectory, physical input, or source ordering changed")
            np.testing.assert_allclose(mean_weights @ (capsule.evidence[i]*capsule.gain), row["input_mean_hz"], rtol=0, atol=1e-9)
            validated.add(i)
    require(validated == rows.keys(), "Full archived reference R0 verification is required")
    return rows


def scoring_row(row, baseline, task):
    for key in ("index", "repeat", "native_seed", "slot", "source_id", "noise_level", "label"):
        require(row[key] == baseline[key], "The candidate cannot be paired with the original reference")
    names = ("gain", "contrast", "window_ms", "mapping_sha256")
    old, new = baseline["setting"], row["setting"]
    required_case = "source_0" if task == "3class" else "causal-kernel"
    require(all(old[key] == new[key] for key in names) and old["evidence_case"] == required_case
            and new["evidence_case"] == engine.CASE, "Frozen reference and portable alias do not agree")
    return dict(row, setting=dict(new, evidence_case=required_case),
                input_mean_hz=baseline["input_mean_hz"], paired_baseline_native_path=baseline["physical_native_path"])


def completed(inv, job, receipt, temp, source_proof):
    cfg = WangConfig(job["n_choices"], batch_size=20, seed=engine.SEED, stim_on_ms=50., stim_off_ms=1050.)
    report = inv.json(OUTPUT+"report.json")
    published = {name[len(OUTPUT):] for name in inv.verified if name.startswith(OUTPUT)} - {"report.json"}
    plan = job["native_plan"]
    require(report["schema"] == engine.WORKER_SCHEMA and report["status"] == "complete" and report["job"] == embedded_job(job)
            and report["config"] == cfg.to_dict() and report["worker_exit_code"] == 0
            and report["native_execution"] == engine.BACKEND and report["circuit_variant"] == engine.CIRCUIT_VARIANT
            and report["physical_parameters"] == engine.incumbent(job["task"]).to_dict()
            and report["cpu_fallback"] is False and report["gpu_preflight"]["status"] == "passed"
            and len(report["gpu_preflight"]["gpu"].strip().splitlines()) >= 2 and report["frozen_sensory_schedule"] is True
            and report["human_data_uploaded"] is False and report["human_fitting"] is False and report["recurrent_fitting"] is True
            and set(report["artifacts"]) == published, "Exact terminal physical worker or artifact listing differs")
    for name, spec in report["artifacts"].items():
        inv.bound(OUTPUT+str(safe_member(name)), spec)
    engine.preflight_job(job, temp)
    capsule = engine.load_capsule(job, temp)
    verify_batch, parallel = replay_verifiers(source_proof, engine)
    result, workers, parallel_proof = parallel(inv, job, cfg, capsule, temp, report)
    baseline = protected_reference(job, receipt, capsule)
    controls, candidates = {}, {}
    for entry in result["batches"]:
        index = entry["index"]
        batch = plan["batches"][index]
        slots, decoded, _, _, _ = verify_batch(inv, OUTPUT+f"batches/batch_{index:04d}/", job, batch, cfg, capsule, temp)
        if index == 0:
            controls["background_crossings"] = int(np.count_nonzero(~decoded["timeout"]))
        elif index == 1:
            controls["preferred"] = preferred_response(batch["items"], decoded["choice"], cfg.n_choices)
            equal = [slot for slot, item in enumerate(batch["items"]) if item["control"] == "equal"]
            controls["equal"] = dict(choices=decoded["choice"][equal].tolist(),
                                     ties=int(np.count_nonzero(decoded["tie"][equal])), timeouts=int(np.count_nonzero(decoded["timeout"][equal])))
        elif batch["phase"] == engine.DATA:
            for row in endpoint_rows(job, job["task"], batch, slots, decoded, engine.SEED):
                require(row["index"] not in candidates, "Duplicate full-corpus native stimulus")
                candidates[row["index"]] = scoring_row(row, baseline[row["index"]], job["task"])
    nominal = {key: controls[key] for key in ("background_crossings", "preferred")}
    eligible = nominal["background_crossings"] <= 1 and nominal["preferred"]["eligible"]
    scientific = "native_paths_complete" if eligible else "native_control_infeasible"
    require(inv.json(OUTPUT+"parallel_workers/gpu0/nominal_gate.json") == {"background_crossings":nominal["background_crossings"]}
            and inv.json(OUTPUT+"parallel_workers/gpu1/nominal_gate.json") == {"preferred":nominal["preferred"]}
            and all(w["nominal_controls"] == nominal and w["scientific_nominal_ineligible"] == (not eligible) for w in workers)
            and result["scientific_nominal_ineligible"] == (not eligible) and report["scientific_status"] == scientific
            and result["actual_native_image_paths"] == len(candidates) == (len(baseline) if eligible else 0)
            and (not eligible or candidates.keys() == baseline.keys()), "Native physical controls or paired coverage differ")
    return dict(status="verified", scientific_status=scientific, native_controls_eligible=eligible,
                repeats_per_image=int(eligible), native_data_paths=len(candidates), nominal_controls=controls,
                remote_candidate_setting=plan["candidates"][0], paired_reference_endpoints=receipt["reference_endpoints"],
                parallel=parallel_proof, worker_wall_seconds=report["wall_seconds"]), candidates


def collect(preparation, terminal, server, output):
    started, cpu = monotonic(), process_time()
    preparation, terminal, server, output = (Path(p).resolve() for p in (preparation, terminal, server, output))
    prep, job, receipt, manifest, fingerprint = prepare_proof(preparation)
    work, saved, submission, inv, controller = terminal_auth(preparation, prep, job, manifest, fingerprint, terminal, server)
    require(output.parent == work and not output.exists(), "Use a fresh output directory inside the exact run")
    bank = dict(schema=BANK_SCHEMA, task=job["task"], request_id=job["request_id"], job=job["job"], ref=job["kernel_slug"],
                version=1, collector=bind(__file__), preparation=bind(preparation), terminal=bind(terminal),
                official_submission=bind(server), controller=controller, inventory=bind(inv.path), terminal_status=saved["status"],
                published_files_rehashed=len(inv.verified), frozen_checkpoint=frozen_checkpoint(inv, job, job["task"], work),
                native_controls_eligible=False, repeats_per_image=0, native_data_paths=0, endpoints=None,
                human_outcomes_read=False, human_fit_accepted=False, goal_complete=False)
    if saved["status"] == "COMPLETE":
        bank["pinned_runtime"] = verify_pinned_worker(job, submission, inv)
        with TemporaryDirectory(prefix="fw_collect_", dir=work) as scratch:
            temp = Path(scratch).resolve()
            bank["source_proof"] = sources(receipt, job, inv, temp)
            verified, candidates = completed(inv, job, receipt, temp, bank["source_proof"])
            bank.update(verified)
    else:
        bank.update(status="verified_terminal_technical_failure", scientific_status="native_objective_unavailable")
        candidates = {}
    with state_lock(output):
        output.mkdir(exist_ok=False)
        if candidates:
            bank["endpoints"] = original.write_rows(output/"candidate_endpoints.jsonl", candidates)
        bank.update(actual_process_seconds=process_time()-cpu, wall_seconds=monotonic()-started)
        write_json(output/"bank.json", bank)
        write_json(output/"comparison.json", dict(schema="final_wang_candidates_comparison_v1", status=bank["status"],
                                                  jobs=[bind(output/"bank.json")]))
    return bank


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("preparation", "terminal", "server", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    bank = collect(args.preparation, args.terminal, args.server, args.output)
    print(json.dumps({k: bank[k] for k in ("status", "task", "request_id", "native_controls_eligible", "endpoints")}))


if __name__ == "__main__":
    main()
