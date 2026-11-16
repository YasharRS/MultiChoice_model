"""Rehash published artifacts and collect the verified direct paired R0 endpoints."""

from argparse import ArgumentParser
from hashlib import file_digest, sha256
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time
from types import FunctionType
from zipfile import ZipFile

import numpy as np

from behavioral.research import goal47_regional_timing_native as contract
from behavioral.research.control_eligibility import preferred_response
from decision.config import WangConfig
from decision.protected_kinetic_validation import load_index
from decision.synaptic_precision_validation import source_hashes
from tools import collect_goal38_descriptive_native as prior
from tools.build_goal47_regional_timing_native import (
    ARCHIVE_ROOT, LOCAL_SOURCE, ROOT, SOURCE_SCHEMA, WORKER, checked, checked_reference, render_worker,
)
from tools.collect_goal37_k4_constrained_native import embedded_job, safe_member
from tools.collect_goal37_temporal_contrast import OUTPUT, arrays, endpoint_rows
from tools.kaggle_parallel_vision import prepare_job, state_lock, write_json
from tools.protected_kinetic_api import bind, read, sha
from tools.run_goal47_regional_timing_native import SCHEMA as CONTROLLER_SCHEMA, check as check_preparation
from tools.verify_private_gpu_submission import verify_pinned_worker
from tools.windows_artifact_inventory import WindowsArtifactInventory


BANK_SCHEMA = "goal47_regional_timing_native_bank_v1"
PRIOR_COLLECTOR_SHA = "10799324b4afc9cb69e65c64500c4e6f0819398eab057f4f642c1a5e623808ea"


def terminal_auth(preparation, prep, job, terminal, server):
    work = Path(prep["state"]["path"]).resolve().parent
    require = contract.require
    require(terminal == work/"terminal_deployment_01.json" and server == work/"server_submission_validation_01.json",
            "Use the exact terminal and official proof files")
    state = read(terminal)
    proof_doc = read(server)
    proof, = proof_doc["jobs"]
    ctrl = work/"goal47_native_controller.json"
    controller = read(ctrl)
    saved = state["jobs"][job["job"]]
    source = job["bundle_input"]
    access = saved["preflight"]["datasets"][source["ref"].split("/")[-1]]
    expected = "native_artifacts_preserved" if saved["status"] == "COMPLETE" else "technical_failure_preserved"
    require(state["run_id"] == job["run_id"] and set(state["jobs"]) == {job["job"]}
            and Path(state["jobs_manifest"]).resolve() == checked(prep["jobs_manifest"])
            and controller["schema"] == CONTROLLER_SCHEMA and controller["status"] == expected
            and controller["preparation"] == bind(preparation) and controller["terminal"] == bind(terminal)
            and controller["official_server_audit"] == bind(server) and all(a["status"] == "terminal" for a in controller["attempts"])
            and proof_doc["schema"] == "official_private_GPU_exact_submission_review_v1" and proof_doc["status"] == "verified"
            and proof_doc["jobs_manifest_sha256"] == prep["jobs_manifest"]["sha256"]
            and proof["ref"] == saved["ref"] == job["kernel_slug"] and proof["version"] == saved["version_number"] == 1
            and proof["is_private"] is True and proof["enable_gpu"] is True and proof["requested_machine"] == "NvidiaTeslaT4"
            and proof["source_fingerprint"] == saved["source_fingerprint"] == prepare_job(job)[2]
            and saved["preflight"]["ok"] is True and access["is_private"] is True and access["access"] == "ok"
            and source["is_private"] is True and source["version"] == access["version"] == 1
            and source["sha256"] == job["bundle_sha256"] and source["ref"].split("/")[0] == job["account"]
            and not any(job[key] for key in ("raw_human_records_included", "human_data_uploaded", "human_fitting",
                                            "snn_training", "recurrent_fitting")),
            "Authenticated terminal job differs")
    inv = WindowsArtifactInventory(work/"artifact_inventory"/f"{job['job']}.json",job,saved,work)
    require(inv.value["backup_complete"] is True and inv.value["session_status"] == saved["status"]
            and not inv.unavailable and not inv.value.get("listing_stale"), "Complete exact-version preservation required")
    return work, saved, proof, inv, bind(ctrl)


def frozen_checkpoint(inv, job, task, work):
    weights = inv.value["input_weights"]
    item, = weights["files"]
    checkpoint = Path(item["local_path"]).resolve()
    contract.require(weights["backup_complete"] is True and weights["role"] == item["role"] == "frozen_input"
            and weights["generated"] is item["generated"] is False
            and checkpoint.is_relative_to(work/"input_weights") and item["task"] == task
            and item["backup_status"] in {"downloaded", "verified"} and item["sha256"] == weights["checkpoint_sha256"][task]
            == job["expected_checkpoint_sha256"][task] == contract.PROTECTED[task]["checkpoint"]
            and checkpoint.stat().st_size == item["size_bytes"] and sha(checkpoint) == item["sha256"],
            "Preserved frozen SNN checkpoint differs")
    return bind(checkpoint)


def source_proof(prep, job, inv, temp):
    source_zip = checked(prep["source_bundle"])
    prefix = "wang_code/" + job["bundle_sha256"][:16] + "/"
    with ZipFile(source_zip) as archive:
        raw = archive.read("source_manifest.json")
        manifest = json.loads(raw)
        members = manifest["files"]
        names = archive.namelist()
        contract.require(len(names) == len(set(names)) and set(names) == set(members)|{"source_manifest.json"}
                and manifest["schema"] == SOURCE_SCHEMA and manifest["task"] == prep["task"]
                and all(manifest[key] is False for key in ("contains_human_data", "human_outcomes_included",
                    "contains_vision_weights", "human_response_targets_included"))
                and members[f"{ARCHIVE_ROOT}/evidence.npz"] == prep["portable_rates"]["sha256"]
                and members[f"{ARCHIVE_ROOT}/manifest.json"] == job["descriptive_evidence"]["manifest_sha256"]
                and sha256(raw).hexdigest() == job["source_manifest_sha256"]
                and inv.get(prefix+"source_manifest.json").read_bytes() == raw, "Immutable private source differs")
        extract = (ARCHIVE_ROOT+"/", "validation_evidence/protected_kinetics/", "protected_descriptive_anchor/")
        for name, digest in members.items():
            member = safe_member(name)
            with archive.open(name) as stream:
                contract.require(file_digest(stream, "sha256").hexdigest() == digest, "Invalid source member "+name)
            if not name.startswith("wheelhouse/"):
                contract.require(sha(inv.get(prefix+name)) == digest, "Published source differs "+name)
            if name.startswith(extract):
                dest = temp.joinpath(*member.parts)
                dest.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(name) as source, dest.open("xb") as target:
                    shutil.copyfileobj(source, target)
        index_name = job["synaptic_CPU_reference"]["relative_directory"] + "/index.json"
        cpu_sources = {"decision/"+name: digest for name,digest in json.loads(archive.read(index_name))["source_hashes"].items()}
        contract.require(all(members[name] == digest for name,digest in cpu_sources.items()),
                         "Submitted physical source differs from the exact original CPU validation")
        prior_sources = set(prior.REPLAY_FILES) | set(cpu_sources)
        checkout_newlines = {}
        for name in sorted(set(LOCAL_SOURCE) | prior_sources):
            local = (ROOT/name).read_bytes()
            digest = members[name]
            if sha256(local).hexdigest() == digest:
                continue
            historical = ROOT.parent/"Multichoice_model"/name
            archived = archive.read(name)
            contract.require(name in prior_sources and historical.is_file() and sha(historical) == digest
                    and local.replace(b"\r\n", b"\n") == archived.replace(b"\r\n", b"\n"),
                    "Numerical worker/collector source differs beyond Python checkout newlines: "+name)
            checkout_newlines[name] = dict(exact_historical_source=bind(historical), local_source=bind(ROOT/name))
        contract.require(sha256(render_worker()).hexdigest() == members[WORKER], "Generated worker source differs")
    return dict(published_source_files_rehashed=sum(not n.startswith("wheelhouse/") for n in members),
                bundle=prep["source_bundle"], manifest_sha256=job["source_manifest_sha256"],
                generated_worker_sha256=members[WORKER], python_checkout_newline_equivalence=checkout_newlines,
                exact_CPU_fixture_source_hashes={Path(name).name:digest for name,digest in cpu_sources.items()})


def replay_verifiers(proof):
    """Use the validated original bytes for the fixture's source-hash binding."""
    contract.require(sha(prior.__file__) == PRIOR_COLLECTOR_SHA, "Independently reviewed replay checks changed")
    original_hashes = proof["exact_CPU_fixture_source_hashes"]
    local_hashes = source_hashes()
    equivalences = proof["python_checkout_newline_equivalence"]
    contract.require(local_hashes.keys() == original_hashes.keys()
                     and all(local_hashes[name] == digest
                             or (equivalences["decision/"+name]["local_source"]["sha256"] == local_hashes[name]
                                 and equivalences["decision/"+name]["exact_historical_source"]["sha256"] == digest)
                             for name,digest in original_hashes.items()),
                     "The collector must use the checked CPU source")
    fixture_scope = dict(load_index.__globals__, source_hashes=lambda: original_hashes)
    exact_fixture = FunctionType(load_index.__code__, fixture_scope, "load_index")
    scope = dict(vars(prior), contract=contract, load_index=exact_fixture)
    scope["verify_batch"] = FunctionType(prior.verify_batch.__code__, scope, "verify_batch")
    return scope["verify_batch"], FunctionType(prior.parallel.__code__, scope, "parallel")


def normalized_row(row):
    return dict(row, stimulus_index=row["index"], seed=row["native_seed"], noise=row["noise_level"],
                true_class=row["label"])


def collect_completed(inv, job, task, prep, source, proof):
    cfg = WangConfig(job["n_choices"], batch_size=20, seed=contract.SEED, stim_on_ms=50., stim_off_ms=1050.)
    report = inv.json(OUTPUT+"report.json")
    published = {name[len(OUTPUT):] for name in inv.verified if name.startswith(OUTPUT)}-{"report.json"}
    contract.require(report["schema"] == contract.WORKER_SCHEMA and report["status"] == "complete"
            and report["job"] == embedded_job(job) and report["config"] == cfg.to_dict() and report["worker_exit_code"] == 0
            and report["native_execution"] == contract.BACKEND and report["circuit_variant"] == contract.CIRCUIT_VARIANT
            and report["physical_parameters"] == contract.physical_parameters(job["native_plan"]).to_dict()
            and report["cpu_fallback"] is False and report["gpu_preflight"]["status"] == "passed"
            and len(report["gpu_preflight"]["gpu"].strip().splitlines()) >= 2
            and report["physical_rate_mixture"] == .5 and report["human_data_uploaded"] is False
            and set(report["artifacts"]) == published, "Published physical worker differs")
    for name, ref in report["artifacts"].items():
        inv.bound(OUTPUT+str(safe_member(name)), ref)
    contract.preflight_job(job, source)
    capsule = contract.load_capsule(job, source)
    verify_batch, parallel = replay_verifiers(proof)
    data, workers, parallel_proof = parallel(inv, job, cfg, capsule, source, report)
    plan = job["native_plan"]
    baseline = checked_reference(
        plan, contract.load_archive(checked(prep["portable_rates"])), prep["input_review"],
        decode=lambda raw: prior.decode(raw, cfg.n_choices, job["decision_readout"])[1],
    )
    candidates = {}
    controls = {}
    for entry in data["batches"]:
        i = entry["index"]
        batch = plan["batches"][i]
        folder = OUTPUT+f"batches/batch_{i:04d}/"
        slots, decoded, schedule, _, _ = verify_batch(inv,folder,job,batch,cfg,capsule,source)
        if i == 0:
            controls["background_crossings"] = int(np.count_nonzero(~decoded["timeout"]))
        elif i == 1:
            controls["preferred"] = preferred_response(batch["items"], decoded["choice"], cfg.n_choices)
            equal_slots = [slot for slot, item in enumerate(batch["items"]) if item["control"] == "equal"]
            controls["equal"] = dict(n=len(equal_slots), choices=decoded["choice"][equal_slots].tolist(),
                                     ties=int(np.count_nonzero(decoded["tie"][equal_slots])),
                                     timeouts=int(np.count_nonzero(decoded["timeout"][equal_slots])))
        elif batch["phase"] == contract.DATA:
            for row in endpoint_rows(job, task, batch, slots, decoded, contract.SEED):
                index = row["index"]
                old = baseline[index]
                contract.require(index not in candidates and row["slot"] == old["slot"]
                        and row["native_seed"] == old["native_seed"] == contract.SEED
                        and row["repeat"] == old["repeat"] == 0 and row["source_id"] == old["source_id"]
                        and row["noise_level"] == old["noise_level"] and row["label"] == old["label"],
                        "Candidate and protected stimuli or physical streams differ")
                row["input_mean_hz"] = schedule[500:10500,row["slot"]].mean(axis=0).tolist()
                row["paired_baseline_native_path"] = old["physical_native_path"]
                candidates[index] = normalized_row(row)
    nominal = {key: controls[key] for key in ("background_crossings","preferred")}
    eligible = nominal["background_crossings"] <= 1 and nominal["preferred"]["eligible"]
    contract.require(inv.json(OUTPUT+"parallel_workers/gpu0/nominal_gate.json") == {"background_crossings":nominal["background_crossings"]}
            and inv.json(OUTPUT+"parallel_workers/gpu1/nominal_gate.json") == {"preferred":nominal["preferred"]}
            and all(w["nominal_controls"] == nominal and w["scientific_nominal_ineligible"] == (not eligible) for w in workers)
            and data["scientific_nominal_ineligible"] == (not eligible)
            and data["actual_native_image_paths"] == len(candidates) == (prep["native_paths_planned"] if eligible else 0)
            and (not eligible or candidates.keys() == baseline.keys())
            and report["scientific_status"] == ("native_paths_complete" if eligible else "native_control_infeasible"),
            "Native coverage or nominal control gate differs")
    results = dict(scientific_status=report["scientific_status"],parallel=parallel_proof,nominal_controls=controls,
                   readout_eligible=eligible,native_data_paths=len(candidates),paired_baseline_paths=len(candidates),
                   native_repetitions_per_image=int(eligible),final_R10_confirmation=False,
                   worker_wall_seconds=report["wall_seconds"],image_indices=sorted(baseline))
    return results, candidates, {index: normalized_row(row) for index,row in baseline.items()}


def collect(preparation, digest, terminal, server, output):
    started, cpu = time.monotonic(), time.process_time()
    preparation, terminal, server, output = (Path(p).resolve() for p in (preparation,terminal,server,output))
    prep, _, job, package_review = check_preparation(preparation, digest)
    task = prep["task"]
    work, saved, proof, inv, controller = terminal_auth(preparation, prep, job, terminal, server)
    contract.require(output.parent == work and not output.exists(), "Fresh comparison must stay inside the exact run")
    result = dict(schema=BANK_SCHEMA, task=task, phase=prep["phase"], panel=prep["panel"], preparation=bind(preparation),
                  controller=controller, package_review=package_review, terminal_state=bind(terminal),
                  official_submission=bind(server), collector=bind(__file__), jobs_manifest=prep["jobs_manifest"],
                  rate_package=prep["rate_package"], stimulus_program_sha256=prep["portable_rates"]["sha256"],
                  mixing_fraction=.5, inventory=bind(inv.path), published_files_rehashed=len(inv.verified),
                  published_bytes=sum(row["downloaded_bytes"] for row in inv.files.values()),
                  frozen_checkpoint=frozen_checkpoint(inv, job, task, work), terminal_status=saved["status"],
                  human_fit_accepted=False, held_generalization_established=False)
    if saved["status"] != "COMPLETE":
        result.update(status="verified_terminal_technical_failure", readout_eligible=False,
                      native_data_paths=None, paired_baseline_paths=0, native_repetitions_per_image=0)
    else:
        result["pinned_runtime"] = verify_pinned_worker(job, proof, inv)
        with TemporaryDirectory(prefix="goal47_native_verify_", dir=work) as tmp:
            source = Path(tmp).resolve()
            result["source_proof"] = source_proof(prep, job, inv, source)
            body, candidates, reference = collect_completed(inv, job, task, prep, source, result["source_proof"])
            result.update(status="verified", **body)
    with state_lock(output):
        output.mkdir()
        if result["readout_eligible"]:
            result["candidate_endpoint"] = prior.write_rows(output/"candidate_endpoints.jsonl", candidates)
            result["reference_endpoint"] = prior.write_rows(output/"reference_endpoints.jsonl", reference)
        result.update(actual_process_seconds=time.process_time()-cpu, actual_wall_seconds=time.monotonic()-started)
        path = output/"comparison.json"
        write_json(path, result)
    return bind(path)


def main():
    parser = ArgumentParser(description=__doc__)
    for key in ("preparation","terminal","server","output"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--preparation-sha256", required=True)
    args = parser.parse_args()
    print(json.dumps(collect(args.preparation,args.preparation_sha256,args.terminal,args.server,args.output)))


if __name__ == "__main__":
    main()
