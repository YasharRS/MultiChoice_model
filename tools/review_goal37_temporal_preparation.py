"""Review immutable Goal37 temporal preparation without network or simulation."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np

from behavioral.pilot.common import fingerprint
from behavioral.research.temporal_contrast import EvidenceCapsule, DATA_PHASE, make_plan, parent_input, independent_batch_input
from decision.config import WangConfig
from tools.column_joint_source import verify_notebook_job
from tools.goal37_temporal_source import verify
from tools.kaggle_parallel_vision import prepare_job, write_json
from tools.protected_kinetic_api import bind, read, sha
from tools.verify_private_gpu_submission import pinned_runtime


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checked(binding):
    path = Path(binding["path"]).resolve()
    if bind(path) != binding:
        raise ValueError("Immutable preparation input changed: " + path.name)
    return path


def streams(plan, phase):
    arms = {}
    for batch in plan["batches"]:
        if batch["phase"] != phase:
            continue
        rows = arms.setdefault(batch["setting"]["id"], {})
        for slot, item in enumerate(batch["items"]):
            if item is not None:
                require(item["index"] not in rows, "Registered input, source, clock or physical-stream check failed")
                rows[item["index"]] = (item["source_id"], item["label"], item["noise_level"], slot, item["repeat"])
    return arms


def review(preparation, output):
    preparation, output = Path(preparation).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError("Preserve every local input review")
    prep = read(preparation)
    if prep["schema"] != "goal37_temporal_offline_preparation_v1" or prep["status"] != "prepared_not_submitted":
        raise ValueError("Exact registered Goal37 preparation required")
    require(verify(ROOT), "Registered input, source, clock or physical-stream check failed")
    jobs_path = checked(prep["jobs_manifest"])
    registration = read(checked(prep["registration"]))
    for binding in registration["source_bindings"]:
        checked(binding)
    checked(registration["goal"])
    parent_jobs = checked(registration["parent_jobs"])
    checked(prep["source_bundle"])
    checked(prep["collector"])
    checked(prep["parent_verified_bank"])
    manifest = read(jobs_path)
    state_path = Path(prep["state"]["path"]).resolve()
    state = read(state_path)
    work = state_path.parent
    if state["run_id"] != manifest["run_id"]:
        raise ValueError("Prepared state belongs to another native run")
    all_unsubmitted = all(row["status"] == "PREPARED_NOT_SUBMITTED" and row["version_number"] is None
                          for row in state["jobs"].values())
    original_review = None
    if all_unsubmitted:
        checked(prep["state"])
    else:
        # A later static replay cannot replace the immutable pre-submission proof.
        path = work / "secondary_offline_input_review_01.json"
        original_review = read(path)
        if (original_review["status"] != "verified_not_submitted"
                or original_review["prepared_state"] != prep["state"]
                or original_review["jobs_manifest"] != prep["jobs_manifest"]):
            raise ValueError("Submitted runs require their original prepared-state review")
        original_review = bind(path)
    parent = next(job for job in read(parent_jobs)["jobs"] if job["tasks"] == ["3class"])
    frozen = next(iter(streams(parent["native_plan"], "column_joint_actual_image_R1").values()))
    protocol = read(checked(registration["protocol"]))
    train = protocol["tasks"]["3class"]["folds"]["source"][0]
    seen_images, seen_sources = set(), set()
    proofs = []
    bundle_paths = {job["bundle_path"] for job in manifest["jobs"]}
    require(len(bundle_paths) == 1, "Registered input, source, clock or physical-stream check failed")
    with zipfile.ZipFile(parent["bundle_path"]) as z:
        original = json.loads(z.read("source_manifest.json"))
    with zipfile.ZipFile(next(iter(bundle_paths))) as z:
        source = json.loads(z.read("source_manifest.json"))
        require(set(z.namelist()) == set(source["files"]) | {"source_manifest.json"}, "Registered input, source, clock or physical-stream check failed")
        require(all(not source[n] for n in ("contains_human_data","human_outcomes_included","human_response_targets_included","contains_vision_weights")), "Registered input, source, clock or physical-stream check failed")
        require(all(source["files"][name] == digest for name, digest in original["files"].items() if not name.startswith("wheelhouse/")), "Registered input, source, clock or physical-stream check failed")
        for name, digest in source["files"].items():
            require(hashlib.sha256(z.read(name)).hexdigest() == digest, "Registered input, source, clock or physical-stream check failed")
    for job in manifest["jobs"]:
        metadata, _, _ = prepare_job(job)
        verify_notebook_job(Path(job["directory"]) / metadata["code_file"], job)
        runtime = pinned_runtime(job)
        require(runtime == pinned_runtime(parent), "Registered input, source, clock or physical-stream check failed")
        require(metadata["docker_image"] == runtime["requested_docker_image"], "Registered input, source, clock or physical-stream check failed")
        require(metadata["docker_image_pinning_type"] == "original", "Registered input, source, clock or physical-stream check failed")
        saved = state["jobs"][job["job"]]
        require(saved["ref"] == job["kernel_slug"], "Registered input, source, clock or physical-stream check failed")
        if all_unsubmitted:
            require(saved["status"] == "PREPARED_NOT_SUBMITTED" and saved["version_number"] is None, "Registered input, source, clock or physical-stream check failed")
        capsule = EvidenceCapsule(Path(job["evidence_origin_manifest"]).parent,
                                  job["evidence_capsule"]["manifest_sha256"], "3class",
                                  job["expected_checkpoint_sha256"]["3class"])
        plan = make_plan(capsule, "3class", job["temporal_contrast_spec"])
        require(plan == job["native_plan"], "Registered input, source, clock or physical-stream check failed")
        selection = job["temporal_contrast_spec"]["pilot_selection"]
        sources = set(selection["selected_source_ids"])
        images = set(selection["image_indices"])
        require(not seen_sources.intersection(sources) and not seen_images.intersection(images), "Registered input, source, clock or physical-stream check failed")
        seen_sources.update(sources)
        seen_images.update(images)
        require(sources.issubset(set(train["train_ids"])), "Registered input, source, clock or physical-stream check failed")
        require(selection["ownTRAIN_source_ids_sha256"] == fingerprint(sorted(train["train_ids"])), "Registered input, source, clock or physical-stream check failed")
        require(selection["pilot_noisy_images"] == len(images) == len(selection["rows"]), "Registered input, source, clock or physical-stream check failed")
        require(selection["source_images"] == len(sources), "Registered input, source, clock or physical-stream check failed")
        require(selection["shard_source_ids_sha256"] == fingerprint(sorted(sources)), "Registered input, source, clock or physical-stream check failed")
        noise_counts = Counter((r["source_id"],r["noise_level"]) for r in selection["rows"])
        require(len(noise_counts) == len(sources)*5 and set(noise_counts.values()) == {1}, "Registered input, source, clock or physical-stream check failed")
        labels = {r["source_id"]:r["label"] for r in selection["rows"]}
        counts = Counter(labels.values())
        require(set(counts) == {0,1,2} and len(set(counts.values())) == 1, "Registered input, source, clock or physical-stream check failed")
        arms = streams(plan, DATA_PHASE)
        require(len(arms) == 2, "Registered input, source, clock or physical-stream check failed")
        require(all(rows == {i:frozen[i] for i in images} for rows in arms.values()), "Registered input, source, clock or physical-stream check failed")
        cfg = WangConfig(3,batch_size=20,seed=job["native_seed"],stim_on_ms=50,stim_off_ms=1050)
        all_paths, maximum_error, anchor_records = 0, 0.0, []
        for batch in plan["batches"]:
            result = independent_batch_input(capsule,batch,cfg)
            if batch["phase"] == DATA_PHASE:
                all_paths += len(result[2])
                prior = parent_input(capsule,batch,cfg)
                multiplier = capsule.settings[batch["setting"]["evidence_case"]]["early_multiplier"]
                matrix = multiplier*np.eye(3)+(1-multiplier)/3*np.ones((3,3))
                manual = prior[0].copy()
                for slot in result[2]:
                    for b in range(9):
                        manual[slot,b] = matrix @ prior[0][slot,b]
                require(np.allclose(manual,result[0],rtol=1e-13,atol=1e-13), "Registered input, source, clock or physical-stream check failed")
                require(np.array_equal(result[4][:500],prior[4][:500]), "Registered input, source, clock or physical-stream check failed")
                require(np.array_equal(result[4][3500:],prior[4][3500:]), "Registered input, source, clock or physical-stream check failed")
                error = float(np.max(np.abs(result[4].sum(-1)-prior[4].sum(-1))))
                maximum_error = max(maximum_error,error)
            if batch["index"] in (2,3):
                anchor = job["baseline_anchor" if batch["index"] == 2 else "parent_anchor"]
                path = Path(job["evidence_origin_manifest"]).parent.parent / anchor["relative_path"]
                require(sha(path) == anchor["sha256"], "Registered input, source, clock or physical-stream check failed")
                with np.load(path,allow_pickle=False) as archive:
                    require(np.array_equal(archive["input_evidence"],result[0]), "Registered input, source, clock or physical-stream check failed")
                    require(float(archive["gain_hz"]) == result[1], "Registered input, source, clock or physical-stream check failed")
                anchor_records.append(dict(batch=batch["index"],archive=bind(path),evidence_gain_byte_exact=True))
        require(all_paths == 2*len(images) == job["new_native_image_paths"], "Registered input, source, clock or physical-stream check failed")
        proofs.append(dict(job=job["job"],images=len(images),sources=len(sources),data_paths=all_paths,
                           class_source_counts=dict(counts),physical_streams_match_parent=True,
                           old_actual_anchor_inputs=anchor_records,maximum_total_Hz_error=maximum_error))
    require(seen_images == set(parent["column_joint_spec"]["pilot_selection"]["image_indices"]), "Registered input, source, clock or physical-stream check failed")
    receipt = dict(
        schema="goal37_secondary_offline_input_review_v1",
        status="verified_not_submitted" if all_unsubmitted else "verified_static_replay_after_submission",
        preparation=bind(preparation), jobs_manifest=bind(jobs_path), prepared_state=prep["state"],
        observed_state=bind(state_path), original_pre_submission_review=original_review,
        source_bundle=bind(next(iter(bundle_paths))), registration=prep["registration"],
        design=manifest["native_measurement_design"], checks=proofs,
        original_ownTRAIN_images=len(seen_images), new_data_paths=sum(x["data_paths"] for x in proofs),
        all_not_submitted=all_unsubmitted, raw_human_outcomes_read=False,
        held_human_outcomes_read=False, new_simulations=0, remote_calls=0, source=bind(__file__))
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, receipt)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preparation", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    destination = args.output or args.preparation.resolve().parent / "secondary_offline_input_review_01.json"
    result = review(args.preparation, destination)
    print(json.dumps(dict(status=result["status"], receipt=bind(destination), data_paths=result["new_data_paths"])))
