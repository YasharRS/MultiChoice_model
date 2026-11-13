"""Build and verify a paired, stimulus-only Goal47 native pilot."""

from argparse import ArgumentParser
from copy import deepcopy
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import re
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from behavioral.pilot.common import fingerprint
from behavioral.research import goal47_regional_timing_native as contract
from decision.config import WangConfig
from tools.build_goal37_recurrence_jobs import PARENTS, pinned_runtime
from tools.build_goal38_descriptive_native import DROP_EXPERIMENT_DATA, bootstrap_notebook, checked
from tools.column_joint_source import verify_notebook_job
from tools.goal38_native_worker_source import render
from tools.kaggle_parallel_vision import prepare_job, state_lock, write_json
from tools.protected_kinetic_api import bind, read, sha
from tools.upload_private_wang_bundles import validate


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent / "work"
ROUND = "20261031t201300z"
SCHEMA = "goal47_regional_timing_native_preparation_v1"
SOURCE_SCHEMA = "goal47_regional_timing_native_source_v1"
REVIEW_SCHEMA = "goal47_regional_timing_native_package_review_v1"
GOAL = ROOT / "research/HUMAN_FIT_GOAL_20261113_v47.json"
OLD_INPUTS = WORK / "pooled_human_fit_20261111_v38/native_inputs_02/preparation.json"
OLD_PLAN_SHA = {"3class": "ccc0c3dd461c6004205a5acf3de69c83fe2fea3b09f31e2765dedf79776d996e",
                "4class": "9cc951a0d917c1be996ac54fb41ecd674ffcd3dd4e5f1df8630c7def268ec873"}
OWNERS = {"3class": ("yasharrs", "yasharrs"), "4class": ("yasharrshahir", "personal")}
WORKER = "behavioral/research/goal47_regional_timing_native_gpu.py"
LOCAL_SOURCE = ("behavioral/research/goal47_regional_timing_native.py",
                "behavioral/research/descriptive_native_contract.py", "bridge/descriptive_native_capsule.py")
ARCHIVE_ROOT = "goal47_portable_rates"
RESERVE = 512 * 2**20
OUTPUT_ALLOWANCE = 72 * 2**20
REQUIREMENTS = ("n_choices", "tasks", "profiles", "expected_checkpoint_sha256", "packages", "gpu_required",
                "required_docker_image", "required_nvcc_version", "requested_machine_shape",
                "synaptic_CPU_reference", "CPU_portable_index_sha256", "execution_time_authorization")


def require(value, detail):
    if not value:
        raise ValueError(detail)


def parent_job(task):
    manifest_path = ROOT.parent / "Multichoice_model" / PARENTS[task].relative_to(ROOT)
    manifest = read(manifest_path)
    job = next(item for item in manifest["jobs"] if item["tasks"] == [task])
    proof_path = WORK / "kaggle_parallel_vision" / manifest["run_id"] / "verified_01/comparison.json"
    proof = read(proof_path)
    require(proof["status"] == "verified" and proof["jobs_manifest"] == bind(manifest_path)
            and sha(job["bundle_path"]) == job["bundle_sha256"] and pinned_runtime(job)["required_nvcc_version"] == "12.8.93"
            and any(row["job"] == job["job"] and row["pinned_worker_environment"]["observed_nvcc_version"] == "12.8.93"
                    for row in proof["jobs"]), "Exact proven pinned parent required")
    return job, proof_path

def render_worker():
    source = render()
    require(sha256(source).hexdigest() == "75b4980446f7d51027b174bfebf03f770bfe9fb1fa1e5e67ab29c98061663f3e",
            "Goal38 verified worker bytes changed")
    changes = {
        "Goal38 full-corpus native worker": "Goal47 regional timing native worker",
        "behavioral.research.descriptive_native_contract": "behavioral.research.goal47_regional_timing_native",
        "goal38_descriptive_native_gpu_report_v1": contract.WORKER_SCHEMA,
        "full_corpus_descriptive_connector=True": "physical_rate_mixture=.5",
        "Goal38 shared-head full-corpus R0 on two physical devices": "Goal47 registered paired R0 on two physical devices",
    }
    text = source.decode()
    for old, new in changes.items():
        require(text.count(old) == 1, f"Expected one scoped worker adaptation for {old}")
        text = text.replace(old, new)
    compile(text, WORKER, "exec")
    return text.encode()


def rates_payload(task, phase, panel_path, receipt_path):
    panel = read(panel_path)
    receipt = read(receipt_path)
    require(panel["schema"] == "goal47_regional_timing_train_panel_v1" and panel["status"] == "locked_before_candidate_features"
            and checked(panel["goal"]) == GOAL and receipt["task"] == task and receipt["status"] == "rate_package_verified"
            and receipt["schema"] == "goal47_verified_regional_timing_rates_v1"
            and receipt["panel"] == bind(panel_path)
            and receipt["raw_human_records_included"] is False and receipt["human_response_targets_included"] is False
            and receipt["zero_blank_rate_verified"] is True and receipt["fixed_clock_verified"] is True
            and receipt["timing_change_summary"]["screen"]["changed_before_original_decision"] > 0
            and receipt["physical_rate_mix"] == "candidate_hz = 0.5 * reference_hz + 0.5 * regional_hz"
            and receipt["identity"]["checkpoint_sha256"] == contract.PROTECTED[task]["checkpoint"]
            and receipt["identity"]["mapping_sha256"] == contract.PROTECTED[task]["mapping"],
            "Verified rates and exact preregistered panel required")
    expected = np.sort(np.asarray(panel["tasks"][task][phase + "_indices"], dtype=np.int64))
    payload = contract.load_archive(checked(receipt["rates"]))
    blank = [payload[name] for name in ("blank_reference_hz", "blank_candidate_hz")]
    require(all(array.dtype == np.float64 and array.shape == (30,int(task[0])) and not array.any() for array in blank),
            "Both stimulus representations must keep a blank image at zero additional sensory Hz")
    indices = payload["index"]
    require(indices.ndim == 1 and indices.dtype == np.int64 and len(set(indices)) == len(indices)
            and set(expected).issubset(indices) and np.array_equal(expected, np.sort(expected))
            and np.array_equal(payload["tick_edges"], contract.TICKS), "Physical rate support or 0.1 ms clock differs")
    selected_rows = {int(index): row for row, index in enumerate(indices)}
    rows = [selected_rows[index] for index in expected]
    keys = ("reference_hz", "regional_hz", "candidate_hz")
    rates = {name: payload[name][rows] for name in keys}
    require(all(a.shape == (len(rows), 30, int(task[0])) and a.dtype == np.float64
                and np.isfinite(a).all() and np.all((a >= 0.) & (a <= 10000.)) for a in rates.values())
            and np.array_equal(rates["candidate_hz"], .5 * rates["reference_hz"] + .5 * rates["regional_hz"])
            and np.any(rates["candidate_hz"] != rates["reference_hz"]),
            "Candidate is not the exact preregistered 0.5 mixture or rates exceed the source domain")
    return dict(index=expected, tick_edges=contract.TICKS, **rates)


def make_plan(old, rates, phase, program):
    old_plan = read(checked(old["plan"]))
    require(old["plan"]["sha256"] == OLD_PLAN_SHA[old_plan["task"]], "Exact protected replay and group plan required")
    plan = deepcopy(old_plan)
    plan.pop("plan_sha256")
    plan.pop("full_corpus_descriptive_scope")
    reference = plan["reference_candidate"]
    candidate = dict(reference, id="goal47-mix50-"+program[:12], gain=1., contrast=1.,
                     evidence_case=contract.CASE, mapping_sha256=program)
    batches = plan["batches"][:4]
    selected = set(rates["index"])
    for batch in old_plan["batches"][4:]:
        items = [item if item and item["index"] in selected else None for item in batch["items"]]
        if any(items):
            batches.append(dict(batch, index=len(batches), phase=contract.DATA, setting=candidate, items=items))
    plan.update(stage=contract.DATA, native_execution=contract.BACKEND, candidates=[candidate], batches=batches,
                coverage=dict(image_indices=rates["index"].tolist(), native_data_paths=len(selected),
                              native_repeats_per_image=1, final_R10_confirmation=False, mixing_fraction=.5, panel_phase=phase))
    plan["plan_sha256"] = fingerprint(plan)
    contract.dispatch(plan)
    return plan


def checked_reference(plan, rates, old_review, *, decode=None):
    from tools.score_goal38_descriptive_native import endpoints

    task = plan["task"]
    fixed = contract.PROTECTED[task]
    reviewed = read(checked(old_review))
    require(reviewed["status"] == "verified_offline" and reviewed["task"] == task
            and reviewed["exact_protected_readout_replayed"] is True and reviewed["raw_human_rows_uploaded"] is False
            and reviewed["plan"]["sha256"] == OLD_PLAN_SHA[task], "Protected offline bank provenance differs")
    baseline = endpoints(reviewed["endpoints"], task, set(range(fixed["images"])))
    specs = {(row["protected_ref"], row["protected_batch"]): row for row in reviewed["actual_old_raw_groups"]}
    require(len(specs) == fixed["groups"], "Protected data group manifest differs")
    lookup = dict(zip(rates["index"].tolist(), rates["reference_hz"], strict=True))
    results = {}
    for batch in plan["batches"][4:]:
        ref, old_index = batch["protected_ref"], batch["protected_batch"]
        spec = specs[ref, old_index]
        raw = contract.load_archive(checked(spec["activity"]))
        decoded = decode(raw) if decode is not None else None
        for slot, item in enumerate(batch["items"]):
            if item is None:
                continue
            index = item["index"]
            expected = baseline[index]
            physical = dict(ref=ref, version=1, batch=old_index, slot=slot, seed=contract.SEED)
            require(expected["physical_native_path"] == physical and expected["native_seed"] == contract.SEED
                    and spec["protected_version"] == 1 and index in spec["indices"]
                    and all(expected[key] == item[key] for key in ("index", "source_id", "label", "noise_level",
                                                                  "split", "repeat", "expected_slot"))
                    and np.array_equal(raw["input_evidence"][slot] * float(raw["gain_hz"]), lookup[index]),
                    "Registered R0 stimulus, physical rate or original seed/slot differs")
            if decoded is not None:
                latency = float(decoded["neural_latency_ms"][slot])
                gap = float(decoded["confidence_rate_gap_hz"][slot])
                require(expected["choice"] == int(decoded["choice"][slot])
                        and expected["tie"] == bool(decoded["tie"][slot])
                        and expected["timeout"] == bool(decoded["timeout"][slot])
                        and expected["L_s"] == (latency / 1000. if np.isfinite(latency) else None)
                        and expected["gap_hz"] == (gap if np.isfinite(gap) else None),
                        "Archived reference endpoint disagrees with its original native activity")
            results[index] = expected
    require(results.keys() == lookup.keys(), "Full exact reference panel is required")
    return results


def write_archive(destination, parent_job_spec, rates_path, metadata, old):
    parent = Path(parent_job_spec["bundle_path"])
    require(sha(parent) == parent_job_spec["bundle_sha256"], "Pinned parent bundle changed")
    additions = {
        WORKER: render_worker(),
        **{name: (ROOT / name).read_bytes() for name in LOCAL_SOURCE},
        f"{ARCHIVE_ROOT}/manifest.json": metadata,
        f"{ARCHIVE_ROOT}/evidence.npz": rates_path.read_bytes(),
        **{old["protected_anchor"][name]["relative_path"]: checked(old["anchor_sources"][name]).read_bytes()
           for name in ("raw", "readout")},
    }
    with ZipFile(parent) as archive, ZipFile(destination, "x", compression=ZIP_DEFLATED, compresslevel=6) as out:
        parent_manifest = json.loads(archive.read("source_manifest.json"))
        files = parent_manifest["files"]
        flags = ("contains_human_data", "human_outcomes_included", "contains_vision_weights", "human_response_targets_included")
        require(len(archive.namelist()) == len(set(archive.namelist()))
                and set(archive.namelist()) == set(files) | {"source_manifest.json"}
                and all(parent_manifest[key] is False for key in flags), "Unexpected pinned parent content")
        result = {}
        for name, digest in sorted(files.items()):
            path = PurePosixPath(name)
            require(not path.is_absolute() and ".." not in path.parts, "Unsafe pinned parent path")
            if path.parts[0] in DROP_EXPERIMENT_DATA:
                continue
            value = archive.read(name)
            require(sha256(value).hexdigest() == digest and name not in additions, f"Pinned member changed: {name}")
            out.writestr(name, value)
            result[name] = digest
        for name, value in sorted(additions.items()):
            out.writestr(name, value)
            result[name] = sha256(value).hexdigest()
        spec = dict(schema=SOURCE_SCHEMA, task=parent_job_spec["tasks"][0], files=result,
                    pinned_parent_sha256=parent_job_spec["bundle_sha256"], **dict.fromkeys(flags, False))
        encoded = json.dumps(spec, sort_keys=True).encode()
        out.writestr("source_manifest.json", encoded)
    return bind(destination), sha256(encoded).hexdigest()


def verify_package(preparation, prep, job):
    with TemporaryDirectory(prefix="goal47_native_check_", dir=preparation.parent) as tmp:
        root = Path(tmp).resolve()
        with ZipFile(checked(prep["source_bundle"])) as archive:
            manifest = json.loads(archive.read("source_manifest.json"))
            require(archive.testzip() is None and manifest["schema"] == SOURCE_SCHEMA
                    and manifest["files"][WORKER] == sha256(render_worker()).hexdigest(), "Immutable portable ZIP changed")
            selected = [name for name in manifest["files"] if name.startswith((ARCHIVE_ROOT+"/", "protected_descriptive_anchor/"))]
            for name in selected:
                archive.extract(name, root)
        plan = job["native_plan"]
        contract.preflight_job(job, root)
        capsule = contract.load_capsule(job, root)
        cfg = WangConfig(job["n_choices"], batch_size=20, seed=contract.SEED, stim_on_ms=50., stim_off_ms=1050.)
        for batch in plan["batches"]:
            contract.batch_input(capsule, batch, cfg, job, root)
        review = dict(schema=REVIEW_SCHEMA, status="verified", preparation=bind(preparation), task=prep["task"],
                      native_data_paths=prep["native_paths_planned"], canonical_batches=len(plan["batches"]),
                      physical_rate_mixture=.5, same_seed_and_slot_verified=True, raw_human_rows_included=False,
                      source_bundle=prep["source_bundle"])
    return review


def build(panel_path, receipt_path, task, phase, stamp):
    require(phase == "screen" and re.fullmatch(r"\d{8}t\d{6}z", stamp) is not None,
            "Fresh UTC screen run stamp required; R3 confirmation uses a separate protocol")
    panel_path, receipt_path = (Path(p).resolve(strict=True) for p in (panel_path, receipt_path))
    portable = rates_payload(task, phase, panel_path, receipt_path)
    old = read(OLD_INPUTS)["tasks"][task]
    base, parent_proof = parent_job(task)
    account, profile = OWNERS[task]
    run_id = f"goal47-native-{task}-{phase}-{stamp}"
    work = WORK / "kaggle_parallel_vision" / run_id
    dist = ROOT / "dist/kaggle_parallel_vision" / run_id
    require(shutil.disk_usage(WORK).free >= RESERVE + 2*OUTPUT_ALLOWANCE + 24*2**20,
            "Insufficient storage for paired source, all published outputs and save reserve")
    with state_lock(work.with_suffix(".lock")):
        require(not work.exists() and not dist.exists(), "Use a fresh immutable run ID")
        work.mkdir()
        dist.mkdir()
        rates_file = work / "portable_rates.npz"
        with rates_file.open("xb") as stream:
            np.savez_compressed(stream, **portable)
        program = sha(rates_file)
        plan = make_plan(old, portable, phase, program)
        checked_reference(plan, portable, old["input_review"])
        metadata = dict(schema="goal47_regional_timing_portable_rates_v1", task=task, mixing_fraction=.5,
                        reference_mapping_sha256=contract.PROTECTED[task]["mapping"],
                        frozen_checkpoint_sha256=contract.PROTECTED[task]["checkpoint"],
                        stimulus_program_sha256=program, evidence_sha256=program, raw_human_rows_included=False,
                        target_counts_included=False, gain_multiplier=contract.PROTECTED[task]["gain"])
        encoded = json.dumps(metadata, sort_keys=True).encode()
        bundle, bundle_manifest = write_archive(work/"source.zip", base, rates_file, encoded, old)
        key = f"wang-g47-{task[0]}c-{phase}"
        directory = dist / key
        directory.mkdir()
        slug = "g47-src-" + bundle["sha256"][:12]
        count = len(portable["index"])
        job = {field: base[field] for field in REQUIREMENTS}
        readout = dict(rule="gated_sustained_same_winner", threshold_hz=20., margin_hz=0., dwell_ms=50.,
                       gate_fraction=contract.PROTECTED[task]["gate"])
        job.update(job=key, account=account, profile=profile, directory=str(directory), run_id=run_id,
                   round_id=ROUND, stage=contract.DATA, kernel_slug=f"{account}/{key}-{stamp}",
                   family="Goal47 regional timing physical rate mixture", operation="paired_native_rate_transfer_R0",
                   circuit_variant=contract.CIRCUIT_VARIANT, native_execution=contract.BACKEND, native_plan=plan,
                   native_seed=contract.SEED, decision_readout=readout, required_GPU_workers=2,
                   new_native_image_paths=count, native_control_paths=40, native_anchor_paths=30, expected_version_number=1,
                   stimulus_envelope_ms=1050., sensory_kind="prepared_evidence_capsule",
                   protected_anchor=old["protected_anchor"], physical_rate_mixture=.5,
                   descriptive_evidence=dict(relative_directory=ARCHIVE_ROOT, manifest_sha256=sha256(encoded).hexdigest()),
                   connector_weights_changed=False, varied_sensory_parameters=["physical_rate_schedule"],
                   human_data_uploaded=False, raw_human_records_included=False, recurrent_fitting=False,
                   coupling_fitting=False, snn_training=False, human_fitting=False, no_automatic_next_stage=True,
                   software_gpu_account_cap_seconds=None, software_notebook_cap_seconds=None,
                   platform_notebook_limit_seconds=43200, bundle_path=bundle["path"], bundle_sha256=bundle["sha256"],
                   source_manifest_sha256=bundle_manifest,
                   bundle_input=dict(ref=f"{account}/{slug}", file_name="goal47_regional_timing_source.bin",
                                     sha256=bundle["sha256"], is_private=True, version=1),
                   expected_input_versions={slug: dict(owner=account, version=1)})
        doc = bootstrap_notebook(base, job)
        cell, = (row for row in doc["cells"] if row["cell_type"] == "code")
        old_import = "import behavioral.research.goal38_descriptive_native_gpu as worker"
        require(cell["source"].count(old_import) == 1, "Unexpected pinned notebook import")
        cell["source"] = cell["source"].replace(old_import, "import behavioral.research.goal47_regional_timing_native_gpu as worker")
        if doc["cells"][0]["cell_type"] == "markdown":
            doc["cells"][0]["source"] = "# Goal47 regional timing\nProtected paired R0, fixed full Wang circuit, registered half-mixture."
        nb = directory/"native_images.ipynb"
        write_json(nb, doc)
        job["notebook_sha256"] = sha(nb)
        kernel, _, _ = prepare_job(base)
        kernel.update(id=job["kernel_slug"], title=job["kernel_slug"].split("/")[1], code_file=nb.name,
                      dataset_sources=[job["bundle_input"]["ref"]])
        require(kernel["is_private"] is True and kernel["enable_gpu"] is True
                and kernel["docker_image"] == job["required_docker_image"], "Exact pinned private GPU metadata required")
        metadata_file = directory/"kernel-metadata.json"
        write_json(metadata_file, kernel)
        write_json(directory/"job-spec.json", job)
        verify_notebook_job(nb, job)
        validate(job)
        prepare_job(job)
        jobs = dist/"jobs_manifest.json"
        write_json(jobs, dict(schema="parallel_vision_jobs_v1", run_id=run_id, round_id=ROUND, stage=contract.DATA, jobs=[job]))
        state = work/"deployment.json"
        write_json(state, dict(schema="parallel_vision_deployment_v1", run_id=run_id, jobs_manifest=str(jobs),
                               jobs={key: dict(ref=job["kernel_slug"], account=account, profile=profile,
                                               version_number=None, status="PREPARED_NOT_SUBMITTED")}))
        proof = work/"preparation.json"
        prep = dict(schema=SCHEMA, status="prepared_not_submitted", task=task, phase=phase, panel=bind(panel_path),
                    recorded_at=datetime.now(timezone.utc).isoformat(), builder=bind(Path(__file__)),
                    goal=bind(GOAL), pinned_parent=bind(parent_proof), input_review=old["input_review"],
                    rate_package=bind(receipt_path), portable_rates=bind(rates_file), protected_plan=old["plan"],
                    jobs_manifest=bind(jobs), state=bind(state), initial_state=bind(state), notebook=bind(nb),
                    source_bundle=bundle, kernel_metadata={key: bind(metadata_file)}, native_paths_planned=count,
                    control_and_replay_batches=4, prior_costs=[bind(ROOT/"research/GOAL38_NATIVE_READINESS_20261111.json"),
                                                               bind(ROOT/"research/GOAL46_EXECUTION_20261113.json")],
                    remaining_forecast_bytes_including_512MiB_save_reserve=RESERVE+2*OUTPUT_ALLOWANCE,
                    new_remote_submissions=0, human_data_uploaded=False, goal_complete=False)
        write_json(proof, prep)
        review = verify_package(proof, prep, job)
        write_json(work/"offline_package_review_01.json", review)
    return bind(proof)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--rates", type=Path, required=True)
    parser.add_argument("--task", choices=OWNERS, required=True)
    parser.add_argument("--phase", choices=("screen",), default="screen")
    parser.add_argument("--stamp", required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.panel, args.rates, args.task, args.phase, args.stamp)))


if __name__ == "__main__":
    main()
