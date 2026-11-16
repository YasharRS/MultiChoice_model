"""Prepare private full-corpus Wang candidates from exact archived t11 and W0 inputs."""

from argparse import ArgumentParser
from copy import deepcopy
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import re
from shutil import disk_usage
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from behavioral.pilot.common import fingerprint
from behavioral.research import final_wang_native as contract
from decision.config import WangConfig
from tools.build_goal38_descriptive_native import bootstrap_notebook, checked
from tools.build_goal47_regional_timing_native import OLD_INPUTS, OLD_PLAN_SHA, REQUIREMENTS, parent_job
from tools.column_joint_source import verify_notebook_job
from tools.goal38_native_worker_source import render
from tools.kaggle_parallel_vision import prepare_job, state_lock, write_json
from tools.protected_kinetic_api import bind, read, sha
from tools.score_goal38_descriptive_native import endpoints
from tools.upload_private_wang_bundles import validate


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent / "work"
WORKER = "behavioral/research/final_wang_native_gpu.py"
CONTRACT = "behavioral/research/final_wang_native.py"
ARCHIVE_DIR = "final_wang_frozen_inputs"
ROUND = "20261031t201300z"
REQUEST_SCHEMA = "final_wang_native_requests_v1"
SCHEMA = "final_wang_candidates_preparation_v1"
ACCOUNTS = {
    "yasharrs": "yasharrs", "yshahir": "yshahir", "aahm18766": "aahm18766",
    "yasharrshahir": "personal", "ibrainbytes": "ibrainbytes", "barekati77": "barekati77",
    "hmohammadi03": "hmohammadi03", "thisisyrs": "thisisyrs",
}
FLAGS = ("contains_human_data", "human_outcomes_included", "contains_vision_weights", "human_response_targets_included")
RESERVE = 512 * 2**20
PER_JOB_ALLOWANCE = 104 * 2**20
require = contract.require


def requests(value):
    require(value["schema"] == REQUEST_SCHEMA, "Unknown native request schema")
    rows = value["requests"]
    require(0 < len(rows) <= len(ACCOUNTS) and len({row["account"] for row in rows}) == len(rows)
            and len({row["request_id"] for row in rows}) == len(rows), "Distinct accounts and request IDs required in one wave")
    seen = set()
    for row in rows:
        task = row["task"]
        require(task in contract.PROTECTED and ACCOUNTS.get(row["account"]) == row["profile"]
                and isinstance(row["request_id"], str) and re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,79}", row["request_id"])
                and row["repeat_ids"] == [0], "Exact request identity and paired full-corpus R0 required")
        stage = row.get("search_stage", value.get("search_stage", "initial"))
        candidate, changed = contract.candidate_parameters(task, row["parameters"], stage)
        key = task, fingerprint(candidate.to_dict())
        require(key not in seen, "Repeated task circuit in one wave")
        seen.add(key)
        yield dict(row, search_stage=stage, changed_parameters=changed)


def archive(task):
    old = read(OLD_INPUTS)["tasks"][task]
    review = read(checked(old["input_review"]))
    require(old["plan"]["sha256"] == OLD_PLAN_SHA[task] and review["plan"] == old["plan"]
            and review["status"] == "verified_offline" and review["task"] == task
            and review["exact_protected_readout_replayed"] is True, "Prior native compact-input proof changed")
    plan = read(checked(old["plan"]))
    fixed = contract.PROTECTED[task]
    ids = np.arange(fixed["images"], dtype=np.int64)
    rows = endpoints(review["endpoints"], task, set(ids))
    indexed = {(item["protected_ref"], item["protected_batch"]): item for item in review["actual_old_raw_groups"]}
    require(len(indexed) == fixed["groups"], "Incomplete original native R0 grouping")
    evidence = np.empty((len(ids), 30, int(task[0])), dtype=np.float64)
    gains, visited = set(), set()
    for batch in plan["batches"][4:]:
        key = batch["protected_ref"], batch["protected_batch"]
        source = indexed[key]
        raw = contract.load_archive(checked(source["activity"]))
        values = raw["input_evidence"]
        require(values.shape == (20, 30, int(task[0])) and values.dtype == np.float64
                and raw["gain_hz"].shape == () and source["protected_version"] == 1,
                "Original native R0 evidence geometry changed")
        gains.add(float(raw["gain_hz"]))
        for slot, item in enumerate(batch["items"]):
            index = item["index"]
            row = rows[index]
            require(index in source["indices"] and index not in visited
                    and row["physical_native_path"] == dict(ref=key[0], version=1, batch=key[1], slot=slot, seed=contract.SEED)
                    and all(row[k] == item[k] for k in ("index", "label", "source_id", "split", "repeat", "noise_level", "expected_slot")),
                    "Original stimulus and physical seed/slot mapping changed")
            evidence[index] = values[slot]
            visited.add(index)
    require(visited == set(ids) and len(gains) == 1, "Every original stimulus must preserve its exact gain and physical schedule")
    gain, = gains
    return old, plan, dict(index=ids, input_evidence=evidence, gain_hz=np.asarray(gain)), review


def make_plan(old, row):
    plan = deepcopy(old)
    plan.pop("plan_sha256")
    plan.pop("full_corpus_descriptive_scope", None)
    reference = plan["batches"][2]["setting"]
    candidate = dict(reference, id=row["request_id"], circuit=row["parameters"])
    plan.update(stage=contract.DATA, native_execution=contract.BACKEND, candidates=[candidate], reference_candidate=reference,
                search_stage=row["search_stage"], request_id=row["request_id"])
    for batch in plan["batches"]:
        if batch["index"] in (2, 3):
            continue
        batch["setting"] = candidate
        if batch["index"] >= 4:
            batch["phase"] = contract.DATA
    plan["coverage"].pop("balanced_report_indices", None)
    plan["coverage"]["repeat_ids"] = row["repeat_ids"]
    plan["plan_sha256"] = fingerprint(plan)
    contract.dispatch(plan)
    return plan


def render_worker():
    source = render()
    require(sha256(source).hexdigest() == "75b4980446f7d51027b174bfebf03f770bfe9fb1fa1e5e67ab29c98061663f3e",
            "Only the verified dual-device worker template is reusable")
    changes = {
        "Goal38 full-corpus native worker": "Full-corpus paired parameter candidate",
        "behavioral.research.descriptive_native_contract": contract.__name__,
        "goal38_descriptive_native_gpu_report_v1": contract.WORKER_SCHEMA,
        "full_corpus_descriptive_connector=True": "frozen_sensory_schedule=True",
        "snn_training=False, recurrent_fitting=False": "snn_training=False, recurrent_fitting=True",
        "Goal38 shared-head full-corpus R0 on two physical devices": "Fixed t11/W0 paired R0 on two physical devices",
        "model.run_args(RateSchedule(schedule), physical)": "model.run_args(RateSchedule(schedule), physical_parameters(plan, batch))",
        "executed_physical_parameters=physical.to_dict()": "executed_physical_parameters=physical_parameters(plan, batch).to_dict()",
        "started, work_deadline = time.monotonic(), deadline - 300":
            "started, work_deadline = time.monotonic(), deadline - job['save_reserve_seconds']",
        "for name in br.device.run_args_arrays:\n                path = (static / name).resolve()\n"
        "                if path.parent == static and path.name.startswith('init_') and path.is_file():\n                    path.unlink()":
            "for argument in read(receipt)['arrays']:\n"
            "                if argument['kind'] == 'TimedArray' and 'filename' in argument:\n"
            "                    path = (static / argument['filename']).resolve()\n"
            "                    require(path.parent == static and path.name.startswith('init_'), 'Escaped transient rate array')\n"
            "                    path.unlink()",
    }
    text = source.decode()
    for old, new in changes.items():
        require(text.count(old) == 1, f"Verified executor adaptation differs: {old}")
        text = text.replace(old, new)
    compile(text, WORKER, "exec")
    return text.encode()


def pack(destination, base, old, capsule):
    parent = checked(dict(path=base["bundle_path"], sha256=base["bundle_sha256"]))
    additions = {WORKER: render_worker(), CONTRACT: (ROOT / CONTRACT).read_bytes(),
                 **{f"{ARCHIVE_DIR}/{name}": (capsule / name).read_bytes() for name in ("manifest.json", "evidence.npz")},
                 **{old["protected_anchor"][name]["relative_path"]: checked(old["anchor_sources"][name]).read_bytes()
                    for name in ("raw", "readout")}}
    for name in ("behavioral/research/descriptive_native_contract.py", "bridge/descriptive_native_capsule.py"):
        additions[name] = (ROOT / name).read_bytes()
    with ZipFile(parent) as original, ZipFile(destination, "x", ZIP_DEFLATED, compresslevel=5) as out:
        manifest = json.loads(original.read("source_manifest.json"))
        require(set(original.namelist()) == set(manifest["files"]) | {"source_manifest.json"}
                and len(original.namelist()) == len(set(original.namelist()))
                and all(manifest[key] is False for key in FLAGS), "Protected source manifest changed")
        kept = {}
        for name, digest in sorted(manifest["files"].items()):
            path = PurePosixPath(name)
            require(not path.is_absolute() and ".." not in path.parts and "\\" not in name, "Unsafe archive member")
            if not ((path.suffix == ".py" and path.parts[0] in ("behavioral", "decision", "bridge", "tools"))
                    or path.parts[:2] == ("validation_evidence", "protected_kinetics")):
                continue
            data = original.read(name)
            require(sha256(data).hexdigest() == digest, "Protected member changed: " + name)
            if name in additions:
                require(additions.pop(name) == data, "Protected source must remain byte-exact")
            out.writestr(name, data)
            kept[name] = digest
        for name, data in sorted(additions.items()):
            out.writestr(name, data)
            kept[name] = sha256(data).hexdigest()
        encoded = json.dumps(dict(schema="final_wang_native_source_v1", files=kept,
                                  pinned_parent_sha256=base["bundle_sha256"], **dict.fromkeys(FLAGS, False)), sort_keys=True).encode()
        out.writestr("source_manifest.json", encoded)
    return bind(destination), sha256(encoded).hexdigest()


COLD = """
import json, sys
from pathlib import Path
root, job_path = (Path(v).resolve() for v in sys.argv[1:])
sys.path.insert(0, str(root))
from behavioral.research import final_wang_native_gpu as worker
from behavioral.research import final_wang_native as contract
from decision import synaptic_precision_graph as graph
from decision.config import WangConfig
assert all(Path(module.__file__).resolve().is_relative_to(root) for module in (worker, contract, graph))
job = json.loads(job_path.read_text(encoding='utf-8'))
contract.preflight_job(job, root)
capsule = contract.load_capsule(job, root)
cfg = WangConfig(job['n_choices'], batch_size=20, seed=contract.SEED, stim_on_ms=50., stim_off_ms=1050.)
for batch in job['native_plan']['batches']:
    contract.batch_input(capsule, batch, cfg, job, root)
print('FINAL_WANG_PAIRED_RATE_PREFLIGHT_OK')
"""


def prepare(request_path, output, stamp=None, *, check_only=False):
    request_path = Path(request_path).resolve(strict=True)
    request_rows = list(requests(read(request_path)))
    stamp = stamp or datetime.now(timezone.utc).strftime("%Y%m%dt%H%M%Sz").lower()
    require(re.fullmatch(r"\d{8}t\d{6}z", stamp) is not None, "Fresh UTC wave stamp required")
    reserve = RESERVE + PER_JOB_ALLOWANCE * len(request_rows)
    require(disk_usage(WORK).free >= reserve, "Full native output and storage reserve required")
    sources = {task: (archive(task), parent_job(task)) for task in sorted({row["task"] for row in request_rows})}
    if check_only:
        return dict(status="verified_inputs_not_prepared", tasks=sorted(sources),
                    jobs=[dict(request_id=row["request_id"], batches=len(make_plan(sources[row["task"]][0][1], row)["batches"]))
                          for row in request_rows])
    root = Path(output).resolve()
    run_id = "final-wang-" + stamp
    jobs, receipts = [], {}
    with state_lock(root.with_suffix(".lock")):
        root.mkdir(parents=True, exist_ok=False)
        for row in request_rows:
            task, account = row["task"], row["account"]
            (old, previous, portable, review), (base, parent_proof) = sources[task]
            plan = make_plan(previous, row)
            key = f"wang-final-{task[0]}c-" + fingerprint(dict(request_id=row["request_id"], parameters=row["parameters"]))[:8]
            directory = root / key
            capsule = directory / ARCHIVE_DIR
            capsule.mkdir(parents=True, exist_ok=False)
            portable_path = capsule / "evidence.npz"
            np.savez_compressed(portable_path, **portable)
            capsule_manifest = capsule / "manifest.json"
            fixed = contract.PROTECTED[task]
            write_json(capsule_manifest, dict(schema=contract.CAPSULE_SCHEMA, task=task, mapping_sha256=fixed["mapping"],
                         checkpoint_sha256=fixed["checkpoint"], raw_human_rows_included=False, evidence_sha256=sha(portable_path)))
            bundle, bundle_manifest = pack(directory / "source.zip", base, old, capsule)
            slug = "final-wang-src-" + bundle["sha256"][:12]
            job = {field: base[field] for field in REQUIREMENTS}
            job.update(job=key, task=task, request_id=row["request_id"], account=account, profile=row["profile"],
                       directory=str(directory), run_id=run_id, round_id=ROUND, stage=contract.DATA,
                       kernel_slug=f"{account}/{key}-{stamp}", family="Full-corpus paired t11/W0 Wang parameter calibration",
                       operation="Wang_parameter_candidate_R0", circuit_variant=contract.CIRCUIT_VARIANT,
                       native_execution=contract.BACKEND, native_plan=plan, native_seed=contract.SEED,
                       decision_readout=dict(rule="gated_sustained_same_winner", threshold_hz=20., margin_hz=0.,
                                            dwell_ms=50., gate_fraction=fixed["gate"]),
                       required_GPU_workers=2, new_native_image_paths=fixed["images"], native_control_paths=40,
                       native_anchor_paths=30, expected_version_number=1, stimulus_envelope_ms=1050.,
                       sensory_kind="prepared_evidence_capsule", protected_anchor=old["protected_anchor"],
                       descriptive_evidence=dict(relative_directory=ARCHIVE_DIR, manifest_sha256=sha(capsule_manifest)),
                       changed_parameters=row["changed_parameters"], connector_weights_changed=False,
                       varied_sensory_parameters=[], human_data_uploaded=False, raw_human_records_included=False,
                       recurrent_fitting=True, coupling_fitting=False, snn_training=False, human_fitting=False,
                       no_automatic_next_stage=True, software_gpu_account_cap_seconds=None, software_notebook_cap_seconds=None,
                       platform_notebook_limit_seconds=43200, save_reserve_seconds=300,
                       bundle_path=bundle["path"], bundle_sha256=bundle["sha256"], source_manifest_sha256=bundle_manifest,
                       bundle_input=dict(ref=f"{account}/{slug}", file_name="final_wang_native_source.bin",
                                         sha256=bundle["sha256"], is_private=True, version=1),
                       expected_input_versions={slug: dict(owner=account, version=1)})
            doc = bootstrap_notebook(base, job)
            cell, = (entry for entry in doc["cells"] if entry["cell_type"] == "code")
            prior_import = "import behavioral.research.goal38_descriptive_native_gpu as worker"
            require(cell["source"].count(prior_import) == 1, "Protected bootstrap import changed")
            cell["source"] = cell["source"].replace(prior_import, "import behavioral.research.final_wang_native_gpu as worker")
            if doc["cells"][0]["cell_type"] == "markdown":
                doc["cells"][0]["source"] = "# Full-corpus Wang candidate\nFixed t11 or W0 evidence and original paired native streams."
            note = directory / "native_images.ipynb"
            write_json(note, doc)
            job["notebook_sha256"] = sha(note)
            kernel, _, _ = prepare_job(base)
            kernel.update(id=job["kernel_slug"], title=job["kernel_slug"].split("/")[1], code_file=note.name,
                          dataset_sources=[job["bundle_input"]["ref"]])
            require(kernel["is_private"] is True and kernel["enable_gpu"] is True
                    and kernel["machine_shape"] == "NvidiaTeslaT4" and kernel["docker_image"] == job["required_docker_image"],
                    "Only private, pinned T4 execution is allowed")
            write_json(directory / "kernel-metadata.json", kernel)
            job_path = directory / "job-spec.json"
            write_json(job_path, job)
            verify_notebook_job(note, job)
            validate(job)
            prepare_job(job)
            with TemporaryDirectory(dir=root, prefix="cold_") as scratch:
                extracted = Path(scratch) / "source"
                with ZipFile(bundle["path"]) as archive_zip:
                    require(archive_zip.testzip() is None, "Source CRC differs")
                    archive_zip.extractall(extracted)
                cold = subprocess.run([str(WORK / "vision_runtime/Scripts/python.exe"), "-I", "-B", "-X", "utf8", "-c", COLD,
                                       str(extracted), str(job_path)], cwd=scratch, text=True, encoding="utf-8", capture_output=True,
                                      timeout=90)
            log = directory / "cold_source_preflight.log"
            log.write_text(cold.stdout + cold.stderr, encoding="utf-8")
            require(cold.returncode == 0 and "FINAL_WANG_PAIRED_RATE_PREFLIGHT_OK" in cold.stdout,
                    f"Isolated exact parameter and rate preflight failed. See {log}")
            jobs.append(job)
            receipts[key] = dict(request_id=row["request_id"], input_review=old["input_review"], protected_plan=old["plan"],
                                 reference_endpoints=review["endpoints"], pinned_parent_proof=bind(parent_proof),
                                 source_bundle=bundle, cold_proof=bind(log), kernel=bind(directory/"kernel-metadata.json"))
        jobs_path, state = root / "jobs_manifest.json", root / "deployment.json"
        write_json(jobs_path, dict(schema="parallel_vision_jobs_v1", run_id=run_id, round_id=ROUND, stage=contract.DATA,
                                  raw_human_upload=False, jobs=jobs))
        write_json(state, dict(schema="parallel_vision_deployment_v1", run_id=run_id, jobs_manifest=str(jobs_path),
                               jobs={j["job"]: dict(job=j["job"], ref=j["kernel_slug"], account=j["account"], profile=j["profile"],
                                                   version_number=None, status="PREPARED_NOT_SUBMITTED") for j in jobs}))
        prep_path = root / "preparation.json"
        write_json(prep_path, dict(schema=SCHEMA, status="prepared_not_submitted", run_id=run_id, requests=bind(request_path),
                                  jobs_manifest=bind(jobs_path), state=bind(state), jobs=receipts,
                                  storage_forecast_bytes=reserve, new_remote_submissions=0, raw_human_upload=False))
    return bind(prep_path)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stamp")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(prepare(args.requests, args.output, args.stamp, check_only=args.check_only), indent=2))


if __name__ == "__main__":
    main()
