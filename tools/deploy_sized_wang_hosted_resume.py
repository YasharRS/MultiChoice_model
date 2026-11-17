"""Prepare or explicitly deploy one verified same-size Wang checkpoint continuation."""

from argparse import ArgumentParser
from pathlib import Path
import json
import re

from tools import kaggle_parallel_vision as kaggle
from tools import watch_sized_wang_hosted as observer
from tools.stage_continuous_wang_inputs import verify_readback
from tools.private_artifact_archive import sdk_types
from tools.watch_continuous_wang_hosted import bind, now, read, require


ROOT = Path(__file__).resolve().parents[1]
REGISTRATION = ROOT / "research/WANG_SIZED_HOSTED_HM_20261117.json"
SCHEMA = "sized_wang_resume_deployment_v1"
MACHINE = "NvidiaTeslaT4"


def authorized_parent(prepared):
    registration = read(REGISTRATION)
    task = prepared["task"]
    parent = prepared["parent_pin"]
    root = (ROOT / registration["work_receipt_root"]).resolve(strict=True)
    record = registration["tasks"][task]["exact_pin_receipt"]
    manifest = root / record["file"]
    require(bind(manifest)["sha256"] == record["sha256"], "Original authorization changed")
    initial = observer.load_pin(manifest, task)
    first = dict(ref=initial["ref"], version=initial["version"], owner=initial["owner"], is_private=True)
    lineage = parent.get("resume_ancestry", [])
    require(parent["owner"] == initial["owner"] == registration["account"]
            and parent["profile"] == initial["profile"] and parent["handoff"] == initial["handoff"]
            and (parent == initial or (lineage and lineage[0] == first)),
            "Use a preserved parent from the authorized sized runs and assigned account")
    terminal_ref = prepared["terminal_receipt"]
    terminal = observer.bound(terminal_ref)
    require(Path(terminal_ref["path"]).resolve().is_relative_to(root)
            and terminal["remote_terminal_status"] == "COMPLETE" and terminal["pin"] == parent,
            "A direct notebook attachment requires the completed exact parent version")
    return root


def verify_prepared_files(prepared, receipt, child_ref):
    task = prepared["task"]
    handoff = prepared["handoff"]
    item = observer.bound(handoff)["tasks"][task]
    parent = prepared["parent_pin"]
    entry = dict(ref=child_ref, version=1, owner=parent["owner"], profile=parent["profile"],
                 dataset=prepared["required_input_dataset"], source_fingerprint=prepared["notebook_fingerprint"],
                 resume_preparation=receipt, parent_kernel_attachment=prepared["required_checkpoint_attachment"])
    observer.check_resume(entry, item, handoff, task, frozenset())
    # Preparation established the numerical checkpoint. Stream its sealed files
    # again without rerunning analyses or expanding a second copy on disk.
    root = Path(prepared["terminal_receipt"]["path"]).parent
    inventory = observer.bound(prepared["source_inventory"])
    for item in inventory["files"]:
        observer.local_receipt(item, root)


def local_plan(resume, output):
    receipt = bind(resume)
    prepared = observer.bound(receipt)
    attestation = prepared.get("mounted_parent_attestation")
    require(isinstance(attestation, dict) and attestation.get("schema") == "sized_wang_mount_sha256_v1"
            and observer.HEX.fullmatch(attestation.get("manifest_sha256", ""))
            and type(attestation.get("file_count")) is int and attestation["file_count"] > 0
            and type(attestation.get("total_bytes")) is int and attestation["total_bytes"] > 0,
            "Continuation requires pre-copy mounted-byte attestation")
    root = authorized_parent(prepared)
    require(output.is_relative_to(root) and output != root, "Use a fresh child directory under the authorized run")
    task, parent = prepared["task"], prepared["required_checkpoint_attachment"]
    owner = parent["owner"]
    model = "t11" if task == "3class" else "w0"
    # The preparation SHA also binds the parent ref, exact version and notebook fingerprint.
    slug = f"{model}-sized-resume-v{parent['version']}-{receipt['sha256'][:16]}"
    dataset = prepared["required_input_dataset"]
    dataset_owner, dataset_slug = dataset["ref"].split("/")
    require(dataset_owner == owner, "Continuation input must remain in the assigned private account")
    ref = f"{owner}/{slug}"
    verify_prepared_files(prepared, receipt, ref)
    frozen = prepared["input_capsule"]
    source = Path(frozen["path"])
    plan = dict(resume=receipt, handoff=prepared["handoff"], task=task, parent=parent,
                parent_source=prepared["parent_pin"]["source_fingerprint"], dataset=dataset,
                payload=dict(remote_name=source.name, bytes=source.stat().st_size, sha256=frozen["sha256"]),
                attestation=attestation, notebook=prepared["notebook"], fingerprint=prepared["notebook_fingerprint"],
                watch_output=str(output / "watch"))
    job = dict(job=slug, task=task, account=owner, profile=prepared["parent_pin"]["profile"], kernel_slug=ref,
               directory=str(output), notebook_sha256=plan["notebook"]["sha256"], expected_version_number=1,
               expected_input_versions={dataset_slug: dict(owner=dataset_owner, version=dataset["version"])})
    metadata = dict(id=ref, title=slug, code_file="continuation.ipynb", language="python", kernel_type="notebook",
                    is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=True, machine_shape=MACHINE,
                    dataset_sources=[dataset["ref"]], kernel_sources=[f"{parent['ref']}/{parent['version']}"],
                    competition_sources=[])
    return plan, job, metadata


def exact_kernel(client, ref, version):
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest

    request = ApiGetKernelRequest()
    request.user_name, request.kernel_slug = ref.split("/")
    request.version_label = f"v{version}"
    response = client.kernels.kernels_api_client.get_kernel(request)
    metadata = response.metadata
    kaggle.normalize_kernel_ref(metadata.ref, ref)
    require(metadata.current_version_number == version and metadata.is_private is True
            and metadata.enable_gpu is True and metadata.enable_tpu is not True and metadata.machine_shape == MACHINE,
            "Server did not return the exact private T4 notebook version")
    return metadata, kaggle.notebook_fingerprint(response.blob.source)


def verify_dataset(client, plan):
    remote = verify_readback(client.datasets.dataset_api_client,
                             dict(dataset=plan["dataset"]["ref"], file=plan["payload"]), sdk_types())
    require(remote["remote"]["version"] == 1 and remote["remote"]["is_private"] is True
            and remote["readback"] == plan["payload"], "The original private v1 input dataset changed")
    return remote


def verify_child(client, plan, job, version):
    require(type(version) is int and version == 1, "A fresh continuation slug requires the exact v1 child")
    metadata, fingerprint = exact_kernel(client, job["kernel_slug"], version)
    parent = plan["parent"]
    attached = list(metadata.kernel_data_sources or ())
    pin = fr"{re.escape(parent['ref'])}/(?:versions/)?v?{parent['version']}"
    require(len(attached) == 1 and re.fullmatch(pin, attached[0]),
            "Server did not attest the explicit parent notebook version")
    datasets = list(metadata.dataset_data_sources or ())
    dataset = re.escape(plan["dataset"]["ref"])
    require(fingerprint == plan["fingerprint"] and len(datasets) == 1
            and re.fullmatch(fr"{dataset}(?:/(?:versions/)?1)?", datasets[0])
            and not metadata.competition_data_sources and not metadata.model_data_sources,
            "The saved child source or its private attachments changed")
    return dict(ref=job["kernel_slug"], version=version, owner=job["account"], profile=job["profile"],
                private_gpu=True, dataset=plan["dataset"], source_fingerprint=fingerprint,
                resume_preparation=plan["resume"], parent_kernel_attachment=parent)


def preflight(plan, job, path):
    parent = plan["parent"]
    with kaggle.account_client(job) as client:
        _, fingerprint = exact_kernel(client, parent["ref"], parent["version"])
        status = kaggle.status_request(client, dict(job, kernel_slug=parent["ref"]), parent["version"])
        require(fingerprint == plan["parent_source"] and status["status"] == "COMPLETE",
                "Parent source differs or its exact completed version is no longer attachable")
        dataset = verify_dataset(client, plan)
        quota = client.kernels.kernels_api_client.get_accelerator_quota_statistics().gpu_quota
        require(quota is not None and quota.total_time_allowed is not None and quota.time_used is not None,
                "Available GPU quota could not be verified")
        remaining = (quota.total_time_allowed - quota.time_used).total_seconds()
        require(remaining > 0, "The assigned account has no GPU quota")
    kaggle.write_json(path, dict(parent_status=status, input_dataset=dataset, gpu_seconds_remaining=remaining))


def deployed_child(plan, job, journal, result, *, submit):
    intent_path = journal.parent / "submission_intents" / f"{job['job']}.json"
    if "submission" in result:
        return result["submission"]["version_number"]
    if intent_path.exists():
        intent = read(intent_path)
        require(intent.get("job") == job["job"] and intent.get("phase") in {"save_attempted", "resolved"}
                and observer.HEX.fullmatch(intent.get("request_sha256", ""))
                and (intent.get("source_fingerprint", plan["fingerprint"]) == plan["fingerprint"]),
                "Existing save intent does not bind this exact continuation")
        with kaggle.account_client(job) as client:
            existing = kaggle.get_existing(client, job)
            require(existing is not None, "The attempted child is not visible yet. Reconcile without resubmitting.")
            version = existing.metadata.current_version_number
            verify_child(client, plan, job, version)
        result["submission"] = dict(ref=job["kernel_slug"], version_number=version, reconciled=True)
        kaggle.write_json(journal, result)
        return version
    if not submit:
        return None
    preflight(plan, job, journal.parent / "preflight.json")
    with kaggle.account_client(job) as client:
        require(kaggle.get_existing(client, job) is None, "A preexisting child lacks this deployment's durable intent")
    submitted = kaggle.submit_one(job, {}, journal)
    require(submitted["ref"] == job["kernel_slug"] and submitted["source_fingerprint"] == plan["fingerprint"]
            and observer.HEX.fullmatch(submitted.get("request_sha256", "")),
            "Submission response lacks the sealed child source and durable save intent")
    result["submission"] = submitted
    kaggle.write_json(journal, result)
    return submitted["version_number"]


def run(resume, output, *, submit=False, reconcile=False):
    require(not (submit and reconcile), "Choose submission or read-only remote reconciliation")
    output = Path(output).resolve()
    plan, job, metadata = local_plan(resume, output)
    journal = output / "deployment.json"
    with kaggle.state_lock(Path(plan["handoff"]["path"]).parent / "sized_resume_locks" / job["job"]), kaggle.state_lock(journal):
        initial = dict(schema=SCHEMA, plan=plan, job=job, status="prepared_offline")
        if journal.exists():
            result = read(journal)
            require(all(result.get(key) == initial[key] for key in ("schema", "plan", "job")),
                    "Deployment directory already belongs to another exact attempt")
        else:
            require(set(output.iterdir()) == {journal.with_suffix(".json.lock")}, "Use a fresh deployment directory")
            (output / metadata["code_file"]).write_bytes(Path(plan["notebook"]["path"]).read_bytes())
            kaggle.write_json(output / "kernel-metadata.json", metadata)
            result = initial
            kaggle.write_json(journal, result)
        actual, _, fingerprint = kaggle.prepare_job(job)
        require(actual == metadata and fingerprint == plan["fingerprint"], "Local prepared continuation changed")
        if "observer_pin" in result:
            file = result["observer_pin"]
            require(bind(file["path"]) == file, "Saved observer pin changed")
            observer.load_pin(file["path"], plan["task"])
            return result
        if not (submit or reconcile):
            return result
        try:
            version = deployed_child(plan, job, journal, result, submit=submit)
            if version is None:
                return result
            with kaggle.account_client(job) as client:
                entry = verify_child(client, plan, job, version)
            document = dict(schema=observer.MANIFEST_SCHEMA, handoff=plan["handoff"], pins={plan["task"]: entry})
            file = output / f"exact_pin_{plan['task']}.json"
            if not file.exists():
                # Validate first while the manifest has a private, unadvertised staging name.
                stage = output / (file.stem + ".pending.json")
                kaggle.write_json(stage, document)
                observer.load_pin(stage, plan["task"])
                stage.rename(file)
            require(read(file) == document, "An existing observer pin differs from the exact server evidence")
            observer.load_pin(file, plan["task"])
            result.pop("error", None)
            result.update(status="exact_child_verified", observer_pin=bind(file), checked_at=now().isoformat())
        except Exception as exc:
            result.update(status="requires_reconciliation", error=kaggle.error_info(exc), checked_at=now().isoformat())
        kaggle.write_json(journal, result)
        return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--resume", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--submit", action="store_true")
    action.add_argument("--reconcile", action="store_true")
    try:
        report = run(**vars(parser.parse_args()))
    except Exception as exc:
        parser.exit(1, kaggle.safe_message(exc) + "\n")
    print(json.dumps({key: report[key] for key in ("status", "observer_pin", "error") if key in report}))
    return int(report["status"] == "requires_reconciliation")


if __name__ == "__main__":
    raise SystemExit(main())
