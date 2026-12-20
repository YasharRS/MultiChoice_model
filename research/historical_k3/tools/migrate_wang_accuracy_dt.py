"""Prepare one local byte-identical owner transfer of a canceled, parent-free t11 pilot."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import re

from tools import kaggle_parallel_vision as kaggle
from tools.deploy_wang_accuracy_dt import encoded
from tools.watch_continuous_wang_hosted import bind, read, require


def prepare(source_path, input_receipt_path, output_root, *, cancellation=None):
    source_pin, receipt_pin = bind(source_path), bind(input_receipt_path)
    source, receipt = read(source_path), read(input_receipt_path)
    original_job = source["job"]
    require(source["schema"] == "wang_accuracy_dt_private_deployment_v1"
            and source["status"] == "exact_private_v1" and source["task"] == "3class"
            and source["submission"]["ref"] == original_job["kernel_slug"]
            and source["submission"]["version_number"] == 1 and source["parents"] == []
            and source["request"]["phase"] == source["phase"]
            and source["request"]["task"] == source["task"]
            and source["request_content_sha256"] == sha256(encoded(source["request"])).hexdigest(),
            "Only the exact parent-free t11 pilot may transfer")
    verified = receipt["remote"]
    alternative = receipt["plan"]
    owner, slug = alternative["dataset"].split("/")
    require(receipt["schema"] == "continuous_wang_hosted_input_stage_v1"
            and receipt["status"] == "verified_private_v1" and alternative["task"] == source["task"]
            and re.fullmatch(r"[a-zA-Z0-9_-]+", owner)
            and owner == alternative["account"] == alternative["profile"] != original_job["account"]
            and alternative["private"] is True and alternative["expected_version"] == 1
            and alternative["handoff"] == source["preflight"]
            and bind(alternative["source"]["path"]) == alternative["source"]
            and verified == dict(dataset=alternative["dataset"], version=1, is_private=True, pages=1, files=1)
            and receipt["readback"] == alternative["file"] == source["original_payload"]
            and alternative["source"]["sha256"] == source["original_payload"]["sha256"],
            "The alternate task-scoped private input must contain the exact sealed pilot bytes")
    observed = Path(source_path).parent / "watch.json"
    watch = read(observed)
    require(watch["ref"] == original_job["kernel_slug"] and watch["version"] == 1
            and watch["status"] == "CANCEL_ACKNOWLEDGED" and watch["available_files"] == 0
            and not watch["published_stage_result"] and not watch["gpu_samples"],
            "Require the old exact pilot canceled with no worker output")
    extra_pin = bind(cancellation) if cancellation is not None else None
    metadata, _, fingerprint = kaggle.prepare_job(original_job)
    require(fingerprint == source["source_fingerprint"] == source["submission"]["source_fingerprint"]
            and bind(source["notebook"]["path"]) == source["notebook"]
            and bind(source["plan"]["path"]) == source["plan"]
            and source["plan"]["sha256"] == source["request"]["paired_plan_sha256"]
            and metadata["dataset_sources"] == [source["dataset"]["ref"]]
            and metadata["kernel_sources"] == [] and metadata["competition_sources"] == [],
            "The notebook bytes, pairing schedule, and previous exact attestation must agree")
    run_dir = Path(output_root).resolve() / owner / original_job["job"]
    deployment = run_dir / "deployment.json"
    run_dir.mkdir(parents=True, exist_ok=True)
    with kaggle.state_lock(deployment):
        if deployment.is_file():
            prior = read(deployment)
            require(prior["migrated_from"] == source_pin and prior["input_receipt"] == receipt_pin
                    and bind(prior["notebook"]["path"]) == prior["notebook"]
                    and bind(prior["plan"]["path"]) == prior["plan"]
                    and kaggle.prepare_job(prior["job"])[2] == fingerprint,
                    "Owner transfer requested again with different custody")
            return deployment
        require({entry.name for entry in run_dir.iterdir()} == {"deployment.json.lock"},
                "Preserve the partially prepared transfer before retrying")
        notebook = run_dir / metadata["code_file"]
        plan = run_dir / "paired_plan.json"
        notebook.write_bytes(Path(source["notebook"]["path"]).read_bytes())
        plan.write_bytes(Path(source["plan"]["path"]).read_bytes())
        pinned_book, pinned_plan = bind(notebook), bind(plan)
        require(pinned_book["sha256"] == source["notebook"]["sha256"]
                and pinned_plan["sha256"] == source["plan"]["sha256"],
                "Notebook and physical pairing schedule must be byte-identical after transfer")
        job = dict(original_job, account=owner, profile=owner, credential_store="os_keychain",
                   kernel_slug=f"{owner}/{original_job['job']}", directory=str(run_dir),
                   expected_input_versions={slug: dict(owner=owner, version=1)})
        updated_metadata = dict(metadata, id=job["kernel_slug"], dataset_sources=[alternative["dataset"]])
        kaggle.write_json(run_dir / "kernel-metadata.json", updated_metadata)
        require(kaggle.prepare_job(job)[2] == fingerprint,
                "Account transfer changed the exact original notebook source fingerprint")
        shadow = run_dir / "canceled_original_watch.json"
        kaggle.write_json(shadow, watch)
        canceled = dict(watch=bind(shadow), official_attestation=extra_pin)
        result = {key: value for key, value in source.items() if key not in {"submission", "error"}}
        result.update(job=job, notebook=pinned_book, plan=pinned_plan,
                      dataset=dict(ref=alternative["dataset"], version=1, is_private=True),
                      status="prepared_local", migrated_from=source_pin, input_receipt=receipt_pin,
                      cancellation=canceled)
        kaggle.write_json(deployment, result)
    return deployment


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--input-receipt", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--cancellation", type=Path)
    args = parser.parse_args()
    print(prepare(args.source, args.input_receipt, args.output_root, cancellation=args.cancellation))


if __name__ == "__main__":
    main()
