"""Build, launch and preserve exact private 500 ms full-Wang measurements."""

from argparse import ArgumentParser
from base64 import b64encode
from hashlib import sha256
from pathlib import Path
from shutil import disk_usage
from zipfile import ZipFile
import json
import re
import time
from zlib import compress

import nbformat

from tools import kaggle_parallel_vision as kaggle
from tools.watch_continuous_wang_hosted import bind, read, read_log_signals, require


ROOT = Path(__file__).resolve().parents[1]
ACCOUNT = "hmohammadi03"
THRESHOLDS = [20.0, 22.5, 25.0, 27.5, 30.0]
MACHINE = "NvidiaTeslaT4"
TASKS = {"3class": "t11", "4class": "w0"}
CUSTODY_ROOT = ROOT.parent / "work/continuous_wang_20261116_v50/sized_wang_hosted_hm_01"
NATIVE_FILES = (
    "decision/config.py", "decision/synaptic_precision_graph.py", "decision/sized_kinetic_validation.py",
    "behavioral/research/roshan_native_protocol.py", "behavioral/research/wang_accuracy_dt_stage.py",
    "behavioral/research/control_eligibility.py",
    "tools/final_wang_kaggle_gpu.py", "tools/staged_wang_native_runner.py", "tools/accuracy_dt_wang_hosted_entry.py",
    "tools/wang_staged_cache.py",
)
OUTPUT_PRIORITY = (
    "wang_fit/source_identity.json", "wang_fit/progress.json", "wang_fit/stage_result.json",
    "wang_fit/native_stage_measurements.json", "wang_fit/technical_failure.json",
)


def checked(receipt):
    require(bind(receipt["path"]) == receipt, "Local sealed study evidence changed")
    return read(receipt["path"])


def exact_version(doc):
    job, submission = doc["job"], doc["submission"]
    version = submission["version_number"]
    require(type(version) is int and version >= 1 and version == job["expected_version_number"],
            "The official version must equal the locally pinned version")
    if version == 1:
        require(doc["status"] == "exact_private_v1", "Require the original private version 1 attestation")
        return version
    original = checked(doc["adopted_from"])
    proof = doc["official_attestation"]
    require(doc["status"] == "exact_private_manual_version" and exact_version(original) == 1
            and proof["ref"] == job["kernel_slug"] == original["job"]["kernel_slug"]
            and proof["version_number"] == version and proof["checked_at"] == submission["checked_at"]
            and proof["source_fingerprint"] == doc["source_fingerprint"]
            and proof["is_private"] is True and proof["machine_shape"] == MACHINE
            and set(proof["earlier_statuses"]) == {str(n) for n in range(1, version)}
            and all(value in kaggle.TERMINAL for value in proof["earlier_statuses"].values()),
            "Require exact server attestation and terminal predecessor versions")
    require(all(doc[field] == original[field] for field in (
        "task", "phase", "preflight", "dataset", "original_payload", "notebook", "plan",
        "request_content_sha256", "package_sha256", "request", "parents", "source_fingerprint",
    )) and job == {**original["job"], "expected_version_number": version},
            "Manually saved version must reproduce the original deployment")
    return version


def encoded(data):
    return json.dumps(data, sort_keys=True, allow_nan=False).encode()


def notebook(path, payload, overlays, task, geometry):
    from tools import build_final_wang_kaggle_notebooks as bootstrap
    from tools import build_sized_wang_notebooks as sized

    file_hashes = {name: sha256(data).hexdigest() for name, data in overlays.items()}
    package = sha256(encoded(dict(base_sha256=payload["sha256"], overlay_sha256=file_hashes))).hexdigest()
    body = bootstrap.BOOT
    marker = '        path = code / name'
    require(body.count(marker) == 1, "Kaggle extraction guard changed")
    body = body.replace(marker, '        if name in ("objective_summary.json", "hosted_study.json"):\n'
                                '            continue\n' + marker, 1)
    marker = 'nvcc = subprocess.run(["nvcc", "--version"]'
    require(body.count(marker) == 1, "CUDA setup boundary changed")
    install = sized.INSTALL_OVERLAY.replace("from base64 import b64decode",
            "from base64 import b64decode\nfrom zlib import decompress")
    install = install.replace("b64decode(payload, validate=True)", "decompress(b64decode(payload, validate=True))")
    body = body.replace(marker, install + "\n" + marker, 1)
    body = body.replace('"wang-source-" + PAYLOAD_SHA256[:16]', '"wang-dt-source-" + PACKAGE_SHA256[:16]', 1)
    body = body.replace("from tools import final_wang_kaggle_entry as hosted",
                        "from tools import accuracy_dt_wang_hosted_entry as hosted", 1)
    body = body.replace("package_sha256=PAYLOAD_SHA256)", "package_sha256=PACKAGE_SHA256)", 1)
    body = body.replace('    copytree(old, output)', '''    recovered = json.loads((old / "source_identity.json").read_text())
    if (recovered["package_sha256"] != PACKAGE_SHA256 or recovered["task"] != TASK
            or recovered["geometry_sha256"] != GEOMETRY_SHA256):
        raise ValueError("Checkpoint belongs to another exact staged Wang request")
    copytree(old, output)''', 1)
    source = (f"PAYLOAD = {Path(payload['path']).name!r}\nPAYLOAD_SHA256 = {payload['sha256']!r}\n"
              f"RESUME_FROM = ''\nTASK = {task!r}\nGEOMETRY_SHA256 = {geometry['geometry_sha256']!r}\n"
              f"PACKAGE_SHA256 = {package!r}\nOVERLAY_SHA256 = {file_hashes!r}\n"
              f"OVERLAY = {{\n"
              + "".join(f"    {name!r}: {b64encode(compress(data, 9)).decode()!r},\n" for name, data in overlays.items())
              + "}\n" + bootstrap.with_cuda_setup(body))
    compile(source, path.name, "exec")
    book = nbformat.v4.new_notebook(
        cells=[nbformat.v4.new_markdown_cell(f"# {TASKS[task]} · 500 ms native Wang · accuracy and DT"),
               nbformat.v4.new_code_cell(source)],
        metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python")))
    nbformat.validate(book)
    with path.open("x", encoding="utf-8") as out:
        nbformat.write(book, out)
    return package, bind(path)


def original_data(task, capsule, input_route=None):
    source = input_route or CUSTODY_ROOT / f"input_{task}.json"
    inputs = checked(bind(source))
    require(inputs["status"] == "verified_private_v1", "Original private inputs are not verified")
    data = inputs["plan"]
    owner = data["account"]
    require(data["task"] == task and data["dataset"].split("/")[0] == owner and data["source"] == capsule
            and data["file"]["sha256"] == capsule["sha256"] and inputs["readback"] == data["file"]
            and inputs["remote"] == dict(dataset=data["dataset"], version=1, is_private=True, pages=1, files=1),
            "Frozen evidence differs from its private bytes")
    auth = dict(account=owner, profile=data["profile"])
    if data.get("credential_store"):
        auth["credential_store"] = data["credential_store"]
    elif input_route is None and owner == ACCOUNT:
        auth["credential_store"] = "os_keychain"
    return {"ref": data["dataset"], "version": 1, "is_private": True}, data["file"], auth


def result_receipt(task, job, state):
    return dict(ref=job["kernel_slug"], version=state["version_number"], owner=job["account"], job=job["job"])


def caches(candidate_review_paths, task, registration, compact, base, trials, phase, owner=ACCOUNT):
    from behavioral.research.wang_accuracy_dt_stage import activity_identity, phase_batches
    from tools.wang_staged_cache import SCHEMA

    expected = {}
    for trial in trials:
        physical = activity_identity(trial["parameters"], base["geometry"], base["native_protocol"],
                                     compact["phase_manifest_sha256"])
        expected[physical] = set(trial["repeat_ids"])
    parents = {}
    for proof_path in candidate_review_paths:
        record = checked(bind(proof_path))
        require(record["task"] == task and record["registration"] == registration,
                "Cache recovery must come from the same exact native study")
        deployment = checked(record["requests"])
        version = exact_version(deployment)
        require(checked(deployment["plan"]) == compact,
                "Cache recovery lost the exact private owner or compact layout")
        if deployment["job"]["account"] != owner:
            continue
        relevant = set()
        for pin in record["banks"]:
            bank = checked(pin)
            identity = bank["physical_trial_identity"]
            if identity in expected:
                relevant.update(f"native/trials/{identity}/repeat-{repeat:02d}/"
                                for repeat in expected[identity].intersection(bank["repeat_ids"]))
        if not relevant:
            continue
        prior = checked(record["inventory"])
        ref = deployment["job"]["kernel_slug"]
        require(prior["session_status"] == "COMPLETE" and prior["backup_complete"] is True
                and prior["ref"] == ref and prior["version_number"] == version, "Require complete exact parent output")
        files = []
        for row in prior["files"]:
            if not row["name"].startswith("wang_fit/"):
                continue
            name = row["name"].removeprefix("wang_fit/")
            if not name.startswith("native/sessions/") and not any(name.startswith(stem) for stem in relevant):
                continue
            match = re.search(r"/batch-(\d+)/", name)
            if match and int(match[1]) >= phase_batches(compact, phase):
                continue
            require(row["backup_status"] in {"downloaded", "verified"} and row["currently_published"],
                    "Cache member is not in the verified exact private inventory")
            files.append(dict(name=name, bytes=row["downloaded_bytes"], sha256=row["sha256"]))
        if files:
            parent = dict(ref=ref, version=version, files=files)
            require(ref not in parents or parents[ref] == parent, "Conflicting artifacts from versions of one parent")
            parents[ref] = parent
    return dict(schema=SCHEMA, parents=list(parents.values()))


def build(preflight, task, root, *, phase="train_full", trials=None, cache_reviews=(), input_route=None):
    from behavioral.research.wang_accuracy_dt_stage import compact_plan

    preflight = bind(preflight)
    prepared = checked(preflight)
    registration = prepared["registration"]
    base = checked(registration)["tasks"][task]
    capsule = base["capsule"]
    require(bind(capsule["path"]) == capsule, "The frozen native input changed")
    dataset, payload, auth = original_data(task, capsule, input_route)
    owner = auth["account"]
    with ZipFile(capsule["path"]) as archive:
        original_plan = json.loads(archive.read("paired_plan.json"))
    job_config = checked(prepared["files"][task]["native_job"])
    compact = compact_plan(original_plan, task, base["split"], registration["sha256"])
    compact_bytes = encoded(compact)
    trials = trials or [dict(id="center", parameters=base["geometry"]["center"],
                               repeat_ids=[0], threshold_hz=25.0, thresholds_hz=THRESHOLDS)]
    request = dict(schema="wang_accuracy_dt_native_requests_v1", task=task,
                   registration=registration, phase=phase, trials=trials,
                   paired_plan_sha256=sha256(compact_bytes).hexdigest())
    overlays = {name: (ROOT / name).read_bytes() for name in NATIVE_FILES}
    for name, data in overlays.items():
        compile(data, name, "exec")
    overlays.update({"base_job.json": encoded(job_config), "paired_plan.json": compact_bytes,
                     "accuracy_dt_native_request.json": encoded(request)})
    parents = caches(cache_reviews, task, registration, compact, base, trials, phase, owner) if cache_reviews else {"parents": []}
    if parents["parents"]:
        overlays["import_native_cache.json"] = encoded(parents)

    incarnation = sha256(encoded(dict(encoding="zlib_v1", overlay={name: sha256(data).hexdigest() for name, data in overlays.items()}))).hexdigest()
    job_slug = f"{TASKS[task]}-wang500-{phase.replace('_','-')}-{incarnation[:12]}"
    root.mkdir(parents=True, exist_ok=True)
    run_dir = (root if input_route is None else root / owner) / job_slug
    run_dir.mkdir(parents=True, exist_ok=True)
    with kaggle.state_lock(run_dir / "deployment.json"):
        deploy = run_dir / "deployment.json"
        if deploy.is_file():
            old = checked(bind(deploy))
            require(old["request_content_sha256"] == sha256(encoded(request)).hexdigest()
                    and checked(old["plan"]) == compact and old["phase"] == phase and old["dataset"] == dataset
                    and bind(old["notebook"]["path"]) == old["notebook"],
                    "Deployment directory belongs to a different request")
            return deploy
        require(set(p.name for p in run_dir.iterdir()) == {"deployment.json.lock"},
                "Partial build exists at this deployment path")
        plan_file = run_dir / "paired_plan.json"
        plan_file.write_bytes(compact_bytes)
        package, book = notebook(run_dir / "fit.ipynb", capsule, overlays, task, base["geometry"])
        slug = dataset["ref"].split("/")[1]
        job = dict(job=job_slug, task=task, **auth,
                   kernel_slug=f"{owner}/{job_slug}", directory=str(run_dir.resolve()),
                   notebook_sha256=book["sha256"], expected_version_number=1,
                   expected_input_versions={slug: dict(owner=owner, version=1)})
        meta = dict(id=job["kernel_slug"], title=job_slug, code_file="fit.ipynb", language="python",
                    kernel_type="notebook", is_private=True, enable_gpu=True, enable_tpu=False,
                    enable_internet=True, machine_shape=MACHINE, dataset_sources=[dataset["ref"]],
                    kernel_sources=[f"{p['ref']}/{p['version']}" for p in parents["parents"]], competition_sources=[])
        kaggle.write_json(run_dir / "kernel-metadata.json", meta)
        _, source, fingerprint = kaggle.prepare_job(job)
        require(len(source.encode("utf-8")) < 1_000_000, "The notebook exceeds Kaggle's one-megabyte source limit")
        kaggle.write_json(deploy, dict(schema="wang_accuracy_dt_private_deployment_v1", task=task, phase=phase,
            preflight=preflight, dataset=dataset, original_payload=payload, job=job, notebook=book, plan=bind(plan_file),
            request_content_sha256=sha256(encoded(request)).hexdigest(), package_sha256=package,
            request=request, parents=[{k: v for k, v in p.items() if k != "files"} for p in parents["parents"]],
            source_fingerprint=fingerprint, status="prepared_local"))
    return deploy


def remote_preflight(doc):
    from tools.private_artifact_archive import sdk_types
    from tools.stage_continuous_wang_inputs import verify_readback

    job, dataset = doc["job"], doc["dataset"]
    with kaggle.account_client(job, timeout=(12, 30)) as client:
        result = verify_readback(client.datasets.dataset_api_client,
                                 dict(dataset=dataset["ref"], file=doc["original_payload"]), sdk_types())
        require(result["remote"]["version"] == 1 and result["remote"]["is_private"] is True
                and result["readback"] == doc["original_payload"], "Private version 1 sensory capsule changed")
        quota = client.kernels.kernels_api_client.get_accelerator_quota_statistics().gpu_quota
        require(quota is not None and quota.total_time_allowed is not None and quota.time_used is not None,
                "The account's GPU quota could not be verified")
        remaining = (quota.total_time_allowed - quota.time_used).total_seconds()
        require(remaining > 0, "No GPU quota is available")
    return dict(gpu_seconds_remaining=remaining, private_inputs=result)


def attest_parent_sources(client, job, parents, attached):
    from tools.deploy_sized_wang_hosted_resume import exact_kernel

    require(len(attached) == len(parents) and len(set(attached)) == len(attached),
            "The attached parent notebook set differs from the verified request")
    verified = []
    for parent in parents:
        ref, version = parent["ref"], parent["version"]
        pinned = fr"{re.escape(ref)}/(?:versions/)?v?{version}"
        matches = [name for name in attached if name == ref or re.fullmatch(pinned, name)]
        require(len(matches) == 1 and ref.split("/")[0] == job["account"]
                and type(version) is int and version > 0,
                "Expected one exact same-owner parent notebook attachment")
        server_ref = matches[0]
        proof = dict(ref=ref, version=version, server_ref=server_ref, resolution="explicit_version")
        if server_ref == ref:
            # Kaggle can normalize a requested versioned input to its bare slug.
            # A bare alias is usable only while it resolves to the exact private
            # completed version. The worker and reviewer also hash all cache files.
            parent_job = dict(job, kernel_slug=ref)
            latest = kaggle.get_existing(client, parent_job)
            require(latest is not None and latest.metadata.is_private is True
                    and latest.metadata.current_version_number == version,
                    "An unversioned parent alias does not resolve to the exact private version")
            kaggle.normalize_kernel_ref(latest.metadata.ref, ref)
            exact, fingerprint = exact_kernel(client, ref, version)
            require(exact.id == latest.metadata.id
                    and fingerprint == kaggle.notebook_fingerprint(latest.blob.source),
                    "Exact and unversioned parent source reads differ")
            status = kaggle.status_request(client, parent_job, version)
            require(status["status"] == "COMPLETE", "Parent cache source is not the exact completed run")
            proof.update(resolution="current_exact_private_complete", source_fingerprint=fingerprint,
                         checked_at=status["checked_at"])
        verified.append(proof)
    require(len({row["server_ref"] for row in verified}) == len(attached),
            "Repeated parent notebook identity")
    return verified


def check_exact_source(client, doc, version):
    from tools.deploy_sized_wang_hosted_resume import exact_kernel

    job = doc["job"]
    metadata, fingerprint = exact_kernel(client, job["kernel_slug"], version)
    pin = re.escape(doc["dataset"]["ref"])
    attached = list(metadata.kernel_data_sources or ())
    require(fingerprint == doc["source_fingerprint"]
            and len(metadata.dataset_data_sources) == 1
            and re.fullmatch(fr"{pin}(?:/(?:versions/)?1)?", metadata.dataset_data_sources[0])
            and not metadata.competition_data_sources
            and not metadata.model_data_sources,
            "Official metadata does not match the submitted source or private inputs")
    parent_sources = attest_parent_sources(client, job, doc.get("parents", []), attached)
    return dict(ref=job["kernel_slug"], version_number=version, source_fingerprint=fingerprint,
                is_private=metadata.is_private, machine_shape=metadata.machine_shape, parent_sources=parent_sources)


def check_exact(doc, state):
    job = doc["job"]
    require(state["version_number"] == 1, "A fresh request must be served at version 1")
    with kaggle.account_client(job, timeout=(10, 30)) as client:
        proof = check_exact_source(client, doc, 1)
        return dict(kaggle.status_request(client, job, 1), parent_sources=proof["parent_sources"])


def adopt(deploy, version, output):
    original = bind(deploy)
    doc = checked(original)
    require(version > 1 and exact_version(doc) == 1 and doc["job"]["account"] == ACCOUNT,
            "Adoption must start from the original private submission on the assigned account")
    job = doc["job"]
    with kaggle.state_lock(output):
        if output.is_file():
            saved = checked(bind(output))
            require(saved.get("adopted_from") == original and exact_version(saved) == version,
                    "This path already belongs to another adopted version")
            return saved
        with kaggle.account_client(job, timeout=(10, 30)) as client:
            current = kaggle.get_existing(client, job)
            require(current.metadata.current_version_number == version, "Only adopt the current official version")
            proof = check_exact_source(client, doc, version)
            earlier = {str(n): kaggle.status_request(client, job, n)["status"] for n in range(1, version)}
            status = kaggle.status_request(client, job, version)
        saved = dict(doc, job={**job, "expected_version_number": version},
                     status="exact_private_manual_version", adopted_from=original,
                     official_attestation=dict(proof, earlier_statuses=earlier, checked_at=status["checked_at"]),
                     submission=dict(status, ref=job["kernel_slug"], version_number=version))
        exact_version(saved)
        kaggle.write_json(output, saved)
        return saved


def submit(deploy):
    with kaggle.state_lock(deploy):
        doc = checked(bind(deploy))
        job = doc["job"]
        require(job["expected_version_number"] == 1 and "adopted_from" not in doc,
                "A manually saved version must only be observed")
        _, _, fingerprint = kaggle.prepare_job(job)
        require(fingerprint == doc["source_fingerprint"], "Local notebook changed since preparation")
        if "submission" not in doc:
            intent = deploy.parent / "submission_intents" / f"{job['job']}.json"
            if not intent.is_file():
                require(disk_usage(deploy.parent).free > 256 * 2**20,
                        "Local disk cannot hold both reference backups and reserve")
                result = remote_preflight(doc)
                kaggle.write_json(deploy.parent / "remote_preflight.json", result)
            try:
                doc["submission"] = kaggle.submit_one(job, {}, deploy)
                kaggle.write_json(deploy, doc)
            except Exception as exc:
                doc.update(status="requires_submission_reconciliation", error=kaggle.error_info(exc))
                kaggle.write_json(deploy, doc)
                raise
        status = check_exact(doc, doc["submission"])
        doc["submission"].update(status)
        doc.update(status="exact_private_v1", error=None)
        kaggle.write_json(deploy, doc)
        return doc


def observe(deploy):
    from tools.backup_vision_outputs import one as backup

    doc = checked(bind(deploy))
    version = exact_version(doc)
    job = doc["job"]
    with kaggle.state_lock(deploy.parent / "observer"):
        saved = dict(doc["submission"])
        with kaggle.account_client(job, timeout=(10, 30)) as client:
            saved.update(kaggle.status_request(client, job, saved["version_number"]))
        inventory = backup(job, saved, deploy.parent, canonical_outputs_only=True,
                           recorded_terminal=version == 1 and saved["status"] in kaggle.TERMINAL,
                           priority_names=OUTPUT_PRIORITY)
        if version > 1 and inventory.get("listing_stale") is False:
            saved.update(status=inventory["session_status"], checked_at=inventory["checked_at"])
        samples, _ = read_log_signals(inventory, deploy.parent, doc["task"], job["kernel_slug"], saved["version_number"])
        data = dict(**result_receipt(doc["task"], job, saved), status=saved["status"],
                    checked_at=saved["checked_at"], inventory=inventory["inventory_path"],
                    available_files=inventory.get("available_files"),
                    downloaded_files=inventory.get("downloaded_files"),
                    backup_complete=inventory["backup_complete"], gpu_samples=samples,
                    inventory_status=inventory["status"], backup_error=inventory.get("error"),
                    published_stage_result=any(row["name"] == "wang_fit/stage_result.json"
                        and row.get("backup_status") in {"downloaded", "verified"} for row in inventory["files"]))
        kaggle.write_json(deploy.parent / "watch.json", data)
        return data


def main():
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare")
    prepare.add_argument("--preflight", type=Path, required=True)
    prepare.add_argument("--task", choices=TASKS, required=True)
    prepare.add_argument("--root", type=Path, required=True)
    prepare.add_argument("--phase", default="train_full")
    prepare.add_argument("--trials", type=Path)
    prepare.add_argument("--cache-reviews", type=Path, nargs="*", default=())
    prepare.add_argument("--input-route", type=Path)
    for name in ("submit", "observe"):
        item = sub.add_parser(name)
        item.add_argument("deployment", type=Path)
    manual = sub.add_parser("adopt")
    manual.add_argument("deployment", type=Path)
    manual.add_argument("--version", type=int, required=True)
    manual.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        trials = checked(bind(args.trials)) if args.trials else None
        print(build(args.preflight, args.task, args.root.resolve(), phase=args.phase, trials=trials,
                    cache_reviews=args.cache_reviews, input_route=args.input_route))
    elif args.command == "submit":
        data = submit(args.deployment)
        print(json.dumps(data["submission"]), flush=True)
    elif args.command == "adopt":
        data = adopt(args.deployment, args.version, args.output.resolve())
        print(json.dumps(data["submission"]), flush=True)
    else:
        print(json.dumps(observe(args.deployment)), flush=True)


if __name__ == "__main__":
    main()
