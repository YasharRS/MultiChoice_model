"""Prepare an offline continuation from one fully preserved, explicitly paused sized Wang save."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory, gettempdir
from zipfile import ZipFile

from tools import continuous_wang_hosted_loop as optimization
from tools import final_wang_kaggle_loop as prior
from tools import watch_sized_wang_hosted as observer
from tools.final_wang_kaggle_gpu import batch_identity, coverage, trial_identity
from tools.kaggle_parallel_vision import notebook_fingerprint, state_lock
from tools.prepare_continuous_wang_hosted_resume import patch_notebook, validate_mount
from tools.propose_final_wang_fit import bind, checked, read, require, save
from tools.sized_wang_mount_attestation import inventory_attestation, patch_source
from tools.vision_artifacts import _io_path
from tools.windows_artifact_inventory import WindowsArtifactInventory


SCHEMA = "sized_wang_hosted_resume_preparation_v1"
CENTER = "wang_fit/center_reference.json"
OPTIMIZER = "wang_fit/optimization/checkpoint.json"
IDENTITY = "wang_fit/source_identity.json"
PAUSE = "wang_fit/paused_checkpoint.json"
PROGRESS = "wang_fit/progress.json"
TERMINAL_ONLY = ("COMPLETE", "CANCEL_ACKNOWLEDGED")
CLOSED_OUTPUTS = {"wang_fit/center_refusal.json", "wang_fit/final_result.json",
                  "wang_fit/release_sha256.json", "wang_fit/optimized_wang_parameters.json",
                  "wang_fit/optimization/final_result.json"}


def receipt(archive, name):
    require(name in archive.verified, f"Missing exact archived checkpoint bytes: {name}")
    return observer.local_receipt(archive.files[name], archive.path.parent)


def saved_optimizer(archive, pin, identity):
    center = read(archive.verified[CENTER])
    task, package = pin["task"], pin["package_sha256"]
    center_parameters = identity["center"]
    require(center["schema"] == "sized_wang_measured_reference_v1" and center["identity"] == identity
            and center["same_sized_geometry"] is True and center["repeat_ids"] == list(prior.R10)
            and center["native_paths"] == (540 if task == "3class" else 720) * len(prior.R10),
            "The preserved optimizer is missing its measured sized R10 reference")
    state = read(archive.verified[OPTIMIZER])
    require(state["schema"] == optimization.SCHEMA and state["task"] == task and state["incarnation"] == package
            and state["final"] is None, "An accepted or unrelated optimizer cannot continue")
    baseline_r10 = center["reference_R10"]
    first = center["reference_R1"]
    require(not baseline_r10["reference_acceptance_thresholds_met"],
            "The preserved sized center already passed")
    spec = prior.digest(dict(task=task, incarnation=package, center=center_parameters,
        initial=[dict(parameters=center_parameters, score=first)], baseline_R10=baseline_r10,
        guide=center["repeat_variability_guide"], reservations=[],
        nominal_observations=[dict(parameters=center_parameters, passed=True)], archived_R3_resolved=[]))
    require(state["specification"] == spec, "Optimizer specification differs from its frozen sized reference")
    # Only hard-link small evaluator JSONs for the original verifier's path-based API.
    temporary = min((archive.path.parent, Path(gettempdir()).resolve()), key=lambda path: len(str(path))
                    if path.drive == archive.path.drive else float("inf"))
    with TemporaryDirectory(dir=temporary, prefix="sized_eval_check_") as scratch:
        work = Path(scratch)
        folder = work / "evaluations"
        folder.mkdir()
        prefix = "wang_fit/optimization/evaluations/"
        for name, path in archive.verified.items():
            if name.startswith(prefix):
                rel = name.removeprefix(prefix)
                require(re.fullmatch(r"[0-9a-f]{64}\.json", rel), "Unknown archived evaluator file name")
                os.link(path, _io_path(folder / rel))
        optimization.verify_checkpoint(state, work, task)
        pending = state["pending"]
        if pending is not None and pending["repeat_ids"] == list(prior.R10):
            score = prior._evaluation_path(state, work, pending["parameters"], prior.R10, False)
            if score.is_file():
                verified = prior._normalize(read(score), pending["parameters"], prior.R10, task)
                require(not optimization.accepted_r10(verified), "An already accepted R10 cannot continue")
    return pending


def measured_center_progress(archive, item):
    geometry = item["geometry"]
    center = geometry["center"]
    identity = trial_identity(center, geometry)
    with ZipFile(item["input_capsule"]["path"]) as capsule:
        repeats = json.loads(capsule.read("paired_plan.json"))["repeats"]
    coverage(repeats, geometry["task"])
    pattern = re.compile(rf"wang_fit/native/trials/{identity}/repeat-(\d{{2}})/batch-(\d{{4}})/verified\.json")
    progress = 0
    for name, local in archive.verified.items():
        match = pattern.fullmatch(name)
        if match is None:
            continue
        repeat, batch = map(int, match.groups())
        require(0 <= repeat < len(repeats) and 0 <= batch < len(repeats[repeat]["batches"]),
                "Sized center batch is outside the original frozen plan")
        plan = repeats[repeat]
        proof = read(local)
        slots = list(range(20))
        expect = batch_identity("data", plan["batches"][batch], center, plan["seed"], slots, geometry)
        attempt = proof["activity"]
        require(re.fullmatch(r"attempt-[0-9a-f]{32}/activity\.npz", attempt)
                and proof["key"] == expect and proof["geometry_sha256"] == geometry["geometry_sha256"]
                and proof["total_neurons"] == geometry["total_neurons"] and proof["native_end"] > proof["native_start"],
                "Archived sized center activity does not bind the geometry and physical stream")
        prefix = name.removesuffix("verified.json")
        native = archive.files.get(prefix + attempt, {})
        argument = archive.files.get(prefix + attempt.removesuffix("activity.npz") + "runtime_arguments.json", {})
        require(native.get("sha256") == proof["activity_sha256"]
                and argument.get("sha256") == proof["argument_receipt_sha256"],
                "Archived sized center batch is missing its raw activity or parameter receipt")
        progress += 1
    require(progress > 0, "No measured same-geometry image batch is available to resume")
    return progress


def verify_terminal(terminal_path, *, include_mount_attestation=True):
    terminal_ref = bind(terminal_path)
    terminal = checked(terminal_ref)
    require(Path(terminal_ref["path"]).name == "terminal_receipt.json"
            and terminal["schema"] == observer.TERMINAL_SCHEMA and terminal["artifacts_complete"] is True
            and terminal.get("scientific_acceptance_verified") is not True
            and terminal["remote_terminal_status"] in TERMINAL_ONLY and terminal["file_count"] > 0,
            "Need an exact stopped version with its full published output preserved")
    pin = terminal["pin"]
    require(observer.load_pin(pin["manifest"]["path"], pin["task"]) == pin,
            "Terminal proof is not bound to its immutable exact private notebook pin")
    handoff = checked(pin["handoff"])
    item = handoff["tasks"][pin["task"]]
    inventory = terminal["inventory"]
    output = Path(terminal_ref["path"]).parent
    require(Path(inventory["path"]).parent == output
            and Path(inventory["path"]).name == f"terminal_inventory_{inventory['sha256']}.json",
            "Use the sealed inventory scoped to this exact terminal receipt")
    contents = checked(inventory)
    observer.inventory_identity(contents, pin)
    require(contents["session_status"] == terminal["remote_terminal_status"]
            and contents["backup_complete"] is True and contents["listing_stale"] is False
            and terminal["file_count"] == contents["available_files"] == contents["downloaded_files"]
            == len(contents["files"]) and all(file["currently_published"] for file in contents["files"]),
            "The terminal inventory is incomplete, stale or belongs to another run")
    job = dict(job=contents["job"], account=pin["owner"], kernel_slug=pin["ref"])
    archive = WindowsArtifactInventory(inventory["path"], job, dict(version_number=pin["version"]), output)
    require(not archive.unavailable and not (CLOSED_OUTPUTS & archive.verified.keys()),
            "Accepted fits and scientific refusals are closed")
    checkpoint = terminal["checkpoint"]
    require(checkpoint["native_progress_present"] is True and checkpoint["identity"] == receipt(archive, IDENTITY),
            "The exact preserved run has no native checkpoint")
    identity = read(archive.verified[IDENTITY])
    expected = {name: pin[name] for name in ("task", "package_sha256", "objective", "total_neurons", "geometry_sha256")}
    expected.update(sized_fit_sha256=item["source_overlay_sha256"]["sized_fit.json"], center=item["geometry"]["center"])
    require(identity == expected, "Checkpoint does not bind the exact same sized source and objective")
    pause = read(archive.verified[PAUSE]) if PAUSE in archive.verified else {}
    progress = read(archive.verified[PROGRESS]) if PROGRESS in archive.verified else {}
    require(pause.get("status") == "session_checkpoint_saved"
            and progress.get("status") == "paused_checkpoint" and progress.get("task") == pin["task"]
            and progress.get("total_neurons") == pin["total_neurons"],
            "A terminal save without the explicit resumable pause marker needs review")
    has_optimizer = OPTIMIZER in archive.verified
    require(checkpoint["optimizer"] == (receipt(archive, OPTIMIZER) if has_optimizer else None)
            and checkpoint["sized_center"] == (receipt(archive, CENTER) if CENTER in archive.verified else None),
            "Terminal checkpoint pointers differ from the exact archived artifacts")
    require(not has_optimizer or CENTER in archive.verified, "Optimizer is missing its sized reference")
    native_batches = measured_center_progress(archive, item)
    pending = saved_optimizer(archive, pin, identity) if has_optimizer else None
    require(bind(terminal_path) == terminal_ref and bind(inventory["path"]) == inventory,
            "Preserved source changed during continuation preparation")
    preserved = dict(source_inventory=inventory, identity=checkpoint["identity"], pause=receipt(archive, PAUSE),
        progress=receipt(archive, PROGRESS), optimizer_checkpoint=checkpoint["optimizer"], measured_center=checkpoint["sized_center"],
        verified_center_batches=native_batches, pending=pending)
    if include_mount_attestation:
        preserved["mounted_parent_attestation"] = inventory_attestation(contents["files"])
    return terminal_ref, pin, item, preserved


def approved_source(item, mount, attestation=None):
    original = Path(item["notebook"]["path"]).read_bytes()
    unguarded = patch_notebook(original, item["input_capsule"], mount)
    return unguarded if attestation is None else patch_source(original, mount, attestation)


def prepare(terminal_path, output, *, mount=None):
    terminal, pin, item, custody = verify_terminal(terminal_path)
    ref, owner, task = (pin[name] for name in ("ref", "owner", "task"))
    mount = validate_mount(ref, mount or f"/kaggle/input/notebooks/{ref}/wang_fit")
    original = Path(item["notebook"]["path"])
    payload = approved_source(item, mount, custody["mounted_parent_attestation"])
    output = Path(output).resolve()
    require(not output.exists(), "Use a fresh offline continuation directory")
    with state_lock(output):
        output.mkdir(parents=True, exist_ok=False)
        notebook = output / f"{original.stem}_resume_after_v{pin['version']}.ipynb"
        with notebook.open("xb") as stream:
            stream.write(payload)
        return save(output / "resume.json", dict(
            schema=SCHEMA, status="prepared_offline", task=task, handoff=pin["handoff"],
            terminal_receipt=terminal, parent_pin=pin, original_notebook=item["notebook"], notebook=bind(notebook),
            notebook_fingerprint=notebook_fingerprint(payload.decode("utf-8")), input_capsule=item["input_capsule"],
            required_checkpoint_attachment=dict(ref=ref, version=pin["version"], owner=owner, is_private=True),
            required_input_dataset=dict(ref=pin["dataset"], version=1, is_private=True),
            resume_from=mount, **custody, scientific_score_recomputed=False, remote_submissions=0))


def validate_prepared(path):
    """Recheck the prepared exact parent before a separate orchestrator attaches it."""
    proof = bind(path)
    document = checked(proof)
    require(document["schema"] == SCHEMA and document["status"] == "prepared_offline",
            "Expected a prepared offline sized continuation")
    terminal, pin, item, custody = verify_terminal(document["terminal_receipt"]["path"],
        include_mount_attestation="mounted_parent_attestation" in document)
    attachment = dict(ref=pin["ref"], version=pin["version"], owner=pin["owner"], is_private=True)
    mount = validate_mount(pin["ref"], document["resume_from"])
    payload = approved_source(item, mount, custody.get("mounted_parent_attestation"))
    notebook = Path(document["notebook"]["path"]).resolve(strict=True)
    require(terminal == document["terminal_receipt"] and pin == document["parent_pin"]
            and document["task"] == pin["task"] and document["handoff"] == pin["handoff"]
            and document["required_checkpoint_attachment"] == attachment
            and document["required_input_dataset"] == dict(ref=pin["dataset"], version=1, is_private=True)
            and document["input_capsule"] == item["input_capsule"]
            and document["original_notebook"] == item["notebook"]
            and all(document[name] == ref for name, ref in custody.items())
            and notebook.parent == Path(proof["path"]).parent and bind(notebook) == document["notebook"]
            and notebook.read_bytes() == payload
            and document["notebook_fingerprint"] == notebook_fingerprint(payload.decode("utf-8")),
            "Prepared sized continuation or exact private attachment changed")
    return proof, document


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--terminal-receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mount", help="Canonical path of the exact attached parent notebook's wang_fit folder")
    args = parser.parse_args()
    print(json.dumps(prepare(args.terminal_receipt, args.output, mount=args.mount)))


if __name__ == "__main__":
    main()
