"""Repair only the archived K3 fixture's excitatory float64 voltage comparison."""

from argparse import ArgumentParser
from hashlib import sha256
import ast
import json
from pathlib import Path, PurePosixPath
import re
import shutil
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from tools import repair_goal38_pool_common_precision as prior
from tools.column_joint_source import verify_notebook_job
from tools.kaggle_parallel_vision import now, prepare_job, state_lock, write_json
from tools.protected_kinetic_api import bind, read, sha
from tools.upload_private_wang_bundles import validate
from tools.verify_private_gpu_submission import verify_pinned_worker
from tools.windows_artifact_inventory import WindowsArtifactInventory


TERMINAL = prior.WORK / "kaggle_parallel_vision/goal38-k3-fixture-precision-20261111t152135z"
PREPARATION_SHA = "61af4f187bbcef8a7471a32b63abde66470cc11e871984bc71e4764237763390"
REVIEW_SHA = "7b884e1e3932ad85713c0f565b17f6ebfd7d5e63cfc4004bc15bc755e09e9838"
REVIEW_MODULE = "repair_goal38_pool_common_voltage"
VOLTAGE = "e_state_V_mV"
VOLTAGE_ULPS = 4
PREFIX = "human_outputs/fixture/"


def compare_voltage(reference, actual):
    """Bound excitatory voltage only, by four local float64 spacings in mV."""
    prior.require(reference.shape == actual.shape and reference.dtype == actual.dtype == np.float64
                  and reference.size and np.isfinite(reference).all() and np.isfinite(actual).all(),
                  "Invalid float64 excitatory voltage monitor")
    spacing = np.spacing(np.maximum(1., np.maximum(np.abs(reference), np.abs(actual))))
    error = np.abs(reference - actual)
    prior.require(np.all(error <= VOLTAGE_ULPS * spacing), "Excitatory voltage exceeds four local float64 ULP")
    return dict(nonidentical=int(np.count_nonzero(error)), max_abs_mV=float(error.max()),
                max_local_ULP=float(np.max(error / spacing)))


def no_voltage(snapshot):
    return {name: value for name, value in snapshot.items() if name != VOLTAGE}


def compare_snapshots(base, forced, repeat):
    forced_proof = prior.compare_fixture(no_voltage(base), no_voltage(forced))
    mask = base["e_state_indices"] >= 1600
    voltage_forced = compare_voltage(base[VOLTAGE][mask], forced[VOLTAGE][mask])
    voltage_repeat = compare_voltage(base[VOLTAGE], repeat[VOLTAGE])
    return dict(forced_NMDA=forced_proof["unaffected_replica_nmda"], forced_voltage=voltage_forced,
                repeat_NMDA=prior.comparison(no_voltage(base), no_voltage(repeat), False),
                repeat_voltage=voltage_repeat,
                target_conductance_delta_max=forced_proof["target_conductance_delta_max"],
                discrete_and_other_monitor_fields_exact=True)


def archives():
    preparation = TERMINAL / "preparation.json"
    review = TERMINAL / "technical_terminal_review_01.json"
    prior.require(sha(preparation) == PREPARATION_SHA and sha(review) == REVIEW_SHA,
                  "Exact prior precision attempt and independent failure review required")
    p, audit = read(preparation), read(review)
    prior.checked(p["source"])
    job, = read(prior.checked(p["jobs"]))["jobs"]
    terminal = prior.checked(audit["terminal"])
    inv_path = prior.checked(audit["inventory"])
    row = read(terminal)["jobs"][prior.KEY]
    prior.require(row["ref"] == job["kernel_slug"] and row["version_number"] == 1 and row["status"] == "ERROR",
                  "The preceding exact private run must remain terminal")
    inv = WindowsArtifactInventory(inv_path, job, row, TERMINAL)
    prior.require(inv.value["backup_complete"] and not inv.unavailable
                  and len(inv.verified) == audit["published_files"] == 21, "Preserve all prior published artifacts")
    official = read(TERMINAL / "server_submission_validation_01.json")
    submission, = official["jobs"]
    prior.require(official["status"] == "verified" and official["jobs_manifest_sha256"] == p["jobs"]["sha256"],
                  "Exact private prior submission proof required")
    verify_pinned_worker(job, submission, inv)
    for key in ("old_exact_kinetic_proof", "old_exact_anchor_proof"):
        prior.checked(p[key])
    snapshots = {}
    for name in ("zero_mode", "forced_mode", "zero_repeat"):
        archive = inv.get(PREFIX + name + ".npz")
        prior.require(sha(archive) == audit["snapshots"][name]["sha256"], "Prior actual snapshot changed")
        snapshots[name] = prior.arrays(archive)
    measured = compare_snapshots(*snapshots.values())
    prior.require(measured["repeat_voltage"]["max_local_ULP"] == 1.
                  and measured["repeat_voltage"]["nonidentical"] == audit["zero_repeat_float_differences"][VOLTAGE]["different_elements"]
                  and measured["forced_voltage"]["nonidentical"] == 0, "Archived voltage-only failure did not reproduce")
    try:
        prior.comparison(snapshots["zero_mode"], snapshots["zero_repeat"], False)
    except ValueError as error:
        prior.require(VOLTAGE in str(error), "A different monitor caused the failed prior gate")
    else:
        raise ValueError("The old exact zero-repeat guard unexpectedly passed")
    return p, job, inv, audit, snapshots, measured


def worker_source(raw):
    source = raw.decode("utf-8")

    def patch(old, new):
        nonlocal source
        prior.require(source.count(old) == 1, "Exact prior worker context changed")
        source = source.replace(old, new, 1)

    guard = Path(__file__).read_text(encoding="utf-8")
    function, = [node for node in ast.parse(guard).body
                 if isinstance(node, ast.FunctionDef) and node.name == "compare_voltage"]
    voltage = ast.get_source_segment(guard, function).replace("prior.require", "require")
    patch("def check_monitor(name, reference, actual):",
          f"VOLTAGE_ULPS = {VOLTAGE_ULPS}\n\n\n{voltage}\n\n\ndef check_monitor(name, reference, actual):")
    patch("    nmda_rounding = {}\n", "    nmda_rounding = {}\n    voltage_rounding = None\n")
    patch("        measurement = check_monitor(name, values, other)\n",
          "        if name == 'e_state_V_mV':\n"
          "            voltage_rounding = compare_voltage(values, other)\n"
          "            continue\n"
          "        measurement = check_monitor(name, values, other)\n")
    patch("unaffected_non_nmda_fields_exact=True,\n",
          "unaffected_non_nmda_non_voltage_fields_exact=True,\n"
          "                unaffected_e_voltage_roundoff=voltage_rounding,\n")
    patch('    repeated = check_zero_repeat(captures["zero_mode"], captures["zero_repeat"])\n'
          '    write(folder / "verification.json", dict(forced, repeated_zero_nmda_roundoff=repeated))',
          '    base, repeat = captures["zero_mode"], captures["zero_repeat"]\n'
          '    require(base.keys() == repeat.keys(), "Zero-mode repeat fields differ")\n'
          '    repeated_voltage = compare_voltage(base["e_state_V_mV"], repeat["e_state_V_mV"])\n'
          '    repeated = check_zero_repeat({n: v for n, v in base.items() if n != "e_state_V_mV"},\n'
          '                                 {n: v for n, v in repeat.items() if n != "e_state_V_mV"})\n'
          '    write(folder / "verification.json", dict(forced, repeated_zero_nmda_roundoff=repeated,\n'
          '                                             repeated_zero_e_voltage_roundoff=repeated_voltage))')
    original = raw.decode("utf-8")
    old_functions = {n.name: ast.get_source_segment(original, n) for n in ast.parse(original).body if isinstance(n, ast.FunctionDef)}
    new_functions = {n.name: ast.get_source_segment(source, n) for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)}
    changed = {name for name, code in old_functions.items() if new_functions[name] != code}
    prior.require(changed == {"fixture_checks", "run_fixture"}, "Unexpected worker function modification")
    prior.require(new_functions.keys() - old_functions.keys() == {"compare_voltage"},
                  "Unexpected new worker function")
    return source.encode("utf-8")


def build(stamp):
    prior.require(re.fullmatch(r"\d{8}t\d{6}z", stamp), "Use a fresh UTC stamp")
    parent, old, inv, audit, snapshots, measured = archives()
    prior.require(shutil.disk_usage(prior.WORK).free > prior.RESERVE_AND_OUTPUT + 8 * 2**20,
                  "Insufficient space to preserve all expected fixture outputs")
    run = "goal38-k3-fixture-voltage-" + stamp
    work = prior.WORK / "kaggle_parallel_vision" / run
    directory = prior.ROOT / "dist/kaggle_parallel_vision" / run / prior.KEY
    with state_lock(work.with_suffix(".lock")):
        prior.require(not work.exists() and not directory.exists(), "Never overwrite another attempt")
        work.mkdir()
        directory.mkdir(parents=True)
        output_zip = work / "source.zip"
        with ZipFile(prior.checked(parent["source_bundle"])) as previous, ZipFile(output_zip, "x", ZIP_DEFLATED, compresslevel=6) as output:
            manifest = json.loads(previous.read("source_manifest.json"))
            files = manifest["files"].copy()
            prior.require(set(previous.namelist()) == set(files) | {"source_manifest.json"}
                          and len(previous.namelist()) == len(files) + 1, "Unexpected parent ZIP inventory")
            for name, digest in sorted(files.items()):
                member = PurePosixPath(name)
                prior.require(not member.is_absolute() and ".." not in member.parts and "\\" not in name, "Unsafe source member")
                data = previous.read(name)
                prior.require(sha256(data).hexdigest() == digest, "Immutable source member changed")
                if name == prior.WORKER:
                    data = worker_source(data)
                output.writestr(name, data)
                files[name] = sha256(data).hexdigest()
            prior.require({name for name in files if files[name] != manifest["files"][name]} == {prior.WORKER},
                          "Only the fixture comparison module may differ")
            manifest.update(files=files, voltage_roundoff_retry=dict(
                parent_bundle=parent["source_bundle"]["sha256"], field=VOLTAGE,
                max_local_ULP=VOLTAGE_ULPS, NMDA_policy_unchanged=True, discrete_signals_exact=True,
                physical_model_unchanged=True, images=0))
            raw_manifest = json.dumps(manifest, sort_keys=True).encode()
            output.writestr("source_manifest.json", raw_manifest)
        bundle = bind(output_zip)
        with ZipFile(output_zip) as capsule:
            prior.require(capsule.testzip() is None and all(sha256(capsule.read(n)).hexdigest() == d for n, d in files.items()),
                          "New exact source ZIP CRC or SHA failed")
            namespace = {"__name__": "local_fixture_review", "__file__": str(prior.ROOT / prior.WORKER)}
            exec(compile(capsule.read(prior.WORKER), prior.WORKER, "exec"), namespace)
        a, b, c = snapshots.values()
        forced = namespace["fixture_checks"](a, b)
        repeated_voltage = namespace["compare_voltage"](a[VOLTAGE], c[VOLTAGE])
        repeated = namespace["check_zero_repeat"](no_voltage(a), no_voltage(c))
        prior.require(forced["unaffected_e_voltage_roundoff"] == measured["forced_voltage"]
                      and forced["unaffected_nmda_roundoff"] == measured["forced_NMDA"]
                      and repeated_voltage == measured["repeat_voltage"] and repeated == measured["repeat_NMDA"],
                      "Patched worker did not reproduce independent archived results")
        invalid = a[VOLTAGE].copy()
        invalid[0, 0] += 8. * np.spacing(abs(invalid[0, 0]))
        try:
            namespace["compare_voltage"](a[VOLTAGE], invalid)
        except ValueError:
            pass
        else:
            raise ValueError("Patched guard accepted voltage beyond its bound")
        broken = a["pool_counts"].copy()
        broken.flat[0] += 1
        try:
            namespace["check_monitor"]("pool_counts", a["pool_counts"], broken)
        except ValueError:
            pass
        else:
            raise ValueError("Discrete count guard was weakened")
        slug = "g38-volt-src-" + bundle["sha256"][:12]
        job = dict(old, directory=str(directory), run_id=run,
                   kernel_slug=f"yasharrs/wang-g38-voltage-3c-{stamp}",
                   bundle_path=bundle["path"], bundle_sha256=bundle["sha256"],
                   source_manifest_sha256=sha256(raw_manifest).hexdigest(),
                   bundle_input=dict(ref=f"yasharrs/{slug}", file_name=old["bundle_input"]["file_name"],
                                     sha256=bundle["sha256"], is_private=True, version=1),
                   expected_input_versions={slug: dict(owner="yasharrs", version=1)})
        job.pop("notebook_sha256")
        old_meta, _, _ = prepare_job(old)
        notebook = directory / "cuda_canary.ipynb"
        write_json(notebook, prior.notebook(Path(old["directory"]) / old_meta["code_file"], job))
        job["notebook_sha256"] = sha(notebook)
        metadata = dict(old_meta, id=job["kernel_slug"], title=job["kernel_slug"].split("/")[1],
                        code_file=notebook.name, dataset_sources=[job["bundle_input"]["ref"]])
        prior.require(metadata["is_private"] is True and metadata["enable_gpu"] is True
                      and metadata["machine_shape"] == "NvidiaTeslaT4"
                      and metadata["kernel_sources"] == metadata["competition_sources"] == [],
                      "Keep the same private exact T4 canary")
        kernel_meta = directory / "kernel-metadata.json"
        write_json(kernel_meta, metadata)
        verify_notebook_job(notebook, job)
        validate(job)
        jobs = directory.parent / "jobs_manifest.json"
        write_json(jobs, dict(schema="parallel_vision_jobs_v1", run_id=run, round_id=old["round_id"], jobs=[job]))
        state = work / "deployment.json"
        write_json(state, dict(schema="parallel_vision_deployment_v1", run_id=run, jobs_manifest=str(jobs),
                              jobs={prior.KEY: dict(ref=job["kernel_slug"], account=job["account"], profile=job["profile"],
                                                   version_number=None, status="PREPARED_NOT_SUBMITTED")}))
        preparation = work / "preparation.json"
        write_json(preparation, dict(schema=prior.SCHEMA, status="prepared_not_submitted", recorded_at=now(),
            source=bind(__file__), review_module=REVIEW_MODULE, source_bundle=bundle,
            parent_preparation=bind(TERMINAL / "preparation.json"), parent_terminal=audit["terminal"],
            parent_inventory=bind(inv.path), parent_failure_review=bind(TERMINAL / "technical_terminal_review_01.json"),
            old_exact_kinetic_proof=parent["old_exact_kinetic_proof"], old_exact_anchor_proof=parent["old_exact_anchor_proof"],
            old_roundoff_review=measured, voltage_ULPs=VOLTAGE_ULPS, new_worker_sha256=files[prior.WORKER],
            jobs=bind(jobs), state=str(state), notebook=bind(notebook), kernel_metadata=bind(kernel_meta),
            expected_ref=job["kernel_slug"], output_reserve=prior.RESERVE_AND_OUTPUT,
            new_behavioral_paths=0, human_rows_uploaded=False))
        offline = work / "portable_review_01.json"
        write_json(offline, dict(status="verified_offline_before_submission", recorded_at=now(),
            preparation=bind(preparation), bundle=bundle, source=bind(__file__), measured=measured,
            voltage_guard_rejects_eight_ULP=True, exact_count_guard_rejects_one_spike=True,
            NMDA_guard_unchanged=True, physical_sources_unchanged=True, actual_CUDA=False))
    return {"preparation": bind(preparation), "offline": bind(offline)}


def review(preparation, terminal, official, output):
    p, deployment, server = read(preparation), read(terminal), read(official)
    job, = read(prior.checked(p["jobs"]))["jobs"]
    row = deployment["jobs"][prior.KEY]
    submitted, = server["jobs"]
    prior.require(p["schema"] == prior.SCHEMA and p["review_module"] == REVIEW_MODULE and p["source"] == bind(__file__)
                  and row["ref"] == submitted["ref"] == job["kernel_slug"] and row["status"] == "COMPLETE"
                  and row["version_number"] == submitted["version"] == 1 and server["status"] == "verified"
                  and server["jobs_manifest_sha256"] == p["jobs"]["sha256"], "Exact terminal voltage repair required")
    work = terminal.parent
    inv = WindowsArtifactInventory(work / "artifact_inventory" / (prior.KEY + ".json"), job, row, work)
    prior.require(inv.value["backup_complete"] and not inv.unavailable, "Preserve every exact voltage-repair artifact")
    runtime = verify_pinned_worker(job, submitted, inv)
    report = inv.json("human_outputs/report.json")
    prior.require(report["status"] == "complete" and set(report["stages"]) == {"fixture"}
                  and report["new_native_image_paths"] == 0, "Only the registered short technical fixture may run")
    measured = compare_snapshots(*(prior.arrays(inv.get(PREFIX + name + ".npz"))
                                   for name in ("zero_mode", "forced_mode", "zero_repeat")))
    proof = inv.json(PREFIX + "verification.json")
    prior.require(proof["unaffected_nmda_roundoff"] == measured["forced_NMDA"]
                  and proof["unaffected_e_voltage_roundoff"] == measured["forced_voltage"]
                  and proof["repeated_zero_nmda_roundoff"] == measured["repeat_NMDA"]
                  and proof["repeated_zero_e_voltage_roundoff"] == measured["repeat_voltage"]
                  and proof["target_conductance_delta_max"] == measured["target_conductance_delta_max"],
                  "New worker verification differs from independent voltage and NMDA replay")
    with state_lock(output):
        prior.require(not output.exists() and output.parent.resolve() == work.resolve(), "Fresh scoped review required")
        write_json(output, dict(schema=prior.SCHEMA, status="verified_fixture_transport", recorded_at=now(),
            preparation=bind(preparation), terminal=bind(terminal), server=bind(official), inventory=bind(inv.path),
            preserved_files=len(inv.verified), runtime=runtime, measured=measured,
            prior_verified_gates=[p["old_exact_kinetic_proof"], p["old_exact_anchor_proof"]],
            new_behavioral_paths=0, human_fit_accepted=False, goal_complete=False))
    return bind(output)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("build").add_argument("--stamp", required=True)
    verify = modes.add_parser("review")
    for name in ("preparation", "terminal", "official", "output"):
        verify.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = build(args.stamp) if args.mode == "build" else review(args.preparation, args.terminal, args.official, args.output)
    print(json.dumps(result), flush=True)

