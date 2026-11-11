"""Prepare and independently verify a diagnostic-only CUDA fixture repair."""

import argparse
import ast
import base64
from hashlib import sha256
import json
import lzma
from pathlib import Path, PurePosixPath
import re
import shutil
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from tools.column_joint_source import verify_notebook_job
from tools.kaggle_parallel_vision import now, prepare_job, state_lock, write_json
from tools.protected_kinetic_api import bind, read, sha
from tools.upload_private_wang_bundles import validate
from tools.verify_private_gpu_submission import verify_pinned_worker
from tools.windows_artifact_inventory import WindowsArtifactInventory


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent / "work"
ORIGINAL = WORK / "kaggle_parallel_vision/goal38-pool-common-k3-20261111t115646z"
KEY = "wang-g38-pool-3c"
WORKER = "behavioral/research/goal38_pool_common_cuda.py"
PREPARATION_SHA = "5293cd9de9edc564726770be7533d1af2812a6c45d04ad2c3da71133ff1f7340"
SOURCE_SHA = "f7aadeb9c6a25e45545b695ece5798ec30ad3d1d1aaa379f1f189ef48e2c5178"
SCHEMA = "goal38_pool_common_fixture_precision_retry_v1"
RESERVE_AND_OUTPUT = (512 + 28 + 6) * 2**20
ROUNDING = 32 * np.finfo(np.float64).eps
NMDA = {"e_state_gen", "i_state_gen"}


def require(ok, text):
    if not ok:
        raise ValueError(text)


def checked(ref):
    p = Path(ref["path"]).resolve(strict=True)
    require(bind(p) == ref, f"Immutable {p.name} changed")
    return p


def original():
    p = ORIGINAL / "preparation.json"
    require(sha(p) == PREPARATION_SHA, "Wrong prior exact CUDA canary")
    prep = read(p)
    old, = read(checked(prep["jobs_manifest"]))["jobs"]
    final = ORIGINAL / "terminal_deployment_01.json"
    row = read(final)["jobs"][KEY]
    require(row["ref"] == old["kernel_slug"] and row["version_number"] == 1 and row["status"] == "ERROR"
            and prep["source_bundle"]["sha256"] == SOURCE_SHA, "Preserve the original failed exact version")
    inventory = WindowsArtifactInventory(ORIGINAL / "artifact_inventory" / (KEY + ".json"), old, row, ORIGINAL)
    require(inventory.value["backup_complete"] and not inventory.unavailable and len(inventory.verified) == 44,
            "Preserve and rehash all 44 original artifacts")
    require(inventory.json("human_outputs/protected_kinetics/report.json")["passed"]
            and inventory.json("human_outputs/anchor/verification.json")["status"] == "verified",
            "Original protected kinetic and native replay gates must already pass")
    return prep, old, inventory, final


def arrays(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def comparison(a, b, isolated):
    """Recompute the original native-isolation mask independently."""
    require(a.keys() == b.keys(), "Snapshot fields differ")
    summary = {}
    for name, x in a.items():
        y = b[name]
        if isolated and name == "stimulus_e":
            def outside_target(z):
                return z[~(np.isin(z[:, 0], [126, 127]) & (z[:, 1] >= 240) & (z[:, 1] < 480))]
            x, y = outside_target(x), outside_target(y)
        if isolated and name == "pool_counts":
            x, y = x[1], y[1]
        if isolated and name.endswith("_events"):
            size = 1600 if name.startswith("e_") else 400
            x, y = x[x[:, 1] >= size], y[y[:, 1] >= size]
        if isolated and "_state_" in name and not name.endswith("_times_ms"):
            prefix = name[0]
            mask = a[prefix + "_state_indices"] >= (1600 if prefix == "e" else 400)
            x, y = x[mask], y[mask]
        if name in NMDA:
            require(x.shape == y.shape and np.isfinite(x).all() and np.isfinite(y).all(), "Invalid NMDA monitor")
            error = np.abs(x - y)
            allowed = ROUNDING * np.maximum(1., np.maximum(np.abs(x), np.abs(y)))
            require(np.all(error <= allowed), f"NMDA drift exceeds the strict float64 envelope: {name}")
            summary[name] = dict(nonidentical=int(np.count_nonzero(error)), max_abs=float(error.max()))
        else:
            require(np.array_equal(x, y), f"Discrete signal, clock or other state changed: {name}")
    return summary


def compare_fixture(zero, forced):
    result = comparison(zero, forced, True)
    chosen = (forced["stimulus_e"][:, 1] >= 240) & (forced["stimulus_e"][:, 1] < 480)
    rows = forced["stimulus_e"][chosen]
    require(not np.any(rows[:, 0] == 126) and np.array_equal(rows[rows[:, 0] == 127, 1], np.arange(240, 480)),
            "Forced quiet tick or 240-cell targeted volley changed")
    ids = zero["e_state_indices"]
    targeted = ids // 240 == 1
    delta = forced["e_state_gea"][targeted, 127] - zero["e_state_gea"][targeted, 127]
    require(delta.size and np.any(delta > 0), "Target excitatory conductance did not respond")
    return dict(unaffected_replica_nmda=result, targeted_volley_events=240,
                target_conductance_delta_max=float(delta.max()), non_nmda_fields_bitwise=True)


def worker_source(old):
    """Change only technical comparisons and the extra zero-mode replay."""
    source = old.decode("utf8").replace("\r\n", "\n")

    def patch(before, after):
        nonlocal source
        require(source.count(before) == 1, "Immutable CUDA worker text changed")
        source = source.replace(before, after)

    patch("TARGET_POOL = 1\n", '''TARGET_POOL = 1
ROUNDING_FIELDS = {"e_state_gen", "i_state_gen"}
ROUNDING_ENVELOPE = 32 * np.finfo(np.float64).eps


def check_monitor(name, reference, actual):
    if name not in ROUNDING_FIELDS:
        require(np.array_equal(reference, actual), "Exact unaffected signal changed: " + name)
        return None
    require(reference.shape == actual.shape and np.isfinite(reference).all() and np.isfinite(actual).all(),
            "Invalid NMDA monitor: " + name)
    error = np.abs(reference - actual)
    envelope = ROUNDING_ENVELOPE * np.maximum(1., np.maximum(np.abs(reference), np.abs(actual)))
    require(np.all(error <= envelope), "NMDA monitor exceeds strict float64 envelope: " + name)
    return dict(nonidentical=int(np.count_nonzero(error)), max_abs=float(error.max()))


def check_zero_repeat(reference, repeat):
    require(reference.keys() == repeat.keys(), "Zero-mode repeat fields differ")
    measurements = {}
    for name in reference:
        measurement = check_monitor(name, reference[name], repeat[name])
        if measurement is not None:
            measurements[name] = measurement
    return measurements
''')
    patch('    for name, values in reference.items():\n', '    nmda_rounding = {}\n    for name, values in reference.items():\n')
    patch('        require(np.array_equal(values, other), "The unaffected replica or clock changed: " + name)\n',
          '        measurement = check_monitor(name, values, other)\n'
          '        if measurement is not None:\n            nmda_rounding[name] = measurement\n')
    patch('non_target_events_exact=True, unaffected_replica_exact=True,\n',
          'non_target_events_exact=True, unaffected_non_nmda_fields_exact=True,\n'
          '                unaffected_nmda_roundoff=nmda_rounding,\n')
    patch('("forced_mode", force_fixture_codes(schedule))):',
          '("forced_mode", force_fixture_codes(schedule)),\n'
          '                        ("zero_repeat", mode_table(FIXTURE_CONFIG, schedule, 0.))):')
    patch('    write(folder / "verification.json", fixture_checks(captures["zero_mode"], captures["forced_mode"]))\n',
          '    forced = fixture_checks(captures["zero_mode"], captures["forced_mode"])\n'
          '    repeated = check_zero_repeat(captures["zero_mode"], captures["zero_repeat"])\n'
          '    write(folder / "verification.json", dict(forced, repeated_zero_nmda_roundoff=repeated))\n')
    patch('        phases = ("protected_kinetics", "anchor", "fixture")\n',
          '        phases = ("fixture",)\n')
    ast.parse(source, filename=WORKER)
    return source.encode("utf8")


def notebook(old_path, job):
    document = read(old_path)
    cell, = (item for item in document["cells"] if item["cell_type"] == "code")
    code = "".join(cell["source"])
    assignment, = (n for n in ast.parse(code).body if isinstance(n, ast.Assign)
                   and any(isinstance(target, ast.Name) and target.id == "JOB" for target in n.targets))
    payload = base64.b64encode(lzma.compress(json.dumps(job, sort_keys=True, separators=(",", ":")).encode())).decode()
    lines = code.splitlines(keepends=True)
    cell["source"] = ("".join(lines[:assignment.lineno - 1]) + f"JOB=json.loads(lzma.decompress(base64.b64decode({payload!r})))\n"
                      + "".join(lines[assignment.end_lineno:]))
    ast.parse(cell["source"])
    return document


def build(stamp):
    require(re.fullmatch(r"\d{8}t\d{6}z", stamp), "Use a fresh immutable UTC stamp")
    prep, old, inv, terminal = original()
    prefix = "human_outputs/fixture/"
    zero, forced = (arrays(inv.get(prefix + name + ".npz")) for name in ("zero_mode", "forced_mode"))
    previous_diagnostic = compare_fixture(zero, forced)
    require(any(v["nonidentical"] for v in previous_diagnostic["unaffected_replica_nmda"].values()),
            "The reported original float64 comparison failure did not reproduce")
    require(shutil.disk_usage(WORK).free > RESERVE_AND_OUTPUT + 8 * 2**20, "Insufficient preservation space")
    run_id = "goal38-k3-fixture-precision-" + stamp
    work, directory = WORK / "kaggle_parallel_vision" / run_id, ROOT / "dist/kaggle_parallel_vision" / run_id / KEY
    with state_lock(work.with_suffix(".lock")):
        require(not work.exists() and not directory.exists(), "Never overwrite a previous attempt")
        work.mkdir()
        directory.mkdir(parents=True)
        source = work / "source.zip"
        archive = checked(prep["source_bundle"])
        with ZipFile(archive) as old_zip, ZipFile(source, "x", compression=ZIP_DEFLATED, compresslevel=6) as new:
            manifest = json.loads(old_zip.read("source_manifest.json"))
            files = manifest["files"].copy()
            require(set(old_zip.namelist()) == set(files) | {"source_manifest.json"}
                    and len(old_zip.namelist()) == len(files) + 1, "Unexpected prior source inventory")
            for name, expected in sorted(files.items()):
                p = PurePosixPath(name)
                require(not p.is_absolute() and ".." not in p.parts and "\\" not in name, "Unsafe source member")
                value = old_zip.read(name)
                require(sha256(value).hexdigest() == expected, f"Archived member changed: {name}")
                if name == WORKER:
                    value = worker_source(value)
                new.writestr(name, value)
                files[name] = sha256(value).hexdigest()
            changed = [name for name in files if files[name] != manifest["files"][name]]
            require(changed == [WORKER], "Change only the fixture executor")
            manifest.update(files=files, precision_retry=dict(old_bundle=prep["source_bundle"]["sha256"],
                            exact_fields="all except the two NMDA conductance monitors", nmda_relative_envelope=ROUNDING,
                            repeated_zero=True, prior_kinetics_and_anchor_reused=True, images=0))
            encoded = json.dumps(manifest, sort_keys=True).encode()
            new.writestr("source_manifest.json", encoded)
        bundle = bind(source)
        with ZipFile(source) as archive:
            require(archive.testzip() is None and all(sha256(archive.read(n)).hexdigest() == d for n, d in files.items()),
                    "New archive failed its SHA or CRC check")
        slug = "g38-prec-src-" + bundle["sha256"][:12]
        job = dict(old, directory=str(directory), run_id=run_id, kernel_slug=f"yasharrs/wang-g38-precision-3c-{stamp}",
                   bundle_path=bundle["path"], bundle_sha256=bundle["sha256"], source_manifest_sha256=sha256(encoded).hexdigest(),
                   bundle_input=dict(ref=f"yasharrs/{slug}", file_name="goal38_K3_pool_common_cuda_source.bin",
                                     sha256=bundle["sha256"], is_private=True, version=1),
                   expected_input_versions={slug: dict(owner="yasharrs", version=1)},
                   precision_retry=True, native_full_anchor_replays=0)
        job.pop("notebook_sha256")
        old_meta, _, _ = prepare_job(old)
        path = directory / "cuda_canary.ipynb"
        write_json(path, notebook(Path(old["directory"]) / old_meta["code_file"], job))
        job["notebook_sha256"] = sha(path)
        metadata = dict(old_meta, id=job["kernel_slug"], title=job["kernel_slug"].split("/")[1],
                        code_file=path.name, dataset_sources=[job["bundle_input"]["ref"]])
        require(metadata["is_private"] and metadata["enable_gpu"] and metadata["machine_shape"] == "NvidiaTeslaT4"
                and metadata["kernel_sources"] == metadata["competition_sources"] == [],
                "Keep a private T4 technical job")
        write_json(directory / "kernel-metadata.json", metadata)
        verify_notebook_job(path, job)
        validate(job)
        jobs = directory.parent / "jobs_manifest.json"
        write_json(jobs, dict(schema="parallel_vision_jobs_v1", run_id=run_id, round_id=old["round_id"], jobs=[job]))
        state = work / "deployment.json"
        write_json(state, dict(schema="parallel_vision_deployment_v1", run_id=run_id, jobs_manifest=str(jobs),
                              jobs={KEY: dict(ref=job["kernel_slug"], account=job["account"], profile=job["profile"],
                                              version_number=None, status="PREPARED_NOT_SUBMITTED")}))
        proof = work / "preparation.json"
        write_json(proof, dict(schema=SCHEMA, status="prepared_not_submitted", recorded_at=now(), source=bind(__file__),
                    old_preparation=bind(ORIGINAL / "preparation.json"), old_terminal=bind(terminal),
                    old_inventory=bind(inv.path), old_preserved_files=len(inv.verified),
                    old_exact_kinetic_proof=bind(inv.get("human_outputs/protected_kinetics/report.json")),
                    old_exact_anchor_proof=bind(inv.get("human_outputs/anchor/verification.json")),
                    old_roundoff_review=previous_diagnostic, new_worker_sha256=files[WORKER], source_bundle=bundle,
                    jobs=bind(jobs), state=str(state), notebook=bind(path),
                    kernel_metadata=bind(directory / "kernel-metadata.json"), expected_ref=job["kernel_slug"],
                    output_reserve=RESERVE_AND_OUTPUT, new_behavioral_paths=0, human_rows_uploaded=False,
                    scoped_change="Only the two NMDA monitor arrays use a strict float64 numerical envelope. All other measured state, discrete output and stream checks remain exact. Rerun one short fixture and a zero-mode repeat."))
    return bind(proof)


def review(preparation, terminal, official, output):
    p, term, server = read(preparation), read(terminal), read(official)
    job, = read(checked(p["jobs"]))["jobs"]
    row, audited = term["jobs"][KEY], server["jobs"][0]
    require(p["schema"] == SCHEMA and row["ref"] == audited["ref"] == job["kernel_slug"]
            and row["status"] == "COMPLETE" and row["version_number"] == audited["version"] == 1
            and server["status"] == "verified" and server["jobs_manifest_sha256"] == p["jobs"]["sha256"],
            "Exact terminal private retry version required")
    work = terminal.parent
    inv = WindowsArtifactInventory(work / "artifact_inventory" / (KEY + ".json"), job, row, work)
    require(inv.value["backup_complete"] and not inv.unavailable, "Preserve every exact artifact")
    pinned = verify_pinned_worker(job, audited, inv)
    report = inv.json("human_outputs/report.json")
    require(report["status"] == "complete" and set(report["stages"]) == {"fixture"}
            and report["new_native_image_paths"] == 0, "Technical-only fixture required")
    prefix = "human_outputs/fixture/"
    base, forced, repeat = (arrays(inv.get(prefix + name + ".npz"))
                            for name in ("zero_mode", "forced_mode", "zero_repeat"))
    paired, repeated = compare_fixture(base, forced), comparison(base, repeat, False)
    proof = inv.json(prefix + "verification.json")
    require(proof["unaffected_nmda_roundoff"] == paired["unaffected_replica_nmda"]
            and proof["repeated_zero_nmda_roundoff"] == repeated
            and proof["target_conductance_delta_max"] == paired["target_conductance_delta_max"],
            "Independent fixture and repeated-zero proof differ")
    with state_lock(output):
        require(not output.exists() and output.resolve().parent == work.resolve(), "Fresh scoped review required")
        write_json(output, dict(schema=SCHEMA, status="verified_fixture_transport", recorded_at=now(),
                    preparation=bind(preparation), terminal=bind(terminal), server=bind(official), inventory=bind(inv.path),
                    preserved_files=len(inv.verified), runtime=pinned, forced=paired, zero_repeat=repeated,
                    prior_verified_gates=[p["old_exact_kinetic_proof"], p["old_exact_anchor_proof"]],
                    new_behavioral_paths=0, human_fit_accepted=False, goal_complete=False))
    return bind(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    b = modes.add_parser("build")
    b.add_argument("--stamp", required=True)
    v = modes.add_parser("review")
    for argument in ("preparation", "terminal", "official", "output"):
        v.add_argument("--" + argument, type=Path, required=True)
    a = parser.parse_args()
    result = build(a.stamp) if a.mode == "build" else review(a.preparation, a.terminal, a.official, a.output)
    print(json.dumps(result), flush=True)

