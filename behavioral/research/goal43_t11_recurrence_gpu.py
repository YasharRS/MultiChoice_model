"""Exact t11 ON/OFF attribution with archived rates and an image-free CUDA gate."""

from argparse import ArgumentParser
from dataclasses import fields
from hashlib import sha256
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory, gettempdir
from time import monotonic, sleep
import traceback

import numpy as np

from behavioral.pilot.common import fingerprint, read, sha, write
from behavioral.research import accumulated_readout as accumulated
from behavioral.research.case_locked_readout import apply_policy
from behavioral.research.control_eligibility import preferred_response
from behavioral.research.dual_gpu import native_equal, wait_file
from behavioral.research.goal41_k3_t11_focal_r10_gpu import seed_proof
from behavioral.research.joint_intrinsic_image_gpu import physical_device, validate_counts, worker_environment
from bridge.runner import progress
from bridge.schedule import construct_schedule
from decision.config import WangConfig
from decision.goal43_recurrence import build, expected_external_ampa, require, verify_switch_readback
from decision.synaptic_precision import SynapticCircuit


TASK = "3class"
BACKEND = "two_gpu_goal43_t11_recurrence_v1"
WORKER_MODULE = "behavioral.research.goal43_t11_recurrence_gpu"
PLAN_SCHEMA = "goal43_t11_recurrence_plan_v1"
CAPSULE_SCHEMA = "goal43_t11_recurrence_inputs_v1"
REPORT_SCHEMA = "goal43_t11_recurrence_gpu_report_v1"
DATA_PHASE = "image_batch"
CHECKPOINT = "616ebd934558704b008775f0004190416cc52743733284bab47b030aded5a966"
MAPPING = "9506e75dee5b07623b66fcde7646c6b8a285ff5203bb350a0c99e801ed1f8591"
SEED = 2026110201
GAIN = 596.4574827747628
POLICY = dict(rule="gated_sustained_same_winner", threshold_hz=20., margin_hz=0., dwell_ms=50., gate_fraction=.25)
ANCHORS = (3, 4, 5)
SCIENCE = tuple(range(5, 32))
EXPOSURE_MS = 250
RAW_FIELDS = ("pool_counts", "time_ms", *(prefix+"_"+name for prefix in ("raster", "raster_i")
                                         for name in ("indices", "times_ms", "trial_ids", "pool_ids")))
CODE_ROOT = Path(__file__).resolve().parents[2]


def config():
    return WangConfig(3, batch_size=20, seed=SEED, stim_on_ms=50., stim_off_ms=1050.)


def values(setting):
    return SynapticCircuit(**{field.name: setting["circuit"][field.name] for field in fields(SynapticCircuit)})


def valid_slots(batch):
    return [slot for slot, item in enumerate(batch["items"]) if item is not None]


def array_sha(array):
    return sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def validate_job(job):
    plan = job["native_plan"]
    require(job["tasks"] == [TASK] and job["n_choices"] == 3 and job["native_seed"] == SEED
            and job["native_execution"] == BACKEND and job["required_GPU_workers"] == 2
            and job["expected_checkpoint_sha256"] == {TASK: CHECKPOINT}
            and job["save_reserve_seconds"] == 300
            and all(job[key] is False for key in ("human_data_uploaded", "human_fitting", "snn_training", "recurrent_fitting")),
            "Expected immutable exact t11 recurrence job")
    require(plan["schema"] == PLAN_SCHEMA and plan["plan_sha256"] == fingerprint(
                {key: value for key, value in plan.items() if key != "plan_sha256"}),
            "Exact private attribution plan fingerprint required")
    setting = plan["setting"]
    require(setting["id"] == "joint-2ea97de7c3e9" and setting["mapping_sha256"] == MAPPING
            and setting["evidence_case"] == "source_0" and setting["gain"] == 16.
            and setting["contrast"] == .25 and setting["window_ms"] == 1000.
            and values(setting).to_dict() == setting["circuit"], "Expected exact protected t11 setting")
    require([row["original_batch"] for row in plan["batches"]] == list(range(3, 32)), "Archived batch identity changed")
    coverage = set()
    for batch in plan["batches"]:
        number, items = batch["original_batch"], batch["items"]
        phase = "background_control" if number == 3 else "rotating_control" if number == 4 else DATA_PHASE
        require(batch["phase"] == phase and len(items) == 20, "Archived phase or B20 slot count changed")
        if number < 5:
            for slot, item in enumerate(items):
                preferred = slot % 4 - 1
                role = "background" if number == 3 else "equal" if preferred < 0 else "preferred"
                require(item["control"] == role and (number == 3 or item.get("preferred") == preferred),
                        "Archived nominal slot role differs")
            continue
        for slot, item in enumerate(items):
            if item is None:
                continue
            require(set(item) == {"index", "repeat", "expected_slot", "split"}
                    and type(item["index"]) is int and 0 <= item["index"] < 540 and item["index"] not in coverage
                    and item["repeat"] == 0 and item["expected_slot"] == slot and item["split"] == "test_noisy",
                    "Data includes a foreign, repeated, or misaligned source_0 path")
            coverage.add(item["index"])
    require(len(coverage) == 420, "Exactly 420 private ownTRAIN R0 identities required")
    return plan


class Frozen:
    def __init__(self, job, inputs):
        source = Path(inputs).resolve()
        self.plan = validate_job(job)
        manifest_path = source / "manifest.json"
        require(sha(manifest_path) == job["t11_attribution_manifest_sha256"], "Private input manifest digest differs")
        manifest = read(manifest_path)
        files = manifest["files"]
        required = {"plan.json", "programs.npz", "expected_counts.npz"}
        require(manifest["schema"] == CAPSULE_SCHEMA and required <= set(files)
                and set(files) <= required | {"expected_digests.json"}
                and all(sha(source / key) == digest for key, digest in files.items())
                and read(source / "plan.json") == self.plan, "Private input members differ")
        with np.load(source / "programs.npz", allow_pickle=False) as z:
            require(z.files == ["physical_hz"], "Unexpected portable feature members")
            self.rates = z["physical_hz"]
        require(self.rates.shape == (29, 20, 30, 3) and self.rates.dtype == np.float64
                and np.isfinite(self.rates).all() and np.min(self.rates) >= 0.
                and np.max(self.rates)*.1/1000. <= 1., "Invalid exact physical rates")
        nominal = np.full((20, 3), 40.)
        for slot in range(20):
            preferred = slot % 4 - 1
            if preferred >= 0:
                nominal[slot] = [34.88]*3
                nominal[slot, preferred] = 50.24
        require(not self.rates[0].any() and np.array_equal(self.rates[1], np.broadcast_to(nominal[:, None], (20, 30, 3))),
                "Original 20 blanks and 20 rotating rates differ")
        for batch in self.plan["batches"][3:]:
            absent = [slot for slot, item in enumerate(batch["items"]) if item is None]
            require(not self.rates[batch["original_batch"]-3, absent].any(), "Non-anchor padding contains a held program")
        expected_fields = {f"{field}_{number}" for number in ANCHORS for field in RAW_FIELDS}
        with np.load(source / "expected_counts.npz", allow_pickle=False) as z:
            require(set(z.files) == expected_fields, "Expected original nominal and image replay fields")
            self.expected = {number: {field: z[f"{field}_{number}"] for field in RAW_FIELDS} for number in ANCHORS}
        self.rates.setflags(write=False)
        self.parameters = values(self.plan["setting"])

    def batch_input(self, original_batch, arm):
        require(arm in ("ON", "OFF") and 3 <= original_batch < 32, "Unexpected native arm or archived batch")
        batch = self.plan["batches"][original_batch-3]
        require(batch["original_batch"] == original_batch, "Original physical batch changed")
        rates = self.rates[original_batch-3].copy()
        if original_batch >= 5 and arm == "OFF":
            rates[[slot for slot, item in enumerate(batch["items"]) if item is None]] = 0.
        else:
            require(original_batch in ANCHORS, "Extra ON data replays are prohibited")
        return batch, rates, construct_schedule(rates, 1., offset_ms=1050.)


def compile_model(model, root):
    import brian2 as br

    prefs = br.prefs.devices.cuda_standalone.cuda_backend
    prefs.extra_compile_args_nvcc = [flag for flag in prefs.extra_compile_args_nvcc
                                    if flag not in ("-use_fast_math", "--use_fast_math")]
    model.run()
    br.device.build(directory=str(root), run=False)


def switch_fixture(payload):
    """Verify actual CUDA OFF conductances with an explicit deterministic event tape."""
    import brian2 as br
    from decision.inputs import RateSchedule
    from decision.standalone_argument_readback import run_verified_argument_transport
    from decision.synaptic_precision import build_synaptic_network
    from decision.validation import _snapshot, compare_snapshots, deterministic_replay

    output = Path(payload["output"])
    output.mkdir(parents=True, exist_ok=False)
    parameters = values(payload["setting"])
    cfg = WangConfig(3, batch_size=1, duration_ms=10., stim_on_ms=1., stim_off_ms=9., seed=SEED)
    tape, initial_e, initial_i = deterministic_replay(cfg)
    original = build_synaptic_network(cfg, parameters=parameters, replay=tape, monitor_state=True)
    original.E.V, original.I.V = initial_e*br.mV, initial_i*br.mV
    original.run()
    cpu = _snapshot(original)
    schedule = RateSchedule(np.zeros((100, 1, 3), dtype=np.float64))
    root = Path(payload["scratch"]) / "short_native"
    model = build(cfg, parameters, replay=tape, monitor_state=True, backend="cuda_standalone",
                  stimulus_rates_hz=schedule, build_directory=root)
    model.E.V, model.I.V = initial_e*br.mV, initial_i*br.mV
    compile_model(model, root)
    snapshots = {}
    for arm in ("ON", "OFF"):
        receipt = output / f"{arm.lower()}_arguments.json"
        arguments = model.run_arm_args(schedule, parameters, arm)
        del arguments[model.stimulus_rates]  # The deterministic stimulus tape does not reference the TimedArray.
        run_verified_argument_transport(br.device, arguments,
                                        receipt_path=receipt, results_directory="fixture_"+arm, with_output=False)
        verify_switch_readback(receipt, parameters, arm, (1600, 400))
        snapshots[arm] = _snapshot(model)
        np.savez_compressed(output / f"{arm.lower()}_states.npz", **snapshots[arm])
    check = compare_snapshots(cpu, snapshots["ON"])
    require(check["passed"], "Explicit switch-ON CUDA/CPU snapshot parity failed")
    checks = {}
    for prefix in ("e", "i"):
        ampa, nmda, gaba = (prefix+"_state_"+name for name in ("gea", "gen", "gi"))
        on, off = (snapshots[arm] for arm in ("ON", "OFF"))
        external = expected_external_ampa(cfg, parameters, tape, cpu, prefix)
        errors = float(np.max(np.abs(off[ampa]-external)))
        peaks = [float((on[ampa]-external).max()), float(on[nmda].max()), float(on[gaba].max())]
        require(np.allclose(off[ampa], external, rtol=0., atol=2e-12)
                and np.all(off[nmda] == 0.) and np.all(off[gaba] == 0.) and min(peaks) > 0.,
                "CUDA OFF recurrent current or retained external AMPA differs")
        checks[prefix] = dict(on_recurrent_peaks=peaks, off_external_ampa_error=errors, off_nmda_and_gaba_exact_zero=True)
    write(output / "report.json", dict(status="verified", config=cfg.to_dict(), cpu_cuda_on=check, currents=checks))


def responses(counts, clock, items, boundary=None):
    from decision.readout import causal_rates

    common = apply_policy(causal_rates(counts, dt_ms=.1, pool_size=240, window_ms=50.), clock, POLICY, window_ms=1000.)
    fixed = counts[:, :, 500:10501].sum(axis=-1, dtype=np.int64)
    peaks = np.partition(fixed, -2, axis=1)[:, -2:]
    rank = np.where(peaks[:, 1] == 0, -1, np.where(peaks[:, 0] == peaks[:, 1], -2, fixed.argmax(1)))
    data = accumulated.accumulate(counts, clock)
    if boundary is None:
        boundary = accumulated.background_boundary(data, EXPOSURE_MS)
    decoded = accumulated.decide(data, EXPOSURE_MS, boundary)
    choices = decoded[:, 0].astype(int)
    rotating = items[0]["control"] == "equal"
    return dict(boundary=boundary, choices=choices.tolist(), accumulated_ties=int(decoded[:, 1].sum()),
                accumulated_timeouts=int(decoded[:, 2].sum()), unique=int((choices >= 0).sum()),
                common_choices=np.asarray(common["choice"]).tolist(),
                common_non_timeout=int((~np.asarray(common["timeout"])).sum()), fixed_choices=rank.tolist(),
                preferred=preferred_response(items, choices, 3) if rotating else None,
                equal_choices=[int(choices[i]) for i,item in enumerate(items) if item["control"] == "equal"])


def check_nominal(on, off, input_batches):
    result = {}
    for arm, records in (("ON", on), ("OFF", off)):
        with np.load(records[3], allow_pickle=False) as z:
            blank = responses(z["pool_counts"], z["time_ms"], input_batches[0]["items"])
        with np.load(records[4], allow_pickle=False) as z:
            rotating = responses(z["pool_counts"], z["time_ms"], input_batches[1]["items"], blank["boundary"])
        eligible = blank["unique"] <= 1 and rotating["preferred"]["eligible"]
        result[arm] = dict(blank=blank, rotating=rotating, eligible=bool(eligible))
    return result


def evaluate(folder, model, capsule, number, arm, gpu, pci, deadline):
    import brian2 as br
    from decision.inputs import RateSchedule
    from decision.runner import _array_payload
    from decision.standalone_argument_readback import run_verified_argument_transport

    if deadline-monotonic() <= 60.:
        raise TimeoutError("Insufficient work budget for another native batch")
    folder.mkdir(parents=True, exist_ok=False)
    batch, rates, schedule = capsule.batch_input(number, arm)
    receipt = folder / "arguments.json"
    start = monotonic()
    run_verified_argument_transport(br.device, model.run_arm_args(RateSchedule(schedule), capsule.parameters, arm),
                                    receipt_path=receipt, results_directory="current_results", with_output=False)
    end = monotonic()
    switches = verify_switch_readback(receipt, capsule.parameters, arm, (32000, 8000))
    raw = _array_payload(model.collect())
    validate_counts(raw, 3)
    exact = None
    if arm == "ON":
        exact = native_equal(capsule.expected[number], raw)
    activity = folder / "activity.npz"
    with activity.open("xb") as stream:
        np.savez_compressed(stream, **{key: raw[key] for key in RAW_FIELDS}, physical_hz=rates)
    meta = dict(
        schema="goal43_t11_native_attribution_batch_v1", arm=arm, phase=batch["phase"], original_batch=number,
        native_seed=SEED, gpu=gpu, physical_pci=pci, items=batch["items"], valid_slots=valid_slots(batch),
        activity_sha256=sha(activity), argument_receipt_sha256=sha(receipt), physical_hz_sha256=array_sha(rates),
        schedule_sha256=array_sha(schedule), circuit_parameters=capsule.parameters.to_dict(),
        runtime_switches=switches, archived_on_exact=exact, native_start=start, native_end=end,
    )
    write(folder / "batch.json", meta)
    if exact is not None:
        require(exact["passed"], f"Archived exact t11 ON count/raster replay failed for batch {number}")
    return meta


def child(payload):
    import brian2 as br
    from decision.inputs import RateSchedule

    root, validation = Path(payload["root"]), Path(payload["validation_dir"])
    gpu, job = payload["gpu"], payload["job"]
    folder = root / f"gpu{gpu}"
    folder.mkdir(exist_ok=False)
    deadline = payload["deadline"]
    result = dict(status="starting", gpu=gpu, batches=[])
    start = monotonic()
    try:
        capsule = Frozen(job, payload["inputs"])
        pci = physical_device(folder)
        result["physical_pci"] = pci
        with TemporaryDirectory(prefix=f"g43-{gpu}-") as temporary:
            scratch = Path(temporary)
            with (folder / "gate.log").open("w") as log:
                try:
                    subprocess.run([sys.executable, "-u", "-m", "decision.protected_kinetic_validation",
                                    "--output", str(scratch/"gate"), "--reference", str(validation), "--k", "3"],
                                   stdout=log, stderr=subprocess.STDOUT, check=True,
                                   timeout=max(1., min(1200., deadline-monotonic())))
                finally:
                    if (scratch/"gate").exists():
                        shutil.copytree(scratch/"gate", folder/"gpu_validation", ignore=shutil.ignore_patterns("cuda_build"))
            require(read(folder/"gpu_validation/report.json")["passed"], "Archived CPU/CUDA parity gate failed")
            fixture_payload = folder / "switch_fixture_payload.json"
            write(fixture_payload, dict(setting=capsule.plan["setting"], output=str(folder/"switch_fixture"), scratch=str(scratch)))
            with (folder / "switch_fixture.log").open("w") as log:
                subprocess.run([sys.executable, "-u", "-m", WORKER_MODULE, "--switch-fixture", str(fixture_payload)],
                               stdout=log, stderr=subprocess.STDOUT, check=True,
                               timeout=max(1., min(1200., deadline-monotonic())))
            require(read(folder/"switch_fixture/report.json")["status"] == "verified", "Exact switched CUDA fixture failed")
            native_build = scratch/"native"
            schedule = RateSchedule(np.zeros((30000, 20, 3), dtype=np.float64))
            cfg = config()
            model = build(cfg, capsule.parameters, backend="cuda_standalone", stimulus_rates_hz=schedule, build_directory=native_build)
            compile_model(model, native_build)
            visible_devices = os.environ["CUDA_VISIBLE_DEVICES"]
            require(visible_devices == str(gpu), "Worker physical CUDA selector differs")
            write(folder / "compiled.json", dict(seed_proof(native_build, folder, cfg, pci), visible_devices=visible_devices))
            wait_file(root/"start_paired_nominal.json", deadline)

            records = {"ON": {}, "OFF": {}}
            for arm, indices in (("ON", ANCHORS), ("OFF", ANCHORS[:2])):
                for number in indices:
                    destination = folder / f"{'replay_on' if arm == 'ON' else 'nominal_off'}_{number:04d}"
                    records[arm][number] = destination / "activity.npz"
                    evaluate(destination, model, capsule, number, arm, gpu, pci, deadline)
                    clean_argument_arrays(br.device, native_build)
            gates = check_nominal(records["ON"], records["OFF"], capsule.plan["batches"][:2])
            write(folder/"nominal.json", dict(gpu=gpu, physical_pci=pci, arms=gates))
            wait_file(root/"paired_nominal_gate.json", deadline)
            decision = read(root/"paired_nominal_gate.json")
            if decision["status"] == "nominal_gate_failed":
                result["status"] = "nominal_gate_failed"
            else:
                require(decision["status"] == "verified", "Coordinator did not approve science batches")
                for number in SCIENCE[gpu::2]:
                    target = root / "batches" / f"batch_{number:04d}"
                    meta = evaluate(target, model, capsule, number, "OFF", gpu, pci, deadline)
                    clean_argument_arrays(br.device, native_build)
                    result["batches"].append(dict(original_batch=number, valid_slots=meta["valid_slots"]))
                    write(folder/"progress.json", dict(batches_done=len(result["batches"]), last_batch=number))
                result["status"] = "complete"
    except Exception as error:
        result.update(status="partial" if isinstance(error, (TimeoutError, subprocess.TimeoutExpired)) else "failed",
                      error=f"{type(error).__name__}: {error}")
        (folder/"failure.txt").write_text(traceback.format_exc())
    finally:
        result["wall_seconds"] = monotonic()-start
        write(folder/"result.json", result)
    return result


def clean_argument_arrays(device, build_directory):
    static = (build_directory / "static_arrays").resolve()
    for name in device.run_args_arrays:
        path = (static / name).resolve()
        if path.parent == static and path.name.startswith("init_") and path.is_file():
            path.unlink()


def run_stage(job, inputs, output, deadline, validation_dir):
    from decision.runner import _stop, gpu_preflight

    source = CODE_ROOT / "t11_attribution"
    if Path(inputs).is_dir() and Path(inputs).name == "t11_attribution":
        source = Path(inputs).resolve()
    capsule = Frozen(job, source)
    validation = Path(validation_dir).resolve()
    require(validation == CODE_ROOT / "validation_evidence/protected_kinetics",
            "Exact archived protected CPU reference required")
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    (root / "batches").mkdir()
    plan = capsule.plan
    write(root/"native_plan.json", plan)
    work_deadline = deadline-job["save_reserve_seconds"]
    result = dict(status="starting", trial_count=0, planned_image_paths=420, native_plan_sha256=plan["plan_sha256"])
    report = dict(schema=REPORT_SCHEMA, status="starting", job=job, config=config().to_dict(), result=result,
                  human_data_uploaded=False, human_fitting=False, snn_training=False,
                  recurrent_fitting=False, cpu_fallback=False, full_neurons_per_replica=2000,
                  mechanistic_system_comparison=True, primary_model_readout_changed=False)
    active = {}
    started = monotonic()

    def announce(stage):
        metadata = sorted((root/"batches").glob("batch_*/batch.json"))
        progress(root, stage, condition=f"{len(metadata)}/27 exact ownTRAIN R0 batches",
                 batches_done=len(metadata), batches_total=27,
                 remaining_work_seconds=max(0., work_deadline-monotonic()))

    try:
        report["gpu_preflight"] = gpu_preflight()
        names = report["gpu_preflight"]["gpu"].strip().splitlines()
        require(len(names) == 2 and all("T4" in line for line in names)
                and "V12.8.93" in report["gpu_preflight"]["nvcc"], "Pinned two T4/CUDA 12.8.93 required")
        for gpu in (0, 1):
            payload = root/f"gpu{gpu}_payload.json"
            write(payload, dict(job=job, gpu=gpu, inputs=str(source), root=str(root),
                                deadline=work_deadline, validation_dir=str(validation)))
            stream = (root/f"gpu{gpu}.log").open("w")
            env = worker_environment(gpu, Path(gettempdir())/f"g43-{os.getpid()}-{gpu}")
            process = subprocess.Popen([sys.executable, "-u", "-m", WORKER_MODULE, "--payload", str(payload)],
                                       env=env, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            active[gpu] = (process, stream)
        released = False
        decision = None
        next_progress = 0.
        while any(proc.poll() is None for proc, _ in active.values()):
            for proc, _ in active.values():
                if proc.poll() not in (None, 0):
                    raise ValueError("Technical worker failure; inspect preserved outputs")
            if monotonic() >= work_deadline:
                raise TimeoutError("Operational work budget exhausted")
            if not released and all((root/f"gpu{gpu}/compiled.json").is_file() for gpu in (0, 1)):
                physical = [read(root/f"gpu{gpu}/compiled.json")["physical_pci"] for gpu in (0, 1)]
                require(len(set(physical)) == 2, "One physical GPU cannot serve both workers")
                write(root/"start_paired_nominal.json", dict(physical_devices=physical))
                released = True
            if decision is None and all((root/f"gpu{gpu}/nominal.json").is_file() for gpu in (0, 1)):
                nominal = [read(root/f"gpu{gpu}/nominal.json") for gpu in (0, 1)]
                intervals = [read(root/f"gpu{gpu}/replay_on_0003/batch.json") for gpu in (0, 1)]
                overlap = max(row["native_start"] for row in intervals) < min(row["native_end"] for row in intervals)
                require(overlap and len({row["physical_pci"] for row in nominal}) == 2
                        and all(row["archived_on_exact"]["passed"] for row in intervals),
                        "Concurrent exact ON replay on two actual devices required")
                same = nominal[0]["arms"] == nominal[1]["arms"]
                require(same, "Native nominal readouts differ between the two devices")
                passed = all(arm["eligible"] for row in nominal for arm in row["arms"].values())
                decision = dict(status="verified" if passed else "nominal_gate_failed",
                                devices=nominal, measured_concurrent_ON_replay=True,
                                common_original_policy_can_be_ineligible=True, accumulated_exposure_ms=EXPOSURE_MS,
                                both_arms_eligible=passed)
                write(root/"paired_nominal_gate.json", decision)
            if monotonic() >= next_progress:
                phase = "exact_ON_anchor_and_accumulated_nominal" if released else "parallel_gpu_validation_and_compile"
                if decision and decision["both_arms_eligible"]:
                    phase = "goal43_t11_ownTRAIN_OFF"
                announce(phase)
                next_progress = monotonic()+10.
            sleep(.2)
        require(all(proc.poll() == 0 for proc, _ in active.values()) and decision is not None,
                "Native coordination ended without a preserved gate")
        sides = [read(root/f"gpu{gpu}/result.json") for gpu in (0, 1)]
        rows = [row for side in sides for row in side["batches"]]
        if decision["both_arms_eligible"]:
            require(all(side["status"] == "complete" for side in sides)
                    and sorted(row["original_batch"] for row in rows) == list(SCIENCE)
                    and sum(len(row["valid_slots"]) for row in rows) == 420, "Incomplete native data paths")
            result.update(status="complete", trial_count=420)
        else:
            require(not rows and all(side["status"] == "nominal_gate_failed" for side in sides),
                    "Scientific gate failure cannot emit image paths")
            result["status"] = "nominal_gate_failed"
        report["status"] = result["status"]
    except Exception as error:
        worker_records = [read(path) for gpu in (0, 1) if (path := root/f"gpu{gpu}/result.json").is_file()]
        status = ("partial" if isinstance(error, TimeoutError) or any(row["status"] == "partial" for row in worker_records)
                  else "failed")
        report.update(status=status, error=f"{type(error).__name__}: {error}")
        saved = [read(path) for path in (root/"batches").glob("batch_*/batch.json")]
        result.update(status=status, trial_count=sum(len(row["valid_slots"]) for row in saved))
        (root/"failure.txt").write_text(traceback.format_exc())
    finally:
        for proc, stream in active.values():
            _stop(proc)
            stream.close()
        write(root/"result.json", result)
        report["wall_seconds"] = monotonic()-started
        report["artifacts"] = {p.relative_to(root).as_posix():dict(bytes=p.stat().st_size, sha256=sha(p))
                               for p in root.rglob("*") if p.is_file() and p != root/"report.json"}
        write(root/"report.json", report)
    return report


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--payload", type=Path)
    group.add_argument("--switch-fixture", type=Path)
    args = parser.parse_args()
    if args.switch_fixture is not None:
        switch_fixture(read(args.switch_fixture))
    else:
        result = child(read(args.payload))
        raise SystemExit(0 if result["status"] in ("complete", "nominal_gate_failed") else 2)
