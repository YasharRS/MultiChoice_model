"""Verify one outcome-blind K3 equal-area GABA axis on the exact protected t11 center."""

from argparse import ArgumentParser
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from behavioral.research.case_locked_readout import apply_policy
from behavioral.research.control_eligibility import preferred_response
from decision.config import WangConfig
from decision.inputs import RateSchedule
from decision.readout import causal_rates
from decision.synaptic_precision import SynapticCircuit, build_synaptic_network
from tools.audit_goal37_k3_readout_bounds import POLICY, bind, checked, read
from tools.cpu_fit_slots import reserve

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent / "work"
OUT = WORK / "pooled_human_fit_20261112_v40"
ARCHIVE_LOCK = WORK / "pooled_human_fit_20261111_v37/K3_t11_readout_bound_registration_01.json"
JOINT = WORK / "pooled_human_fit_20261111_v38/K3_joint_fixed_time_diagnostic_01.json"
RIVALS = WORK / "pooled_human_fit_20261111_v38/K3_same_time_rival_bound_01.json"
FIXED_HEAD = WORK / "pooled_human_fit_20261111_v38/fixed_head_next_block_diagnostic_01.json"
CLOSED_SEARCH = WORK / "pooled_human_fit_20261112_v39/k3_t11_intrinsic_archive_01.json"
BRACKET = (.9, 1., 1.1)
TARGET_DT = .1
EXACT_T11_GABA_MS = 4.886333732604981
SCHEMA = "goal40_k3_equal_area_gaba_fixture_v1"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def save_new(path, document):
    path = path.resolve()
    require(path.parent == OUT.resolve(), "Use a fresh path under the Goal40 work directory")
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(document, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return bind(path)


def archive_file(inventory, name):
    row, = (item for item in inventory["files"] if item["name"] == name)
    path = Path(row["local_path"]).resolve(strict=True)
    require(row["backup_status"] == "verified"
            and path.is_relative_to(Path(inventory["local_directory"]).resolve())
            and path.stat().st_size == row["size_bytes"], "Exact archived activity or receipt required")
    return checked(dict(path=str(path), sha256=row["sha256"]))


def protected():
    lock = read(ARCHIVE_LOCK)
    inventory = read(checked(lock["exact_job_inventory"]))
    bank = read(checked(lock["native_bank"]))
    objective = read(checked(lock["exact_t11_objective"]))
    report_path = archive_file(inventory, "human_outputs/report.json")
    report = read(report_path)
    values = report["optimized_circuit_parameters"]
    names = SynapticCircuit.__dataclass_fields__
    center = SynapticCircuit(**{name: values[name] for name in names})
    require(center.to_dict() == values and center.gaba_decay_ms == EXACT_T11_GABA_MS
            and center.inhibition_scale == 1., "t11 inhibitory center differs")
    native, = (job for job in bank["jobs"] if job["job"] == inventory["job"] == "wang-g33ax-3c-t11")
    config = report["config"]
    require(bank["status"] == native["status"] == "verified" and native["inventory"] == lock["exact_job_inventory"]
            and inventory["version_number"] == 1 and inventory["backup_complete"] is True
            and report["status"] == "complete" and report["circuit_variant"] == "six_intrinsic_native_runtime_v30"
            and report["result"]["full_neurons_per_replica"] == 2000
            and (config["n_choices"], config["batch_size"], config["n_e"], config["n_i"], config["pool_size"])
            == (3, 20, 1600, 400, 240)
            and (config["duration_ms"], config["dt_ms"], config["stim_on_ms"], config["stim_off_ms"])
            == (3000., TARGET_DT, 50., 1050.)
            and report["job"]["decision_readout"] == lock["archived_policy"] == POLICY
            and objective["actual_output_head_sha256"] == lock["frozen_head_sha256"]
            and objective["native_controls_eligible"] is True
            and objective["held_human_outcomes_read"] is False
            and objective["ownTRAIN_native_paths"] == 420
            and objective["full_presented_native_images"] == 540, "Protected exact t11 identity differs")
    return lock, inventory, report, report_path, center


def circuit(center, factor):
    require(factor in BRACKET, "Use only the registered symmetric technical bracket")
    return replace(center, gaba_decay_ms=center.gaba_decay_ms * factor,
                   inhibition_scale=center.inhibition_scale / factor)


def register(output):
    lock, inventory, report, report_path, center = protected()
    rivals, joint = read(RIVALS), read(JOINT)
    focal = rivals["focal_cow92"]
    require(focal["baseline_counts"][1] == 3 and focal["eligible_count_upper"][1] == 19
            and rivals["paths_with_multiple_ready_populations"] == 387
            and joint["status"] == "constructive_witness_found"
            and rivals["held_outcomes_read"] is joint["held_outcomes_read"] is False,
            "Positive support-only evidence differs")
    return save_new(output, dict(schema=SCHEMA, status="sealed_before_technical_measurement",
        prior_technical_attempt=bind(OUT / "k3_equal_area_gaba_failure_01.json"),
        source=bind(__file__), archive_lock=bind(ARCHIVE_LOCK), exact_t11_report=bind(report_path),
        archive_inventory=lock["exact_job_inventory"], original_protocol=lock["protocol"],
        t11_objective=lock["exact_t11_objective"], frozen_head_sha256=lock["frozen_head_sha256"],
        native_ref=inventory["ref"], version=inventory["version_number"], native_config=report["config"],
        original_readout=POLICY, center=center.to_dict(),
        technical_factors=list(BRACKET), technical_circuits=[circuit(center,f).to_dict() for f in BRACKET],
        evidence=dict(same_time_rivals=bind(RIVALS), joint_optimistic_witness=bind(JOINT),
                      conditional_prior_same_area_proposal=bind(FIXED_HEAD),
                      closed_joint_recurrence_coordinates=bind(CLOSED_SEARCH)),
        method="For each f, multiply the exact t11 GABA tau by f and divide both E/I postsynaptic "
               "inhibitory jump coefficients by f. At dt=.1 ms, Euler infinite discrete "
               "impulse area is jump*tau. Finite windows retain different tails. "
               "No claim about realized current, recurrence, voltage, or behavior.",
        scope="Both factors are technical checks. No behavioral dose, direction, or new GPU run is selected.",
        qualification="A new ownTRAIN, source-group-stable non-oracle finding must justify a direction "
                      "before a blinded native pilot. Require exact t11 raw zero-delta replay, CPU/CUDA "
                      "dense/population and device argument proofs, and matched blank, equal and preferred "
                      "controls. Then use paired t11 sensory schedules, original seed/slots, original "
                      "gated readout and held-blind original JSD, accuracy, bias, tie and omission guards. "
                      "Apply the same time/confidence model only to an eligible native point. A conditional "
                      "rival support ceiling alone cannot show a direction will help.",
        original_ownTRAIN_paths=420, original_ownTRAIN_rows=8400,
        raw_human_rows_read=False, held_human_outcomes_read=False, GPU_execution=False, native_image_paths=0))


def replay_controls(inventory, report, center):
    output = {}
    name = report["job"]["native_plan"]["batches"][3]["setting"]["id"]
    for phase in ("background_control", "rotating_control"):
        batch, = (row for row in report["result"]["batches"] if row["phase"] == phase and row["candidate"] == name)
        prefix = f"human_outputs/batches/batch_{batch['index']:04d}/"
        meta_path = archive_file(inventory, prefix + "batch.json")
        meta = read(meta_path)
        receipt = meta["runtime_argument_receipt"]
        receipt_path = archive_file(inventory, "human_outputs/" + receipt["relative_path"])
        require(bind(receipt_path)["sha256"] == receipt["sha256"]
                and meta["circuit_parameters"] == center.to_dict()
                and meta["decision_readout_policy"] == POLICY and meta["valid_slots"] == list(range(20)),
                "t11 operating controls are not at its exact center")
        receipt_doc = read(receipt_path)
        payload = receipt_doc["readback_payload"]
        readback_path = archive_file(inventory, "human_outputs/argument_receipts/" + payload["file_name"])
        require(bind(readback_path)["sha256"] == payload["sha256"], "Protected physical readback differs")
        with np.load(readback_path, allow_pickle=False) as arrays:
            for suffix, n in (("e", 1600), ("i", 400)):
                require(np.array_equal(arrays[f"wang_{suffix}.fit_tau_gaba"],
                                       np.full(20*n, center.gaba_decay_ms/1000.))
                        and np.array_equal(arrays[f"wang_{suffix}.fit_inhibition"],
                                           np.full(20*n, center.inhibition_scale)),
                        "Archived inhibitory setting does not match actual device arrays")
        activity = archive_file(inventory, prefix + "activity.npz")
        require(bind(activity)["sha256"] == meta["artifacts"]["activity.npz"]["sha256"],
                "Archived control array is inconsistent with its own metadata")
        with np.load(activity, allow_pickle=False) as raw:
            counts, clock = raw["pool_counts"], raw["time_ms"]
        require(counts.shape == (20,3,30000) and np.allclose(clock,np.arange(30000)*TARGET_DT,rtol=0,atol=1e-8),
                "Archived control trajectories have incorrect shape or clock")
        decoded = apply_policy(causal_rates(counts, dt_ms=TARGET_DT, pool_size=240, window_ms=50.),
                               clock, POLICY, window_ms=1000.)
        result = (dict(crossings=int(np.count_nonzero(~decoded["timeout"])), n=20)
                  if phase == "background_control" else preferred_response(meta["items"], decoded["choice"],3))
        output[phase] = dict(result=result, activity=bind(activity), device_readback=bind(readback_path))
    return output


def impulse(center):
    import brian2 as br

    br.set_device("runtime")
    br.start_scope()
    br.prefs.codegen.target = "numpy"
    br.defaultclock.dt = TARGET_DT * br.ms
    cases = [circuit(center,f) for f in BRACKET]
    tau_values_ms = np.array([x.gaba_decay_ms for x in cases])
    jump = np.array([x.inhibition_scale for x in cases])
    cells = br.NeuronGroup(len(cases), "dg/dt=-g/tau : 1\ntau : second (constant)",method="euler")
    cells.tau = tau_values_ms * br.ms
    cells.g = jump
    monitor = br.StateMonitor(cells,"g",record=True,when="start")
    br.Network(cells,monitor).run(3000. * br.ms)
    actual = np.asarray(monitor.g)
    decay = 1. - TARGET_DT/tau_values_ms
    expected = jump[:,None] * decay[:,None] ** np.arange(actual.shape[1])
    area = actual.sum(axis=1)*TARGET_DT
    infinite = jump*tau_values_ms
    analytic = infinite*(1.-decay**actual.shape[1])
    early_area = actual[:,:100].sum(axis=1)*TARGET_DT
    require(actual.shape == (3,30000) and np.allclose(actual,expected,rtol=1e-12,atol=1e-13)
            and np.allclose(area,analytic,rtol=1e-12,atol=1e-13)
            and np.allclose(infinite,infinite[1],rtol=0,atol=2e-15)
            and early_area[0] > early_area[1] > early_area[2], "Equal-area impulse proof failed")
    return dict(impulse_tau_ms=tau_values_ms.tolist(), normalized_jump=jump.tolist(),
                analytic_infinite_area_ms=infinite.tolist(), executed_3000ms_area_ms=area.tolist(),
                executed_first_10ms_area_ms=early_area.tolist(),
                max_analytic_state_difference=float(np.max(np.abs(actual-expected))),
                auxiliary_cells=3, auxiliary_not_neural_data=True)


def transport(center, native_config):
    import brian2 as br

    cfg = WangConfig(n_choices=3,batch_size=20,dt_ms=TARGET_DT,duration_ms=10.,
                     stim_on_ms=1.,stim_off_ms=9.,seed=native_config["seed"])
    schedule = RateSchedule(np.zeros((100,20,3)), dt_ms=TARGET_DT)
    rows = [circuit(center, BRACKET[i%3]) for i in range(20)]
    graph = build_synaptic_network(cfg,parameters=center,backend="numpy",stimulus_rates_hz=schedule)
    params = graph.run_args(schedule,rows)
    args = {f"{key.group_name}.{key.name}":np.asarray(value) for key,value in params.items()
            if hasattr(key,"group_name")}
    graph.set_parameters(rows)
    readbacks = {}
    for n, suffix, group in ((cfg.n_e,"e",graph.E),(cfg.n_i,"i",graph.I)):
        expected_tau = np.repeat([x.gaba_decay_ms for x in rows],n) * float(br.ms)
        expected_weight = np.repeat([x.inhibition_scale for x in rows],n)
        for variable, expected, actual in (
            ("fit_tau_gaba",expected_tau,np.asarray(group.fit_tau_gaba[:]/br.second)),
            ("fit_inhibition",expected_weight,np.asarray(group.fit_inhibition[:]))
        ):
            key = f"wang_{suffix}.{variable}"
            require(np.array_equal(args[key], expected) and np.array_equal(actual, expected),
                    "Transport readback changed a replica or population value")
            readbacks[key] = dict(elements=len(expected), sha256=sha256(actual.tobytes()).hexdigest())
    return dict(replica_count=cfg.batch_size, neurons_per_replica=cfg.n_e+cfg.n_i,
                duration_ms=cfg.duration_ms, runtime_variables=readbacks, isolated_parameters=True,
                standalone_device_run_performed=False)


def verify(registration, digest, output):
    start, cpu = perf_counter(), process_time()
    lock_ref = bind(registration)
    reg = read(registration)
    require(lock_ref["sha256"] == digest and reg["schema"] == SCHEMA and reg["source"] == bind(__file__)
            and reg["technical_factors"] == list(BRACKET), "Use the exact prospective technical registration")
    for path in ("archive_lock","archive_inventory","exact_t11_report","original_protocol","t11_objective"):
        checked(reg[path])
    for ref in reg["evidence"].values():
        checked(ref)
    _, inventory, report, _, center = protected()
    require(reg["center"] == center.to_dict() and reg["native_config"] == report["config"]
            and reg["technical_circuits"] == [circuit(center,f).to_dict() for f in BRACKET],
            "Locked physical center or exact t11 bracket changed")
    with reserve(WORK/"cpu_fit_slots", timeout=120):
        controls = replay_controls(inventory,report,center)
        measures = impulse(center)
        arguments = transport(center,report["config"])
    return save_new(output,dict(schema=SCHEMA,status="verified_technical_CPU_only",registration=lock_ref,
        exact_t11_center=center.to_dict(), archived_controls=controls, executed_impulse=measures,
        verified_full_geometry_transport=arguments, selected_scientific_direction=False,
        technical_ready_only=True, raw_human_rows_read=False,held_human_outcomes_read=False,
        GPU_execution=False,native_image_paths=0,process_seconds=process_time()-cpu,wall_seconds=perf_counter()-start))


def main():
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action",required=True)
    lock = sub.add_parser("register")
    run = sub.add_parser("verify")
    run.add_argument("--registration",type=Path,required=True)
    run.add_argument("--sha256",required=True)
    for item in (lock,run):
        item.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    print(register(args.output) if args.action=="register" else verify(args.registration,args.sha256,args.output))


if __name__ == "__main__":
    main()
