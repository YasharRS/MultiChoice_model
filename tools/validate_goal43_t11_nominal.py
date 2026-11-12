"""Qualify exact t11 ON/OFF with archived label-free nominal programs."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from struct import pack
from time import monotonic, process_time

import numpy as np

from behavioral.research.case_locked_readout import apply_policy
from behavioral.research.control_eligibility import preferred_response
from bridge.schedule import construct_schedule
from decision.config import WangConfig
from decision.extended import apply_values
from decision.inputs import RateSchedule
from decision.nmda_charge import apply_amplitude
from decision.readout import causal_rates
from decision.synaptic_precision import apply_synaptic
from tools import validate_goal43_t11_recurrence_switch as fixture
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read


OUT = fixture.OUT
SCHEMA = "goal43_exact_t11_nominal_recurrence_control_v1"
PREVIOUS = OUT / "t11_recurrence_switch_cpu_03.json"
PREVIOUS_SHA = "42f8f71a56cc9d13b641261765d325a81a3ae683a0321f6d15583b7661816a61"
ARCHIVE = OUT.parent / "kaggle_parallel_vision/goal33-Ax-native-20261104t233000z"
INVENTORY = ARCHIVE / "artifact_inventory/wang-g33ax-3c-t11.json"
CASES = dict(
    background_control=(3, "f99b3d661600bc2f037ca9f0b7380039db3ea61515533ab5beba8900cda5433a",
                        "76533f20b7d35f565a45e6822fdca497222d1e7ef4a822b68ea290de8ec611cc"),
    rotating_control=(4, "17473d50df4af53dde0d1b03aca3f992a3581c7405c352ab7dae45c14c148e3b",
                      "6eecec9dea04d1357fd8f6d5be55838a3c805967ddd6d6f8e1cc752ece9065f7"),
)
CFG = WangConfig(3, batch_size=20, seed=2026110201, stim_on_ms=50., stim_off_ms=1050.)
POLICY = dict(rule="gated_sustained_same_winner", threshold_hz=20., margin_hz=0., dwell_ms=50., gate_fraction=.25)
STREAMS = ("background_e", "background_i", "stimulus_e")
WATCHDOG_SECONDS = 720.
DESIGN = dict(
    purpose="Qualify the preserved common native t11 readout on actual full-neuron CPU ON/OFF trajectories before any image-bearing run.",
    controls="Exact backed-up t11 background and rotating nominal rate programs, same 20 physical slots and native seed. "
             "Twenty blanks, five equal-drive cases and fifteen weak preferred cases across the two conditions. "
             "Keep physical rates, external background, time and original t11 parameters except recurrent conductances.",
    paired="Reset Brian to the same fixed seed and hash all three complete input event streams over the integration ticks. "
           "Read back identical initial voltages and verify the physical program. CPU results do not imply CUDA anchor parity.",
    gate="Both arms: at most one non-timeout among twenty blanks. Among fifteen weak preferred controls at least half unique, "
         "preferred accuracy strictly above one third, recall positive for every option. Equal responses are reported descriptively. "
         "No threshold or drive search, and no use of human responses.",
    secondary="Fixed winner from the 1000 ms pooled spike count, exact historical inclusive input-off tick. "
              "Retain ties and silence. This diagnostic is mechanistic and cannot override the common behavioral readout gate.",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fixed(path, sha):
    reference = bind(path)
    require(reference["sha256"] == sha, f"Bound file changed: {path.name}")
    return reference


def checked(ref):
    path = Path(ref["path"])
    fixed(path, ref["sha256"])
    return path


def output_path(path):
    path = path.resolve()
    require(path.parent == OUT.resolve() and path.suffix == ".json" and not path.exists(),
            "A fresh Goal43 JSON path is required")
    return path


def plan():
    proof = fixed(PREVIOUS, PREVIOUS_SHA)
    short = read(checked(proof))
    gate = read(checked(short["registration"]))
    metadata, _ = fixture.registration()
    require(short["exact_on_fields"] == 20 and short["neurons"] == 2000
            and gate["source"] == metadata["source"] and gate["circuit"] == metadata["circuit"]
            and gate["original_graph"] == metadata["original_graph"], "Exact CPU switch proof is required")
    inventory = read(INVENTORY)
    require(inventory["backup_complete"] and inventory["session_status"] == "COMPLETE"
            and inventory["version_number"] == 1, "Preserved t11 exact archive required")
    results = {}
    for name, (i, json_sha, npz_sha) in CASES.items():
        prefix = f"human_outputs/batches/batch_{i:04d}/"
        files = {}
        for suffix, digest in (("batch.json", json_sha), ("activity.npz", npz_sha)):
            row, = [item for item in inventory["files"] if item["name"] == prefix+suffix]
            path = Path(row["local_path"])
            require(row["backup_status"] == "verified" and row["sha256"] == digest
                    and path.is_relative_to(Path(inventory["local_directory"])), "Archived nominal artifact differs")
            files[suffix] = fixed(path, digest)
        case = read(checked(files["batch.json"]))
        require(case["phase"] == name and case["setting"]["id"] == "joint-2ea97de7c3e9"
                and case["setting"]["circuit"] == metadata["circuit"] and case["native_seed"] == CFG.seed
                and case["decision_readout_policy"] == POLICY and case["input_window_ms"] == [50,1050.]
                and case["valid_slots"] == list(range(CFG.batch_size)), "Nominal metadata differs")
        results[name] = dict(files=files, items=case["items"])
    return dict(schema=SCHEMA, status="locked_before_nominal_integration", design=DESIGN, config=CFG.to_dict(),
                common_readout=POLICY, source=bind(__file__), switch_proof=proof, graph=metadata["original_graph"],
                original_circuit=metadata["circuit"], controls=results, held_outcomes_allowed=False)


def schedule(case, name):
    with np.load(checked(case["files"]["activity.npz"]), allow_pickle=False) as archive:
        evidence, gain = archive["input_evidence"], float(archive["gain_hz"])
    require(evidence.shape == (20,30,3) and gain == 596.4574827747628, "Exact archived evidence shape/gain required")
    np.testing.assert_array_equal(evidence, np.broadcast_to(evidence[:,:1],evidence.shape))
    expected = np.zeros((20,3))
    for slot, item in enumerate(case["items"]):
        if name == "rotating_control":
            target = slot%4-1
            require(item["preferred"] == target and item["control"] == ("equal" if target < 0 else "preferred"),
                    "Rotating preference or equal slot differs")
            expected[slot] = 40. if target < 0 else 34.88
            if target >= 0:
                expected[slot,target] = 50.24
        else:
            require(item["control"] == "background", "Blank slot differs")
    np.testing.assert_allclose(evidence[:,0]*gain, expected, rtol=0., atol=1e-12)
    rates = construct_schedule(evidence, gain, dt_ms=CFG.dt_ms, duration_ms=CFG.duration_ms,
                               onset_ms=CFG.stim_on_ms, offset_ms=CFG.stim_off_ms)
    return RateSchedule(rates, dt_ms=CFG.dt_ms)


def integrate(builder, graph, parameters, schedule, arm, deadline, name):
    import brian2 as br

    require(br.__version__ == "2.10.1" and np.__version__ == "2.2.6", "Pinned local Wang runtime required")
    model = builder(graph)(CFG, parameters=parameters.core(), stimulus_rates_hz=schedule)
    apply_values(model, parameters)
    apply_amplitude(model, parameters)
    apply_synaptic(model, parameters)
    for group in (model.E, model.I):
        group.recurrent_ampa = float(arm == "ON")
        if arm == "OFF":
            group.fit_inhibition = 0.
            group.fit_nmda_conductance = 0.

    initial = {label:sha256(np.asarray(g.V[:]/br.mV,dtype="<f8")).hexdigest()
               for label,g in (("e",model.E),("i",model.I))}
    digests = {label:sha256() for label in STREAMS}
    event_counts = dict.fromkeys(STREAMS, 0)
    observed_ticks = 0

    @br.network_operation(when="after_thresholds")
    def hash_exogenous_events():
        nonlocal observed_ticks
        for label in STREAMS:
            values = np.asarray(model.objects[label].spikes, dtype="<i4")
            digests[label].update(pack("<I", len(values)))
            digests[label].update(values)
            event_counts[label] += len(values)
        observed_ticks += 1

    def progress(elapsed, completed, start, duration):
        print(f"{arm} {name} {completed:.0%} elapsed {float(elapsed/br.second):.1f}s", flush=True)
        if monotonic() > deadline:
            raise TimeoutError("Nominal control exceeded operational watchdog")

    model.network.add(hash_exogenous_events)
    model.run(report=progress, report_period=15*br.second)
    result = model.collect()
    require(observed_ticks == 30000, "Incomplete input event hash coverage")
    counts = np.array(result["pool_counts"],copy=True)
    clock = np.array(result["time_ms"],copy=True)
    require(counts.shape == (20,3,30000) and counts.max() <= 240 and counts.dtype.kind in "ui", "Unexpected native counts")
    np.testing.assert_allclose(clock, np.arange(30000)*CFG.dt_ms, rtol=0., atol=1e-8)
    return counts,clock,dict(initial_voltages=initial, streams={label:value.hexdigest() for label,value in digests.items()},
                             event_counts=event_counts, hash_covered_ticks=observed_ticks)


def decode(counts, clock, items, name):
    native = apply_policy(causal_rates(counts, dt_ms=CFG.dt_ms, pool_size=CFG.pool_size), clock, POLICY,
                          window_ms=1000.)
    totals = counts[:,:,500:10501].sum(2)
    strongest = totals.max(1)
    equal_maxima = (totals == strongest[:,None]).sum(1)
    fixed = np.where(strongest == 0, -1, np.where(equal_maxima == 1, totals.argmax(1), -2))
    result = dict(native_choices=native["choice"].tolist(), native_ties=int(native["tie"].sum()),
                  native_timeouts=int(native["timeout"].sum()), fixed_count_choices=fixed.tolist(),
                  fixed_count_silences=int(np.sum(fixed == -1)), fixed_count_ties=int(np.sum(fixed == -2)))
    if name == "background_control":
        result["native_crossings"] = int((~native["timeout"]).sum())
        result["passes"] = result["native_crossings"] <= 1
    else:
        result["preferred"] = preferred_response(items, native["choice"], CFG.n_choices)
        result["equal_native_choices"] = [x for x,i in zip(result["native_choices"],items,strict=True) if i["control"] == "equal"]
        result["passes"] = result["preferred"]["eligible"]
    return result


def run(lock_path, sha, arm, output):
    output = output_path(output)
    ref = fixed(lock_path, sha)
    lock = read(checked(ref))
    require({k:v for k,v in lock.items() if k != "recorded_at"} == plan(), "Preregistered nominal design differs")
    _, parameters = fixture.registration()
    destination = output.with_suffix("")
    destination.mkdir()
    wall, cpu = monotonic(), process_time()
    reports = {}
    try:
        with reserve(OUT.parent/"cpu_fit_slots", timeout=30):
            for name, case in lock["controls"].items():
                counts,clock,proof = integrate(fixture.switched_builder, checked(lock["graph"]), parameters,
                                               schedule(case,name), arm, wall+WATCHDOG_SECONDS, name)
                raw = destination/(name+".npz")
                np.savez_compressed(raw, pool_counts=counts, time_ms=clock)
                reports[name] = dict(raw=bind(raw), pair_proof=proof, result=decode(counts,clock,case["items"],name))
                fixture.save_new(destination/(name+".json"), reports[name])
        return fixture.save_new(output, dict(schema=SCHEMA, status="completed", arm=arm, registration=ref,
                                             reports=reports, human_rows_opened=False, held_outcomes_opened=False,
                                             new_image_paths=0, cpu_seconds=process_time()-cpu,
                                             wall_seconds=monotonic()-wall, recorded_at=now()))
    except Exception as exc:
        fixture.save_new(output, dict(schema=SCHEMA, status="technical_failure", arm=arm, registration=ref,
                                      partial_cases=reports, error=f"{type(exc).__name__}: {exc}",
                                      cpu_seconds=process_time()-cpu, wall_seconds=monotonic()-wall, recorded_at=now()))
        raise


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("register","run"):
        sub = commands.add_parser(command)
        sub.add_argument("--output", type=Path, required=True)
        if command == "run":
            sub.add_argument("--registration", type=Path, required=True)
            sub.add_argument("--sha256", required=True)
            sub.add_argument("--arm", choices=("ON","OFF"), required=True)
    args = parser.parse_args()
    if args.command == "register":
        print(fixture.save_new(output_path(args.output),dict(**plan(),recorded_at=now())))
    else:
        print(run(args.registration,args.sha256,args.arm,args.output))


if __name__ == "__main__":
    main()
