"""Independently verify and decode the exact paired t11 CUDA bank before human access."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import fields
from hashlib import sha256
from pathlib import Path
import re
from time import perf_counter, process_time

import numpy as np
from threadpoolctl import threadpool_limits

from behavioral.research import accumulated_readout as accumulator
from behavioral.research.control_eligibility import preferred_response
from behavioral.research.dual_gpu import native_equal
from behavioral.research.joint_intrinsic_image_gpu import validate_counts
from bridge.schedule import construct_schedule
from decision.config import WangConfig
from decision.goal43_recurrence import physical_switches
from decision.inputs import RateSchedule
from decision.synaptic_precision import SynapticCircuit, parameter_vectors
from decision.validation import deterministic_replay
from tools import audit_goal42_k3_conv2_increment as own
from tools import build_goal41_k3_t11_focal_r10 as original
from tools import run_goal43_t11_recurrence as launcher
from tools import validate_goal43_t11_nominal as nominal
from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.score_goal43_t11_recurrence import BANK_SCHEMA, PROPOSAL, PROPOSAL_SHA
from tools.verify_private_gpu_submission import verify_pinned_worker
from tools.windows_artifact_inventory import WindowsArtifactInventory


OUT = nominal.OUT
PREFIX = "human_outputs/"
BATCHES = tuple(range(5,32))
EPOCH = 250
DEVICE = re.compile(r"[0-9a-fA-F]{4,8}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]")
SEED_SOURCE = re.compile(r"random_number_buffer\.set_seed\(\s*(\d+)ULL\s*\)\s*;")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def arrays(path):
    with np.load(path, allow_pickle=False) as z:
        return {k:z[k] for k in z.files}


def original_inventory():
    refs = original.archived_inputs()[-1]
    path = original.checked(refs["original_t11_inventory"])
    inv = read(path)
    require(inv["ref"] == "aahm18766/wang-g33ax-3c-t11-20261104t233000z"
            and inv["version_number"] == 1 and inv["backup_complete"], "Exact original t11 version required")
    return inv, bind(path)


def original_batch(inv, batch):
    root = f"{PREFIX}batches/batch_{batch:04d}/"
    meta = original.archive_artifact(inv, root+"batch.json")
    raw = original.archive_artifact(inv, root+"activity.npz")
    data = arrays(raw)
    validate_counts(data,3)
    hz = data["input_evidence"]*float(data["gain_hz"])
    require(hz.shape == (20,30,3) and hz.dtype == np.float64
            and np.isfinite(hz).all() and (hz >= 0.).all(), "Protected input geometry differs")
    return read(meta), data, hz, dict(metadata=bind(meta),activity=bind(raw))


def argument_arrays(inv, base, stem, circuit, arm, sizes):
    path = inv.get(base+stem+".json")
    payload = inv.get(base+stem+".readback.npz")
    receipt = inv.json(base+stem+".json")
    p = bind(payload)
    require(p["sha256"] == receipt["readback_payload"]["sha256"]
            and payload.stat().st_size == receipt["readback_payload"]["bytes"]
            and receipt["readback_payload"]["file_name"] == stem+".readback.npz"
            and receipt["status"] == "device_run_completed_readback_verified"
            and all(row["passed"] for row in receipt["parameter_readback"]),
            "Actual runtime readback is outside its published companion artifact")
    z = arrays(payload)
    switches = physical_switches(circuit,arm)
    for name,expected in switches.items():
        match = [v for key,v in z.items() if key.rsplit(".",1)[-1] == name]
        require(sorted(v.size for v in match) == sorted(sizes)
                and all(np.isfinite(v).all() and np.all(v == expected) for v in match),
                "Actual recurrent scale differs")
    return z,dict(recurrent=switches,actual_arguments=bind(path),readback=p)


def args_proof(inv, base, meta, circuit, arm, vectors, hz):
    z,proof = argument_arrays(inv,base,"arguments",circuit,arm,(32000,8000))
    require(proof["actual_arguments"]["sha256"] == meta["argument_receipt_sha256"]
            and proof["recurrent"] == meta["runtime_switches"], "Run-time parameter receipt differs")
    for field, expected in (("fit_wp",(vectors["wp"],)), ("fit_wm",(vectors["wm"],)),
                            ("fit_tau_nmda",(vectors["tau_nmda_ms"]*.001,)),
                            ("fit_tau_ampa",(vectors["ampa_decay_ms_e"]*.001,vectors["ampa_decay_ms_i"]*.001)),
                            ("fit_tau_gaba",(vectors["gaba_decay_ms_e"]*.001,vectors["gaba_decay_ms_i"]*.001)),
                            ("fit_sensory_jump",(vectors["sensory_event_scale_e"],vectors["sensory_event_scale_i"])),
                            ("tau",(vectors["excitatory_tau_ms"]*.001,vectors["inhibitory_tau_ms"]*.001)),
                            ("rates",(vectors["background_e_hz"],vectors["background_i_hz"]))):
        actual = sorted((v for key,v in z.items() if key.rsplit(".",1)[-1] == field),key=lambda x:x.size)
        wanted = sorted(expected,key=lambda x:x.size)
        require(len(actual) == len(wanted) and all(a.shape == w.shape and np.allclose(a,w,rtol=0.,atol=1e-12)
                for a,w in zip(actual,wanted,strict=True)), f"Actual nonrecurrent vectors differ: {field}")
    schedule = construct_schedule(hz,1.,offset_ms=1050.)
    packed = RateSchedule(schedule).packed(nominal.CFG)
    timed, = (r for r in inv.json(base+"arguments.json")["arrays"] if r["kind"] == "TimedArray")
    require(meta["physical_hz_sha256"] == sha256(hz.tobytes()).hexdigest()
            and meta["schedule_sha256"] == sha256(schedule.tobytes()).hexdigest()
            and timed["shape"] == [30000,80] and timed["dtype"] == "float64"
            and timed["sha256"] == sha256(packed.tobytes()).hexdigest(), "Physical TimedArray bytes differ")
    return proof


def verify_short_fixture(inv, base, circuit):
    root = base+"switch_fixture/"
    report = inv.json(root+"report.json")
    cfg = WangConfig(3,batch_size=1,duration_ms=10.,stim_on_ms=1.,stim_off_ms=9.,seed=nominal.CFG.seed)
    require(report["status"] == "verified" and report["config"] == cfg.to_dict()
            and report["cpu_cuda_on"]["passed"], "Official switch fixture did not pass")
    tape,_,_ = deterministic_replay(cfg)
    on,off = (arrays(inv.get(root+arm+"_states.npz")) for arm in ("on","off"))
    for prefix in ("e","i"):
        external = nominal.fixture.expected_external(cfg,circuit,tape,on,prefix)
        gampa,gnmda,ggaba = [prefix+"_state_"+name for name in ("gea","gen","gi")]
        require(np.allclose(off[gampa],external,rtol=0.,atol=2e-12)
                and np.all(off[gnmda] == 0.) and np.all(off[ggaba] == 0.)
                and min(float((on[gampa]-external).max()),float(on[gnmda].max()),float(on[ggaba].max())) > 0.,
                "Independently replayed OFF current isolation failed")
    return dict(report=bind(inv.get(root+"report.json")),
                switches={arm:argument_arrays(inv,root,arm.lower()+"_arguments",circuit,arm,(1600,400))[1]
                          for arm in ("ON","OFF")})


def verify_batch(inv,base,batch,arm,expected_hz,circuit,vectors):
    raw = arrays(inv.get(base+"activity.npz"))
    meta = inv.json(base+"batch.json")
    validate_counts(raw,3)
    ref = bind(inv.get(base+"activity.npz"))
    require(meta["arm"] == arm and meta["original_batch"] == batch and meta["native_seed"] == nominal.CFG.seed
            and meta["activity_sha256"] == ref["sha256"] and DEVICE.fullmatch(meta["physical_pci"])
            and meta["native_end"] > meta["native_start"] and meta["circuit_parameters"] == circuit.to_dict(),
            "Published physical batch identity differs")
    np.testing.assert_array_equal(raw["physical_hz"],expected_hz)
    require(raw["physical_hz"].dtype == np.float64, "Native Hz readback precision differs")
    proof = args_proof(inv,base,meta,circuit,arm,vectors,expected_hz)
    return raw,meta,dict(raw=ref,args=proof)


def fixed_counts(raw):
    z = accumulator.accumulate(raw["pool_counts"],raw["time_ms"])
    return np.where(z.terminal_silent,4,np.where(z.terminal_tie,3,z.terminal_leader))


def decoded(raw,bound):
    z = accumulator.decide(accumulator.accumulate(raw["pool_counts"],raw["time_ms"]),EPOCH,bound)
    result = np.where(z[:,1] > 0.,3,np.where(z[:,2] > 0.,4,z[:,0])).astype(int)
    require(np.isin(result,np.arange(5)).all(),"Invalid accumulated readout")
    return result


def nominal_gate(inv,archive,circuit,vectors):
    originals = {i:original_batch(archive,i) for i in (3,4,5)}
    rows = []
    devices, overlaps = [], []
    for gpu in (0,1):
        base = PREFIX+f"gpu{gpu}/"
        compiled = inv.json(base+"compiled.json")
        result = inv.json(base+"result.json")
        pci = compiled["physical_pci"]
        generated = inv.bound(base+"generated_main.cu",compiled["generated_main"])
        require(DEVICE.fullmatch(pci) and result["physical_pci"] == pci
                and compiled["visible_devices"] == str(gpu)
                and compiled["config"] == nominal.CFG.to_dict()
                and compiled["seed"] == compiled["rng_literal"] == nominal.CFG.seed
                and SEED_SOURCE.findall(generated.read_text(encoding="utf-8")) == [str(nominal.CFG.seed)]
                and re.fullmatch(r"[0-9a-f]{64}",compiled["binary_sha256"])
                and compiled["binary_bytes"] > 0, "Physical device/compiled geometry or seed differs")
        devices.append(pci)
        raw_cases = {"ON":{},"OFF":{}}
        proofs = {}
        for batch in (3,4,5):
            old_meta,old_raw,hz,old_ref = originals[batch]
            raw,meta,proof = verify_batch(inv,base+f"replay_on_{batch:04d}/",batch,"ON",hz,circuit,vectors)
            require(meta["physical_pci"] == pci and native_equal(old_raw,raw)["passed"],
                    "Canonical saved ON raster, count or clock parity failed")
            if batch == 3:
                overlaps.append((meta["native_start"],meta["native_end"]))
            raw_cases["ON"][batch] = raw
            proofs[f"ON_{batch}"] = dict(original=old_ref,execution=proof)
            if batch != 5:
                raw,meta,proof = verify_batch(inv,base+f"nominal_off_{batch:04d}/",batch,"OFF",hz,circuit,vectors)
                require(meta["physical_pci"] == pci, "Nominal OFF device differs")
                raw_cases["OFF"][batch] = raw
                proofs[f"OFF_{batch}"] = proof
        eligibility = {}
        for arm,raw in raw_cases.items():
            blank = accumulator.accumulate(raw[3]["pool_counts"],raw[3]["time_ms"])
            bound = accumulator.background_boundary(blank,EPOCH)
            quiet = int((decoded(raw[3],bound) < 3).sum())
            preference = decoded(raw[4],bound)
            preferred = preferred_response(originals[4][0]["items"],np.where(preference < 3,preference,-1),3)
            eligibility[arm] = dict(boundary=bound,blank_unique=quiet,preferred=preferred,
                                    passed=quiet <= 1 and preferred["eligible"])
        require(inv.json(base+"gpu_validation/report.json")["passed"], "Archived CPU/CUDA gate failed")
        rows.append(dict(device=gpu,pci=pci,nominal=eligibility,batches=proofs,generated_main=bind(generated),
                         switch_fixture=verify_short_fixture(inv,base,circuit)))
    require(len(set(devices)) == 2 and max(x[0] for x in overlaps) < min(x[1] for x in overlaps),
            "Actual two-device native overlap is required")
    require(all(rows[0]["nominal"][arm] == rows[1]["nominal"][arm] for arm in ("ON","OFF")),
            "The two devices differ on the matched nominal readout")
    return rows,devices


def collect(jobs, scoring, output):
    cpu, wall = process_time(),perf_counter()
    require(output.resolve().parent == OUT.resolve() and not output.exists(),"Use a new Goal43 bank")
    job,fingerprint,state_path,_ = launcher.context(jobs.resolve(strict=True))
    work = state_path.parent
    deployment, official = (bind(work/name) for name in ("terminal_deployment_01.json","server_submission_validation_01.json"))
    saved = read(deployment["path"])["jobs"][job["job"]]
    proof = read(official["path"])
    server, = proof["jobs"]
    require(saved["status"] == "COMPLETE" and saved["version_number"] == server["version"] == 1
            and saved["ref"] == server["ref"] == job["kernel_slug"]
            and saved["source_fingerprint"] == server["source_fingerprint"] == fingerprint
            and proof["status"] == "verified" and proof["jobs_manifest_sha256"] == bind(jobs)["sha256"]
            and server["is_private"] and server["enable_gpu"] and server["requested_machine"] == "NvidiaTeslaT4",
            "Exact terminal, official private version required")
    inv = WindowsArtifactInventory(work/"artifact_inventory"/(job["job"]+".json"),job,saved,work)
    require(inv.value["backup_complete"] and inv.value["session_status"] == "COMPLETE"
            and not inv.value["listing_stale"] and not inv.unavailable, "All published artifacts must be preserved")
    runtime = verify_pinned_worker(job,server,inv)
    require(inv.json(PREFIX+"native_plan.json") == job["native_plan"], "Executed physical plan differs")
    proposal = own.fixed(PROPOSAL,PROPOSAL_SHA)
    scoring_ref = own.fixed(scoring,launcher.SCORING_SHA)
    archive, archive_ref = original_inventory()
    circuit = SynapticCircuit(**{f.name:job["native_plan"]["setting"]["circuit"][f.name] for f in fields(SynapticCircuit)})
    vectors = parameter_vectors(nominal.CFG,circuit)
    with reserve(OUT.parent/"cpu_fit_slots",timeout=60), threadpool_limits(limits=1):
        proof_rows,devices = nominal_gate(inv,archive,circuit,vectors)
        nominal_pass = all(a["passed"] for row in proof_rows for a in row["nominal"].values())
        gate = inv.json(PREFIX+"paired_nominal_gate.json")
        result = inv.json(PREFIX+"result.json")
        require(gate["status"] == ("verified" if nominal_pass else "nominal_gate_failed")
                and gate["both_arms_eligible"] is nominal_pass and gate["measured_concurrent_ON_replay"] is True
                and result["status"] == ("complete" if nominal_pass else "nominal_gate_failed")
                and result["trial_count"] == (420 if nominal_pass else 0),
                "Independent replay and worker gate disposition differ")
        output_batches = {int(match.group(1)) for name in inv.files
                          if (match := re.fullmatch(PREFIX+r"batches/batch_(\d{4})/activity\.npz",name))}
        common = dict(schema=BANK_SCHEMA, proposal=proposal, scoring_registration=scoring_ref,
                      runtime=runtime, official=official, deployment=deployment, original_inventory=archive_ref,
                      verified_files=len(inv.verified), nominal=proof_rows, native_nominal_gates_passed=nominal_pass,
                      human_targets_opened=False, held_outcomes_opened=False, new_fits=0, human_fit_accepted=False)
        if not nominal_pass:
            require(not output_batches,"Images published after a failed nominal gate")
            return save_new(output,dict(**common,status="verified_nominal_stop_no_images",paths=0,
                                        process_seconds=process_time()-cpu,wall_seconds=perf_counter()-wall))
        require(output_batches == set(BATCHES),"Full bounded science batch coverage required")
        samples,owned,_ = own.scope_metadata(own.inputs())
        owned = set(owned.tolist())
        bounds = {arm:z["boundary"] for arm,z in proof_rows[0]["nominal"].items()}
        rows, batches = [], {}
        for batch in BATCHES:
            old_meta,on,hz,origin = original_batch(archive,batch)
            ids = [int(row["index"]) for row in old_meta["items"]]
            valid = [i for i,index in enumerate(ids) if index in owned]
            masked = np.zeros_like(hz)
            masked[valid] = hz[valid]
            off,meta,physical = verify_batch(inv,PREFIX+f"batches/batch_{batch:04d}/",batch,"OFF",masked,circuit,vectors)
            require(meta["physical_pci"] in devices and meta["valid_slots"] == valid
                    and len(meta["items"]) == 20,"Changed physical slot ownership")
            actual = [int(row["index"]) if row else None for row in meta["items"]]
            require(actual == [index if i in valid else None for i,index in enumerate(ids)],
                    "Actual ownTRAIN stimulus slots differ")
            choices = {"fixed_ON":fixed_counts(on),"fixed_OFF":fixed_counts(off),
                       "accumulated_ON":decoded(on,bounds["ON"]),"accumulated_OFF":decoded(off,bounds["OFF"])}
            for slot in valid:
                index = ids[slot]
                sample = samples[index]
                require(all(old_meta["items"][slot][name] == sample[name] for name in ("source_id","label","noise_level")),
                        "Original physical sample ownership differs")
                rows.append(dict(index=index,slot=slot,original_batch=batch,source_id=sample["source_id"],
                                 label=sample["label"],noise=sample["noise_level"],
                                 **{arm:int(z[slot]) for arm,z in choices.items()}))
            batches[str(batch)] = dict(physical=physical,original=origin,pci=meta["physical_pci"],ownTRAIN_slots=valid)
        require({r["index"] for r in rows} == owned and len(rows) == len(owned) == 420
                and set(Counter((r["noise"],r["label"]) for r in rows).values()) == {28},
                "Stimulus or original class/noise coverage differs")
    return save_new(output,dict(**common,status="verified_exact_paired_t11_bank",paths=len(rows),
                                rows=sorted(rows,key=lambda r:r["index"]),batches=batches,
                                process_seconds=process_time()-cpu,wall_seconds=perf_counter()-wall,recorded_at=now()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("jobs","scoring","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    print(collect(**vars(parser.parse_args())))
