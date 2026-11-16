"""Verify real paired repeat shards, then merge them with exact candidate R0."""

from argparse import ArgumentParser
from inspect import getsource
from pathlib import Path
import json
import re
from tempfile import TemporaryDirectory
from types import FunctionType

import numpy as np

from behavioral.research import final_wang_repeats_native as engine
from behavioral.research.case_locked_readout import apply_policy, row_metadata
from behavioral.research.control_eligibility import preferred_response
from decision.config import WangConfig
from decision.readout import causal_rates
from decision.synaptic_precision import SynapticCircuit
from tools import build_final_wang_repeats as builder
from tools import collect_final_wang_candidates as r0
from tools import collect_t11_confidence_r10 as t11
from tools.collect_goal37_k4_constrained_native import embedded_job, safe_member
from tools.collect_goal38_descriptive_native import write_rows
from tools.kaggle_parallel_vision import prepare_job, state_lock, write_json
from tools.protected_kinetic_api import bind, read, sha
from tools.review_synaptic_precision_readback import verify_receipt
from tools.verify_private_gpu_submission import verify_pinned_worker


SCHEMA = "final_wang_verified_repeat_shard_v1"
MERGED = "final_wang_verified_paired_native_bank_v1"
T11_SLICE = "verified_exact_t11_paired_reference_slice_v1"
OUTPUT = r0.OUTPUT
checked = r0.checked
require = engine.require


def full_keys(n_images, repeats):
    return {(index, repeat) for index in range(n_images) for repeat in repeats}


def keyed(rows):
    result = {(row["index"], row["repeat"]): row for row in rows}
    require(len(result) == len(rows), "Duplicate stimulus/repeat path")
    return result


def write_endpoints(output, name, rows):
    return write_rows(output / name, rows)


def t11_reference(index, output, tier=3):
    """Freeze only the terminal exact shards needed by the requested reference tier."""
    require(tier in (3, 10), "Only paired R3 and final R10 are registered")
    if tier == 10:
        return t11.collect(index, output)
    index_ref = bind(index)
    spec = read(checked(index_ref))
    reg = spec["registration"]
    lock = read(checked(reg))
    origin = t11.build.original()
    require(lock["original"] == origin[-1] and lock["exact_circuit"] == origin[1]
            and len(spec["preparations"]) == 3, "The exact protected t11 dispatch changed")
    needed = {1, 2}
    selected = [path for path in spec["preparations"] if needed <= set(read(checked(path))["repeat_ids"])]
    require(len(selected) == 1, "Exactly one verified shard must supply t11 repeats 1 and 2")
    endpoints, shard = t11.collect_shard(selected[0], reg, origin)
    source = [row for block in origin[3] for row in block] + [row for row in endpoints if row["repeat"] in needed]
    rows = keyed(source)
    require(rows.keys() == full_keys(540, range(3)) and all(
        len({(rows[i, repeat]["native_seed"], rows[i, repeat]["slot"]) for repeat in range(3)}) == 3 for i in range(540)),
        "Full three-repeat exact reference and disjoint image RNG streams are required")
    output = Path(output).resolve()
    with state_lock(output):
        output.mkdir(exist_ok=False)
        endpoints_ref = write_endpoints(output, "t11_endpoints_R3.jsonl", rows)
        report = output / "verification.json"
        write_json(report, dict(schema=T11_SLICE, status="verified", dispatch_index=index_ref, registration=reg,
            source=bind(__file__), shards=[shard], endpoints=endpoints_ref, images=540, native_paths=1620,
            repeats_per_image=3, repeat_ids=[0, 1, 2], identical_frozen_input_schedules=True,
            anchor_controls_not_counted=True, raw_human_data_read=False, new_remote_submissions=0))
    return bind(report)


def sources(prep, job, inv, temp):
    """Use the existing published ZIP verifier with only the repeat file bindings changed."""
    function = getsource(r0.sources)
    edits = {
        '"protected_descriptive_anchor/")': '"protected_descriptive_anchor/", "repeat_anchor/")',
        '{"behavioral/research/final_wang_native.py"}':
            '{"behavioral/research/final_wang_native.py", "behavioral/research/final_wang_repeats_native.py"}',
    }
    for old, new in edits.items():
        require(function.count(old) == 1, "The reviewed ZIP source verifier changed")
        function = function.replace(old, new)
    scope = dict(vars(r0), SOURCE_SCHEMA="final_wang_repeat_source_v1", WORKER=builder.WORKER,
                 render_worker=builder.render_worker)
    exec(compile(function, str(Path(__file__)), "exec"), scope)
    return scope["sources"](prep, job, inv, temp)


def verifiers(proof):
    _, parallel = r0.replay_verifiers(proof, engine)
    source = getsource(r0.original.verify_batch)
    edits = {
        'contract.physical_parameters(job["native_plan"]).to_dict()':
            'contract.physical_parameters(job["native_plan"], batch).to_dict()',
        'meta["native_seed"] == contract.SEED': 'meta["native_seed"] == cfg.seed',
    }
    for old, new in edits.items():
        require(source.count(old) == 1, "The reviewed technical batch verifier changed")
        source = source.replace(old, new)
    scope = dict(parallel.__globals__)
    exec(compile(source, str(Path(__file__)), "exec"), scope)
    return scope["verify_batch"], FunctionType(parallel.__code__, scope)


def decode_counts(raw, cfg, job):
    counts, times = raw["pool_counts"], raw["time_ms"]
    require(counts.dtype == np.uint8 and counts.shape == (20, cfg.n_choices, 30000) and np.all(counts <= 240)
            and times.shape == (30000,) and np.allclose(times, np.arange(30000)*.1, atol=1e-8, rtol=0),
            "Lossless native count geometry or original clock changed")
    return apply_policy(causal_rates(counts, dt_ms=.1, pool_size=240, window_ms=50.), times,
                        job["decision_readout"], window_ms=1000.)


def verify_science(inv, folder, batch, job, cfg, capsule, temp):
    meta = inv.json(folder + "batch.json")
    e, gain, slots, params, schedule = engine.batch_input(capsule, batch, cfg, job, temp)
    digest = job["descriptive_evidence"]["manifest_sha256"]
    require(all(meta[key] == value for key, value in batch.items()) and meta["native_seed"] == cfg.seed
            and meta["valid_slots"] == slots == list(range(20)) and meta["padded_slots"] == []
            and meta["circuit_parameters"] == meta["executed_physical_parameters"] == params.to_dict()
            and meta["model_sha256"] == batch["setting"]["mapping_sha256"] and meta["input_window_ms"] == [50., 1050.]
            and meta["decision_readout_policy"] == job["decision_readout"] and meta["descriptive_evidence_sha256"] == digest
            and meta["scientific_compact_counts_no_raster"] is True
            and meta["selected_readout_backend"] == "exact_case_locked_policy_v1"
            and set(meta["artifacts"]) == {"activity.npz", "selected_readout.npz"},
            "Saved physical repeat, circuit or count metadata differs")
    for name, binding in meta["artifacts"].items():
        inv.bound(folder+name, binding)
    receipt = meta["runtime_argument_receipt"]
    name = f"argument_receipts/batches__batch_{batch['index']:04d}.json"
    require(receipt["relative_path"] == name and sha(inv.get(OUTPUT+name)) == receipt["sha256"],
            "Actual runtime argument receipt differs")
    verify_receipt(inv, OUTPUT+name, [params.to_dict()]*len(slots), schedule)
    raw = engine.load_archive(inv.get(folder+"activity.npz"))
    require(set(raw) == {"pool_counts", "time_ms", "input_evidence", "gain_hz"}
            and np.array_equal(raw["input_evidence"], e) and np.array_equal(raw["gain_hz"], np.asarray(gain)),
            "Archived native rates differ from the frozen float64 input")
    chosen = decode_counts(raw, cfg, job)
    stored = engine.load_archive(inv.get(folder+"selected_readout.npz"))
    require(r0.original.same_arrays(stored, chosen), "Saved selections do not reproduce from lossless counts")
    return chosen


def verify_compiled_seed(inv, seed, parallel):
    devices = parallel["physical_devices"]
    proof = []
    for gpu, pci in enumerate(devices):
        folder = OUTPUT + f"parallel_workers/gpu{gpu}/"
        compiled = inv.json(folder+"compiled.json")
        source = inv.get(folder+"generated_main.cu")
        record = compiled["seed_receipt"]
        patterns = re.findall(rb"random_number_buffer\.set_seed\(\s*(\d+)ULL\s*\);", source.read_bytes())
        require(compiled["physical_pci"] == pci and record["seed"] == compiled["config"]["seed"] == seed
                and patterns == [str(seed).encode()] and record["source_sha256"] == sha(source)
                and re.fullmatch(r"[0-9a-f]{64}", record["binary_sha256"]), "Physical compiled RNG seed differs")
        proof.append(dict(physical_pci=pci, generated_main=bind(source), receipt=record))
    return proof


def verify_reference(job, prep, request, capsule):
    """Read the reference spike archives independently by exact physical group."""
    task, plan = job["task"], job["native_plan"]
    registration = read(checked(request["pooled_registration"]))
    endpoints_ref, bank, archived_rows = builder.reference(request, registration)
    require(endpoints_ref == prep["reference_endpoints"], "Repeat reference endpoint artifact changed")
    baseline = keyed(archived_rows)
    require(baseline.keys() == full_keys(engine.PROTECTED[task]["images"], prep["repeats"]), "Incomplete paired baseline")
    if bank:
        inventories = [read(checked(row["inventory"])) for row in bank["shards"]
                       if set(row["repeats"]) & set(prep["repeats"])]
    else:
        review = read(checked(prep["input_review"]))
        require(review["endpoints"] == endpoints_ref and review["exact_protected_readout_replayed"] is True,
                "Unverified W0 repeat inventory")
        proofs = {tuple(group["inventory"].items()) for group in review["actual_old_raw_groups"]}
        inventories = [read(checked(dict(proof))) for proof in sorted(proofs)]
    sources = {doc["ref"]: doc for doc in inventories}
    n = engine.PROTECTED[task]["images"]
    mean_weights = np.diff(builder.original.STEPS) / 10000
    require(len(sources) == len(inventories) and all(item["session_status"] == "COMPLETE" for item in inventories),
            "Exact complete inherited artifact inventories are required")
    covered = set()
    for batch in plan["batches"][4:]:
        ref, index, version = (batch[n] for n in ("protected_ref", "protected_batch", "protected_version"))
        folder = OUTPUT + f"batches/batch_{index:04d}/"
        raw = engine.load_archive(builder.archived_artifact(sources[ref], folder+"activity.npz"))
        _, chosen = r0.original.decode(raw, job["n_choices"], job["decision_readout"])
        require(np.array_equal(raw["gain_hz"], np.asarray(capsule.gain)), "Baseline repeat physical gain differs")
        for slot, item in enumerate(batch["items"]):
            i, repeat = item["index"], item["repeat"]
            old = baseline[i, repeat]
            neural = chosen["neural_latency_ms"][slot]
            gap = chosen["confidence_rate_gap_hz"][slot]
            require((i, repeat) not in covered and 0 <= i < n
                    and old["physical_native_path"] == dict(ref=ref, version=version, batch=index, slot=slot, seed=job["native_seed"])
                    and all(old[key] == item[key] for key in item) and old["native_seed"] == job["native_seed"]
                    and old["choice"] == int(chosen["choice"][slot]) and old["tie"] == bool(chosen["tie"][slot])
                    and old["timeout"] == bool(chosen["timeout"][slot])
                    and old["L_s"] == (float(neural)/1000 if np.isfinite(neural) else None)
                    and old["gap_hz"] == (float(gap) if np.isfinite(gap) else None)
                    and np.array_equal(raw["input_evidence"][slot], capsule.evidence[i]),
                    "Matched repeat baseline differs from the protected raw rates or readout")
            np.testing.assert_allclose(mean_weights @ (capsule.evidence[i]*capsule.gain), old["input_mean_hz"], atol=1e-9, rtol=0.)
            covered.add((i, repeat))
    require(covered == baseline.keys(), "Incomplete exact reference replay")
    return baseline


def output_row(job, batch, slot, chosen):
    item, policy = batch["items"][slot], job["decision_readout"]
    latency, gap = chosen["neural_latency_ms"][slot], chosen["confidence_rate_gap_hz"][slot]
    seed = job["native_seed"]
    return dict(item, task=job["task"], candidate=batch["setting"]["id"], setting=batch["setting"],
        phase=batch["phase"], batch=batch["index"], slot=slot, choice=int(chosen["choice"][slot]),
        tie=bool(chosen["tie"][slot]), timeout=bool(chosen["timeout"][slot]),
        L_s=float(latency)/1000 if np.isfinite(latency) else None, gap_hz=float(gap) if np.isfinite(gap) else None,
        native_seed=seed, threshold_hz=policy["threshold_hz"], readout_gate_fraction=policy["gate_fraction"],
        **row_metadata(policy), physical_native_path=dict(ref=job["kernel_slug"], version=1, batch=batch["index"], slot=slot, seed=seed))


def complete(inv, prep, job, request, temp, proof):
    plan = job["native_plan"]
    cfg = WangConfig(job["n_choices"], batch_size=20, seed=job["native_seed"], stim_on_ms=50., stim_off_ms=1050.)
    report = inv.json(OUTPUT+"report.json")
    published = {name[len(OUTPUT):] for name in inv.verified if name.startswith(OUTPUT)} - {"report.json"}
    require(report["schema"] == engine.WORKER_SCHEMA and report["status"] == "complete" and report["worker_exit_code"] == 0
            and report["job"] == embedded_job(job) and report["config"] == cfg.to_dict()
            and report["native_execution"] == engine.BACKEND and report["circuit_variant"] == engine.CIRCUIT_VARIANT
            and report["physical_parameters"] == engine.incumbent(job["task"]).to_dict()
            and report["frozen_sensory_schedule"] is True and report["recurrent_fitting"] is True
            and all(report[k] is False for k in ("cpu_fallback", "human_data_uploaded", "human_fitting", "snn_training"))
            and report["gpu_preflight"]["status"] == "passed" and len(report["gpu_preflight"]["gpu"].splitlines()) >= 2
            and set(report["artifacts"]) == published, "Exact completed two-device repeat worker is required")
    for name, binding in report["artifacts"].items():
        inv.bound(OUTPUT+str(safe_member(name)), binding)
    engine.preflight_job(job, temp)
    capsule = engine.load_capsule(job, temp)
    verify_batch, parallel = verifiers(proof)
    result, workers, physical = parallel(inv, job, cfg, capsule, temp, report)
    proof = verify_compiled_seed(inv, cfg.seed, physical)
    reference = verify_reference(job, prep, request, capsule)
    controls, rows = {}, {}
    for row in result["batches"]:
        index = row["index"]
        batch = plan["batches"][index]
        folder = OUTPUT+f"batches/batch_{index:04d}/"
        if index < 4:
            _, chosen, _, _, _ = verify_batch(inv, folder, job, batch, cfg, capsule, temp)
            if index == 0:
                controls["background_crossings"] = int(np.count_nonzero(~chosen["timeout"]))
            elif index == 1:
                controls["preferred"] = preferred_response(batch["items"], chosen["choice"], cfg.n_choices)
            continue
        chosen = verify_science(inv, folder, batch, job, cfg, capsule, temp)
        for slot, item in enumerate(batch["items"]):
            key = item["index"], item["repeat"]
            require(key not in rows, "Duplicate candidate native stream")
            rows[key] = r0.scoring_row(output_row(job, batch, slot, chosen), reference[key], job["task"])
    eligible = controls["background_crossings"] <= 1 and controls["preferred"]["eligible"]
    science = "native_paths_complete" if eligible else "native_control_infeasible"
    require(inv.json(OUTPUT+"parallel_workers/gpu0/nominal_gate.json") == {"background_crossings":controls["background_crossings"]}
            and inv.json(OUTPUT+"parallel_workers/gpu1/nominal_gate.json") == {"preferred":controls["preferred"]}
            and all(w["nominal_controls"] == controls and w["scientific_nominal_ineligible"] == (not eligible) for w in workers)
            and result["scientific_nominal_ineligible"] == (not eligible)
            and result["actual_native_image_paths"] == len(rows) == (len(reference) if eligible else 0)
            and report["scientific_status"] == science and (not eligible or rows.keys() == reference.keys()),
            "Full native repeat coverage or the actual circuit control differs")
    return dict(status="verified", scientific_status=science, native_controls_eligible=eligible,
                repeats_per_image=len(prep["repeats"]) if eligible else 0, native_data_paths=len(rows), nominal_controls=controls,
                parallel=physical, compiled_seed_receipts=proof, worker_wall_seconds=report["wall_seconds"]), rows


def collect(preparation, terminal, server, output):
    preparation, terminal, server, output = (Path(p).resolve() for p in (preparation, terminal, server, output))
    prep = read(preparation)
    manifest = checked(prep["jobs_manifest"])
    document = read(manifest)
    job, = document["jobs"]
    require(prep["schema"] == builder.SCHEMA and prep["status"] == "prepared_not_submitted"
            and prep["run_id"] == document["run_id"] == job["run_id"] and prep["job"] == job["job"]
            and job["native_execution"] == engine.BACKEND and job["stage"] == document["stage"] == engine.DATA
            and prep["source_bundle"] == dict(path=job["bundle_path"], sha256=job["bundle_sha256"]) and prep["raw_human_upload"] is False,
            "Exact prepared repeat shard required")
    request = read(checked(prep["request"]))
    require(request["task"] == job["task"] and request["request_id"] == job["request_id"]
            and request["parameters"] == job["native_plan"]["candidates"][0]["circuit"]
            and prep["repeats"] == job["native_plan"]["coverage"]["repeat_ids"] == request["repeat_ids"]
            and "FINAL_WANG_REPEATS_PREFLIGHT_OK" in checked(prep["cold_proof"]).read_text(encoding="utf-8"),
            "Request, candidate, repeats or cold preflight changed")
    engine.dispatch(job["native_plan"])
    kernel, _, fingerprint = prepare_job(job)
    r0.verify_notebook_job(Path(job["directory"])/kernel["code_file"], job)
    work, saved, submission, inv, controller = r0.terminal_auth(preparation, prep, job, manifest, fingerprint, terminal, server)
    require(output.parent == work and not output.exists(), "Use a fresh repeat verification directory in this run")
    bank = dict(schema=SCHEMA, task=job["task"], request_id=job["request_id"], job=job["job"], ref=job["kernel_slug"],
        repeat_ids=prep["repeats"], expected_native_paths=job["new_native_image_paths"], parameters=request["parameters"],
        reference_endpoints=prep["reference_endpoints"], pooled_registration=request["pooled_registration"],
        collector=bind(__file__), preparation=bind(preparation), terminal=bind(terminal), official_submission=bind(server),
        controller=controller, inventory=bind(inv.path), terminal_status=saved["status"], published_files_rehashed=len(inv.verified),
        frozen_checkpoint=r0.frozen_checkpoint(inv, job, job["task"], work), native_controls_eligible=False,
        repeats_per_image=0, native_data_paths=0, endpoints=None, human_outcomes_read=False, goal_complete=False)
    if saved["status"] == "COMPLETE":
        bank["pinned_runtime"] = verify_pinned_worker(job, submission, inv)
        with TemporaryDirectory(prefix="fw_repeat_verify_", dir=work) as temp:
            path = Path(temp).resolve()
            bank["source_proof"] = sources(prep, job, inv, path)
            verified, rows = complete(inv, prep, job, request, path, bank["source_proof"])
            bank.update(verified)
    else:
        rows = {}
        bank.update(status="verified_terminal_technical_failure", scientific_status="native_objective_unavailable")
    with state_lock(output):
        output.mkdir(exist_ok=False)
        if rows:
            bank["endpoints"] = write_endpoints(output, "candidate_repeat_endpoints.jsonl", rows)
        write_json(output/"bank.json", bank)
    return bank


def merge(starter, shards, pooled_registration, output, tier):
    """Verify one exact candidate and paired reference path for every image/repeat."""
    from tools import score_final_wang_fit as scorer

    require(tier in (3, 10) and shards, "R3 or R10 requires preserved repeat shards")
    reg_ref = bind(pooled_registration)
    base_ref, repeats = bind(starter), [bind(path) for path in shards]
    base, *banks = [read(checked(ref)) for ref in [base_ref, *repeats]]
    task = base["task"]
    count = engine.PROTECTED[task]["images"]
    require(all(bank["task"] == task and bank["status"] == "verified" and bank["native_controls_eligible"] is True
                for bank in [base, *banks]), "All merged native path sources must be verified and control-eligible")
    require(base["schema"] in (r0.BANK_SCHEMA, MERGED, "verified_historical_final_wang_candidate_v1")
            and base["repeats_per_image"] in (1, 3) and base["repeats_per_image"] < tier,
            "Use a previously verified R0 bank or extend a verified R3 bank")
    task_spec, ids, _ = scorer.load_target(reg_ref["path"], task)
    base_rows = scorer.validate_native(builder.read_rows(base["endpoints"]), task, ids, task_spec["matched_conditions"],
                                       base["repeats_per_image"])
    first = next(iter(base_rows.values()))
    physical = SynapticCircuit.from_dict(first["setting"]["circuit"]).to_dict()
    ref_rows_from_shards, output_rows = {}, list(base_rows.values())
    for bank in banks:
        require(bank["schema"] == SCHEMA and bank["parameters"] == physical and bank["pooled_registration"] == reg_ref,
                "Repeat shard has a different physical candidate or objective corpus")
        rows = builder.read_rows(bank["endpoints"])
        state = keyed(rows)
        require(state.keys() == full_keys(count, bank["repeat_ids"]) and bank["native_data_paths"] == len(state),
                "Reported shard does not cover every image of each declared repeat")
        old = keyed(builder.read_rows(bank["reference_endpoints"]))
        for key, row in old.items():
            require(key not in ref_rows_from_shards or ref_rows_from_shards[key] == row,
                    "Preserved reference record differs between repeat sources")
            ref_rows_from_shards[key] = row
        output_rows.extend(rows)
    if base.get("reference_endpoints"):
        for key, row in keyed(builder.read_rows(base["reference_endpoints"])).items():
            require(key not in ref_rows_from_shards or ref_rows_from_shards[key] == row,
                    "Preserved R3 reference differs from the R10 source")
            ref_rows_from_shards[key] = row
    original_r0 = {key: row for key, row in keyed(builder.read_rows(task_spec["archived_baseline"])).items() if key[1] == 0}
    require(original_r0.keys() == full_keys(count, [0]) and all(ref_rows_from_shards[key] == row for key,row in original_r0.items()),
            "The merged reference would change the original R0")
    support = full_keys(count, range(tier))
    require(support <= ref_rows_from_shards.keys() and keyed(output_rows).keys() == support,
            "Missing or duplicate native paths for the target repeat tier")
    frozen = scorer.frozen_conditions(first)
    setting = dict(first["setting"], circuit=physical)
    normalized = []
    for row in output_rows:
        require(scorer.frozen_conditions(row) == frozen and SynapticCircuit.from_dict(row["setting"]["circuit"]).to_dict() == physical,
                "Merged physical candidate or sensory program changed")
        normalized.append(dict(row, setting=setting, candidate=first["candidate"]))
    candidates = scorer.validate_native(normalized, task, ids, task_spec["matched_conditions"], tier)
    references = scorer.validate_native([ref_rows_from_shards[key] for key in sorted(support)], task, ids, task_spec["matched_conditions"], tier)
    require(all(row["setting"] == task_spec["archived_setting"] for row in references.values()), "Exact protected reference setting changed")
    scorer.pair(candidates, references)
    output = Path(output).resolve()
    with state_lock(output):
        output.mkdir(exist_ok=False)
        bank = dict(schema=MERGED, status="verified", task=task, repeats_per_image=tier, repeat_ids=list(range(tier)),
                    native_controls_eligible=True, native_data_paths=len(candidates), physical_parameters=physical,
                    paired_same_seed_slot=True, complete_presented_coverage=True, pooled_registration=reg_ref,
                    starter_bank=base_ref, repeat_banks=repeats, native_technical_anchors_excluded=True,
                    endpoints=write_endpoints(output, f"candidate_R{tier}.jsonl", candidates),
                    reference_endpoints=write_endpoints(output, f"reference_R{tier}.jsonl", references),
                    collector=bind(__file__), goal_complete=False)
        write_json(output/"bank.json", bank)
    return bank


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    verify = commands.add_parser("collect")
    for name in ("preparation", "terminal", "server", "output"):
        verify.add_argument("--"+name, type=Path, required=True)
    combine = commands.add_parser("merge")
    for name in ("starter", "pooled-registration", "output"):
        combine.add_argument("--"+name, type=Path, required=True)
    combine.add_argument("--shard", type=Path, action="append", required=True)
    combine.add_argument("--tier", type=int, choices=(3, 10), required=True)
    reference = commands.add_parser("t11-reference")
    reference.add_argument("--index", type=Path, required=True)
    reference.add_argument("--output", type=Path, required=True)
    reference.add_argument("--tier", type=int, choices=(3, 10), default=3)
    args = parser.parse_args()
    if args.command == "collect":
        result = collect(args.preparation, args.terminal, args.server, args.output)
    elif args.command == "merge":
        result = merge(args.starter, args.shard, args.pooled_registration, args.output, args.tier)
    else:
        result = t11_reference(args.index, args.output, args.tier)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
