"""Actual ownTRAIN recurrence objective with byte-exact protected anchors.

Only the new three-dimensional native identity is accepted here. Historical
scores supply the measured center and its locked report model, not an old BO
history. No fit or held evaluation is performed by preparation or anchor import.
"""
from pathlib import Path
import ast
import json
import math
import time
import zipfile

import numpy as np

from behavioral.pilot.observation import make_native
from behavioral.pilot.common import fingerprint
from behavioral.research.case_locked_readout import require_row_policy
from behavioral.research.goal32_native_objective import (
    bind, bound, read, sha, joint_from_raw, choice_gate, own_rows, POLICIES, INPUTS, NATIVE_SEED,
)
from behavioral.research.pooled_observation import make_target
from behavioral.research.population_gain_fit import GUARDS, metrics
from behavioral.research.recurrence_interaction_domain import (
    HEADS, SUPPORT, TRAIN_IMAGES, CONFIDENCE, ORDER, circuit, key, anchor_signature,
)

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = "goal37_recurrence_interaction_registration_v1"
BANK_SCHEMA = "verified_goal37_recurrence_interaction_full_noisy_R1_v1"
RESULT_SCHEMA = "goal37_recurrence_actual_ownTRAIN_point_v1"
REVIEW_SCHEMA = "goal37_recurrence_actual_point_review_v1"
OWN_SOURCES = (
    "behavioral/research/recurrence_interaction_domain.py",
    "behavioral/research/recurrence_interaction_objective.py",
    "tools/score_goal37_recurrence_point.py",
    "tools/review_goal37_recurrence_point.py",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_technical_supersession(proof, original_binding, original_sources, current_sources):
    """Reverse only the enumerated compile-hook AST edits and compare all code."""
    audit = bound(proof["independent_review"])
    source = "decision/protected_kinetic_validation.py"
    require(audit["schema"] == "goal37_cause_only_source_continuity_v1"
            and audit["status"] == "verified_no_model_or_objective_change"
            and audit["source"] == proof["source"] == source
            and audit["old_sha256"] == proof["old_sha256"] == original_sources[source]
            and audit["new_sha256"] == proof["new_sha256"] == current_sources[source]
            and audit["original_registration"] == original_binding
            and audit["cause_normalized_AST_equals_original"] is True
            and audit["legacy_anchor_results_immutable"] is True
            and audit["held_human_outcomes_read"] is False,
            "Only the bound cause-only compiler-proof hook supersession is permitted")
    for name in ("old_source", "current_source_copy", "patch"):
        require(bind(audit[name]["path"]) == audit[name], "Technical source proof artifact changed")
    require(audit["old_source"]["sha256"] == proof["old_sha256"]
            and audit["current_source_copy"]["sha256"] == proof["new_sha256"],
            "Compiler continuity copies must preserve the original and current byte streams")
    old = ast.parse(Path(audit["old_source"]["path"]).read_text(encoding="utf-8"))
    new = ast.parse(Path(audit["current_source_copy"]["path"]).read_text(encoding="utf-8"))
    old_run, = [n for n in old.body if isinstance(n, ast.FunctionDef) and n.name == "run_gpu"]
    new_run, = [n for n in new.body if isinstance(n, ast.FunctionDef) and n.name == "run_gpu"]
    fast, = [n for n in old_run.body if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Attribute)
             and n.targets[0].attr == "extra_compile_args_nvcc"]
    normalized, removed, builds, reports = [], 0, 0, 0
    for node in new_run.body:
        if isinstance(node, ast.ImportFrom) and node.module == "cuda_toolchain":
            require(node.level == 1 and [n.name for n in node.names] == ["configure_brian2cuda", "build_with_verified_standard"],
                    "Unrecognized compiler import")
            removed += 1
            continue
        if isinstance(node, ast.Assign) and ast.dump(node.targets[0]) == "Name(id='compiler_setup', ctx=Store())":
            require(ast.dump(node.value) == ast.dump(ast.parse("configure_brian2cuda(br)", mode="eval").body),
                    "Unrecognized compiler setup")
            removed += 1
            continue
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Tuple):
            # Restore exactly the old removal of fast-math preferences at its
            # original position; all voltage assignments remain in the AST.
            if ast.dump(node.targets[0]) == ast.dump(ast.parse("model.E.V, model.I.V = e * br.mV, i * br.mV").body[0].targets[0]):
                normalized.append(fast)
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name) and node.value.func.id == "build_with_verified_standard":
            require(ast.dump(node) == ast.dump(ast.parse("build_with_verified_standard(br.device, build, run=False)").body[0]),
                    "Unrecognized device build change")
            node = ast.parse("br.device.build(directory=str(build), run=False)").body[0]
            builds += 1
        if isinstance(node, ast.Assign) and ast.dump(node.targets[0]) == "Name(id='report', ctx=Store())":
            extra = [k for k in node.value.keywords if k.arg == "compiler_setup"]
            require(len(extra) == 1 and ast.dump(extra[0].value) == "Name(id='compiler_setup', ctx=Load())",
                    "Unrecognized compiler receipt change")
            node.value.keywords = [k for k in node.value.keywords if k.arg != "compiler_setup"]
            reports += 1
        normalized.append(node)
    new_run.body = normalized
    require((removed, builds, reports) == (2, 1, 1) and ast.dump(old) == ast.dump(new),
            "A nontechnical equation, input, readout or objective source change was detected")
    native = bound(audit["independent_native_replay"])
    require(native["status"] == "independently_verified_negative_TRAIN_control"
            and native["CPU_CUDA_and_fixed_parent_controls_replayed"] is True
            and native["held_outcomes_read"] is False, "Repaired compiler source lacks independent native replay")


def registration_inputs(path):
    """Bind the unchanged mean objective and observer freedoms before data IO."""
    reg = read(path)
    require(reg.get("schema") == SCHEMA and reg.get("context") == "source_0"
            and reg.get("held_human_outcomes_read", reg.get("held_outcomes_used")) is False,
            "Prospective original source0 ownTRAIN recurrence registration required")
    original = bound(reg["original_actual_objective"])
    require(original["schema"] == "goal33_ax_native_objective_registration_v1",
            "Original full native mean objective is required")
    for name in ("protocol", "choice_guards", "nonworse_tolerance", "confidence_families",
                 "objective_formula", "attempt_watchdogs_seconds", "max_nfev"):
        require(reg[name] == original[name], "Original objective/observer policy changed: " + name)
    require(reg["choice_guards"] == list(GUARDS) and reg["nonworse_tolerance"] == 1e-12
            and reg["confidence_families"] == CONFIDENCE
            and reg.get("max_fit_processes") == 2 and reg.get("threads_per_process") == 1,
            "All original signed guards and matched task observers are required")
    require(set(OWN_SOURCES) <= set(reg["source_sha256"]), "Bind every new objective/review source")
    replaced = {n for n, h in original["source_sha256"].items() if reg["source_sha256"].get(n) != h}
    if replaced:
        # This exception authenticates the recorded old bytes and independently
        # reviewed technical change. It never relabels the old native archive.
        allowed = "decision/protected_kinetic_validation.py"
        require(replaced == {allowed}, "An original model/observer source changed")
        verify_technical_supersession(reg["technical_source_supersession"], reg["original_actual_objective"],
                                     original["source_sha256"], reg["source_sha256"])
    for name, digest in reg["source_sha256"].items():
        require(sha(ROOT / name) == digest, "Registered source changed: " + name)
    bound(reg["prior_costs"])
    return reg, original


def observer_replay(spec, train, rows, task, fold):
    """Independent frozen mean/optimality replay; never re-optimize an observer."""
    saved = bound(spec)
    folder = Path(spec["path"]).parent
    certificate_path = folder / "independent_replay.json"
    certificate = read(certificate_path)
    require(certificate["status"] == "independently_replayed_TRAIN_calibration"
            and certificate["result"] == spec and saved["status"] == "TRAIN_calibration_locked",
            "An unchanged converged observer and independent certificate are required")
    if task == "3class":
        from tools.review_nmda_charge_observers import verify_one
        proof = verify_one(folder, spec, train, rows, fold, 3)
        raw = proof["families"]["M1"]["raw"]
    else:
        from tools.review_wang_bo_observers import check_calibration
        proof = check_calibration(train, rows, 4, fold, saved["calibrations"]["parametric"])
        raw = proof["replay"]["raw"]
    objective = joint_from_raw(raw, fold["human_human_margins"])
    require(objective["status"] == "valid_complete_means", "Missing groups cannot receive J")
    for name in ("total", "choice_component", "time_component", "confidence_component"):
        np.testing.assert_allclose(objective[name], certificate["objective"][name], rtol=0, atol=1e-9)
    return dict(result=spec, certificate=bind(certificate_path), raw=raw, objective=objective,
                primary_confidence=CONFIDENCE[task], convergence_and_matched_freedom_verified=True)


def reviewed_legacy_record(spec, measurement):
    review = bound(spec)
    if review.get("schema") == "goal33_actual_initial_measurement_review_receipt_v1":
        review = bound(review["TRAIN_review"])
    require(review.get("schema") in (
        "independently_replayed_goal33_native_wave_v1",
        "independent_goal33_initial_actual_J_constraints_review_v1")
        and review.get("status") == "verified" and review.get("held_human_outcomes_read") is False,
        "Independently verified full ownTRAIN legacy measurement required")
    records = [r for r in review["records"] if r["result"] == measurement]
    require(len(records) == 1 and records[0]["status"] in ("valid", "measured_infeasible")
            and records[0]["J"] is not None, "The review does not certify this exact finite anchor")
    return records[0]


def archived_anchor_data(measurement, original, task):
    """Reconstruct the old data closure from immutable archives, not current code hashes.

The old bank was independently collected with its own frozen source. Current
technical compiler-proof code must never be passed off as those historical bytes.
"""
    bank = bound(measurement["native_bank"])
    require(bank["schema"] == "verified_six_intrinsic_full_noisy_R1_v30" and bank["status"] == "verified",
            "The protected anchor must come from the independently verified full native bank")
    entries = [e for e in bank["candidates"] if e["task"] == task
               and e["kinetic_point"]["parameter_key"] == measurement["parameter_key"]]
    require(len(entries) == 1, "Exactly one full native archived anchor is required")
    entry = entries[0]
    manifest, terminal, design = [bound(bank[k]) for k in ("jobs_manifest", "terminal_state", "design")]
    native_reg = bound(original["native_objective_registration"])
    require(manifest["run_id"] == terminal["run_id"] == design["run_id"]
            and manifest["native_measurement_design"] == bank["design"]
            and design["bindings"]["objective_registration"] == original["native_objective_registration"],
            "The old native design does not own this anchor")
    job, = [j for j in manifest["jobs"] if j["job"] == entry["job"]]
    proof, = [p for p in bank["jobs"] if p["job"] == entry["job"]]
    saved = terminal["jobs"][entry["job"]]
    require(proof["status"] == "verified" and saved["status"] == "COMPLETE"
            and saved["version_number"] == 1 and saved["ref"] == job["kernel_slug"]
            and job["joint_intrinsic_design"] == design["jobs"][entry["job"]]
            and job["native_plan"]["point"] == entry["kinetic_point"]
            and job["native_plan"]["candidates"] == [entry["candidate"]],
            "The archived measurement lacks exact job/version/point ownership")
    inv = bound(proof["inventory"])
    require(inv["backup_complete"] is True and inv["ref"] == job["kernel_slug"]
            and inv["version_number"] == 1 and inv["session_status"] == "COMPLETE"
            and len(inv["files"]) == proof["published_files"]
            and all(f["backup_status"] in ("downloaded", "verified") for f in inv["files"]),
            "Every historical anchor artifact must remain preserved")
    require(sha(job["bundle_path"]) == job["bundle_sha256"], "Immutable old native source archive changed")
    recorded = bank["collector_source_sha256"]
    require(recorded and all(native_reg["source_sha256"].get(n) == h for n, h in recorded.items()),
            "Old bank source hashes do not match its original registered source closure")
    import hashlib
    with zipfile.ZipFile(job["bundle_path"]) as archive:
        contents = json.loads(archive.read("source_manifest.json"))["files"]
        for name, digest in recorded.items():
            if name.startswith(("behavioral/", "bridge/", "decision/")):
                require(contents[name] == digest and hashlib.sha256(archive.read(name)).hexdigest() == digest,
                        "Historical native source member changed: " + name)
    protocol = bound(original["protocol"])
    prep = bound(original["stimulus_preparation"])
    require(prep["protocol"] == original["protocol"], "Original stimulus/protocol mapping changed")
    stimuli = bound(prep["tasks"][task]["stimulus_plan"])["stimuli"]
    fold = next(f for f in protocol["tasks"][task]["folds"]["source"] if f["fold"] == 0)
    dataset = protocol["dataset"]
    require(sha(dataset["trials_path"]) == dataset["trials_sha256"], "Original human observation bytes changed")
    train = own_rows(dataset["trials_path"], task, fold)
    endpoint = dict(path=entry["endpoint_path"], sha256=entry["endpoint_sha256"])
    require(bind(endpoint["path"]) == endpoint == measurement["candidate_endpoint"], "Archived raw endpoints changed")
    n = 180 * int(task[0])
    require(entry["context"] == "source_0" and entry["native_paths"] == n
            and entry["native_repeats_per_image"] == 1 and entry["image_indices"] == list(range(n))
            and entry["full_presented_stimulus_coverage"] is True and entry["final_R10_confirmation"] is False,
            "The exact original full actual R1 anchor is required")
    samples = {s["index"]: s for s in stimuli}
    require(set(samples) == set(range(n)), "Full original presented stimulus alignment required")
    full = [json.loads(line) for line in Path(endpoint["path"]).read_text(encoding="utf-8").splitlines()]
    require(len(full) == n and {r["index"] for r in full} == set(samples), "Historical images are missing or duplicated")
    paths = set()
    for row in full:
        physical = row["physical_native_path"]
        require(row["task"] == task and row["split"] == "test_noisy" and row["repeat"] == 0
                and row["setting"] == entry["candidate"] and physical["ref"] == job["kernel_slug"]
                and physical["version"] == 1 and row["native_seed"] == physical["seed"] == NATIVE_SEED
                and physical["batch"] == row["batch"] and physical["slot"] == row["expected_slot"] == row["slot"]
                and all(row[k] == samples[row["index"]][k] for k in ("source_id", "label", "noise_level")),
                "Historical native image, seed, slot or head alignment changed")
        require_row_policy(row, POLICIES[task])
        identity = tuple(physical[k] for k in ("ref", "version", "batch", "slot", "seed"))
        require(identity not in paths, "A historical trajectory cannot count twice")
        paths.add(identity)
    own = [r for r in full if r["source_id"] in set(fold["train_ids"])]
    target = make_target(train, int(task[0]), norms=fold["norms"])
    model = metrics(target.matrix, make_native(own, int(task[0])).matrix, int(task[0]))
    for name in GUARDS:
        np.testing.assert_allclose(model[name], measurement["choice_metrics"]["candidate"][name], rtol=0, atol=1e-12)
    return dict(reg=original, fold=fold, train=train, rows=own, entry=entry, endpoint=endpoint,
                full_rows=full, target=target, models=dict(candidate=model), bank=bank,
                gate=dict(controls_eligible=bool(entry["readout_eligible"])))


def load_anchor(registration, task):
    reg, original = registration_inputs(registration)
    require(task in HEADS, "Only the two protected tasks are supported")
    spec = reg["anchors"][task]
    measurement = bound(spec["measurement"])
    review = reviewed_legacy_record(spec["independent_review"], spec["measurement"])
    require(measurement["registration"] == reg["original_actual_objective"]
            and measurement["task"] == task and measurement["context"] == "source_0"
            and measurement["status"] in ("valid", "measured_infeasible")
            and measurement["actual_native_objective"] is True
            and measurement["held_human_outcomes_read"] is False
            and measurement["score_is_surrogate_prediction"] is False,
            "An actual original full-coverage anchor is required")
    data = archived_anchor_data(measurement, original, task)
    fold, candidate = data["fold"], data["entry"]["candidate"]
    require(fold["train_signature"] == SUPPORT[task] == measurement["original_TRAIN_signature"]
            and len(data["rows"]) == TRAIN_IMAGES[task] and len(data["train"]) == 20 * TRAIN_IMAGES[task]
            and data["gate"]["controls_eligible"] is True
            and candidate["mapping_sha256"] == HEADS[task]
            and candidate["circuit"] == circuit(task, [.5] * 3).to_dict(),
            "Anchor head, original support or exact protected circuit changed")
    for name, value in INPUTS[task].items():
        require(candidate[name] == value, "Anchor sensory identity changed")
    require(measurement["candidate_endpoint"] == data["endpoint"], "Anchor native endpoints changed")
    calibration = observer_replay(measurement["candidate_calibration"], data["train"], data["rows"], task, fold)
    np.testing.assert_allclose(calibration["objective"]["total"], measurement["objective"], rtol=0, atol=1e-9)
    np.testing.assert_allclose(review["J"], measurement["objective"], rtol=0, atol=1e-9)
    return dict(reg=reg, original=original, data=data, measurement=measurement,
                legacy_spec=spec, calibration=calibration)


def choice_constraint_deltas(models, tolerance=1e-12):
    require(set(models) == {"candidate", "reference"}
            and all(set(values) == set(GUARDS) for values in models.values()),
            "Every original separate choice metric must be present")
    deltas = {n: float(models["candidate"][n] - models["reference"][n] - tolerance) for n in GUARDS}
    require(all(math.isfinite(v) for v in deltas.values()), "Constraints must be finite observations")
    return deltas


def anchor_measurement(registration, task):
    """Normalize the exact measured center; this is no new native repetition."""
    cpu, tick = time.process_time(), time.monotonic()
    anchor = load_anchor(registration, task)
    old, d = anchor["measurement"], anchor["data"]
    reg = anchor["reg"]
    models = dict(candidate=d["models"]["candidate"], reference=d["models"]["candidate"])
    return dict(schema=RESULT_SCHEMA, status="valid", task=task, context="source_0",
                candidate="cached-protected-anchor", trial_index=0, parameter_key=key(task, "source_0", [.5] * 3),
                unit_point=[.5] * 3, parameters=circuit(task, [.5] * 3).to_dict(),
                owner_identity=anchor_signature(task), registration=bind(registration),
                legacy_measurement=reg["anchors"][task]["measurement"],
                legacy_independent_review=reg["anchors"][task]["independent_review"],
                cached_anchor_measurement=reg["anchors"][task]["measurement"],
                cached_anchor_independent_review=reg["anchors"][task]["independent_review"],
                native_bank=old["native_bank"], candidate_endpoint=d["endpoint"], reference_endpoint=d["endpoint"],
                actual_output_head_sha256=HEADS[task], human_supervised_connector=task == "3class",
                primary_confidence=CONFIDENCE[task],
                original_TRAIN_signature=SUPPORT[task], human_TRAIN_rows=len(d["train"]),
                ownTRAIN_native_paths=len(d["rows"]), full_presented_native_images=180 * int(task[0]),
                original_TRAIN_margins=d["fold"]["human_human_margins"], choice_metrics=models,
                choice_guard_deltas=choice_constraint_deltas(models), choice_feasible=True,
                native_controls_eligible=True, objective=old["objective"],
                objective_details=anchor["calibration"]["objective"],
                candidate_calibration=old["candidate_calibration"], anchor_calibration=anchor["calibration"],
                independent_observer_replay_passed=True, all_required_mean_groups_predicted=True,
                noise_variance=None, constraint_noise_variances=None,
                noise_variance_status="unresolved_single_actual_repeat_not_zero_variance",
                actual_native_objective=True, score_is_surrogate_prediction=False,
                independent_review_ready=True, reference_observer_reused=True,
                held_human_outcomes_read=False, new_native_paths=0, new_fits=0,
                source_sha256=reg["source_sha256"], prior_costs=reg["prior_costs"], prior_costs_not_reset=True,
                actual_process_seconds=time.process_time() - cpu, wall_seconds=time.monotonic() - tick,
                human_fit_accepted=False, goal_complete=False)


def proposal_ownership(requests, task, point, registration):
    require(requests["schema"] == "goal37_recurrence_native_candidates_v1"
            and requests["registration"] == bind(registration)
            and requests["held_human_outcomes_read"] is False,
            "An exact immutable ownTRAIN Ax request is required")
    group = requests["tasks"][task]
    identity = dict(task=task, context="source_0", head_sha256=HEADS[task],
                    objective_sha256=sha(registration), support_sha256=SUPPORT[task],
                    anchor_sha256=anchor_signature(task))
    identity_sha = fingerprint(identity)
    require(group["identity"] == identity and group["identity_sha256"] == identity_sha
            and point["optimizer_identity_sha256"] == identity_sha
            and point["evaluation_key"] == fingerprint(dict(identity_sha256=identity_sha,
                                                             parameter_key=point["parameter_key"])),
            "Point belongs to another head, objective, anchor or proposal identity")
    matches = [r for r in group["candidates"] if r["trial_index"] == point["trial_index"]]
    require(len(matches) == 1, "One reserved native point per trial is required")
    row = matches[0]
    require(row["status"] == "pending" and all(row[n] == point[n] for n in
            ("unit_point", "parameter_key", "parameters", "evaluation_key", "method", "trial_index")),
            "Native measurement cannot replace another reserved trial")
    state, history = bound(group["ax_state_binding"]), bound(group["history_binding"])
    require(state["identity"] == history["identity"] == identity
            and state["identity_sha256"] == history["identity_sha256"] == identity_sha
            and state["records"] == history["records"]
            and history["ax_state_snapshot_binding"] == group["ax_state_binding"]
            and row in state["records"], "Frozen Ax state/history do not own this pending request")


def native_provenance(bank, entry, registration, reg):
    """A label is insufficient: bind the actual registered job and exact-v1 inventory."""
    manifest, terminal, design = [bound(bank[n]) for n in ("jobs_manifest", "terminal_state", "design")]
    require(manifest["run_id"] == terminal["run_id"] == design["run_id"]
            and manifest["native_measurement_design"] == bank["design"]
            and design["bindings"]["objective_registration"] == bind(registration)
            and design["bindings"]["requests"] == bank["requests"],
            "Native bank is not owned by the exact current registration")
    jobs = {j["job"]: j for j in manifest["jobs"]}
    proofs = {j["job"]: j for j in bank["jobs"]}
    require(len(jobs) == len(manifest["jobs"]) and len(proofs) == len(bank["jobs"])
            and set(jobs) == set(proofs) == set(design["jobs"]), "Every registered point requires one verified owner")
    job, proof, saved = jobs[entry["job"]], proofs[entry["job"]], terminal["jobs"][entry["job"]]
    plan = job["native_plan"]
    point = entry["kinetic_point"]
    proposal_ownership(bound(bank["requests"]), entry["task"], point, registration)
    require(job.get("current_recurrence_interaction_v37") is True
            and job["recurrence_interaction_design"] == design["jobs"][entry["job"]]
            and plan["point"] == point and plan["candidates"] == [entry["candidate"]]
            and plan["coverage"]["native_data_paths"] == entry.get("expected_native_paths", entry["native_paths"])
            and job["tasks"] == [entry["task"]] and job["expected_version_number"] == 1
            and saved["ref"] == job["kernel_slug"] and saved["status"] == "COMPLETE"
            and saved["version_number"] == 1 and proof["status"] == "verified",
            "Exact job, physical point, terminal version or coverage changed")
    inv = bound(proof["inventory"])
    require(inv["backup_complete"] is True and not inv.get("listing_stale")
            and inv["job"] == job["job"] and inv["account"] == job["account"]
            and inv["ref"] == job["kernel_slug"] and inv["version_number"] == 1
            and inv["session_status"] == "COMPLETE" and inv["files"]
            and all(f["backup_status"] in ("downloaded", "verified") for f in inv["files"])
            and len(inv["files"]) == proof["published_files"], "All exact-version artifacts must be preserved")
    require(sha(job["bundle_path"]) == job["bundle_sha256"], "Native source archive changed")
    sources = bank["collector_source_sha256"]
    require(sources and all(reg["source_sha256"].get(n) == h == sha(ROOT / n) for n, h in sources.items()),
            "Independent native verifier source closure changed")
    server = bound(bank["official_submission"])
    official, = [r for r in server["jobs"] if r["ref"] == job["kernel_slug"]]
    require(server["status"] == "verified" and server["jobs_manifest_sha256"] == bank["jobs_manifest"]["sha256"]
            and official["version"] == 1 and official["is_private"] is True
            and official["enable_gpu"] is True and official["requested_machine"] == "NvidiaTeslaT4"
            and official["source_fingerprint"] == saved["source_fingerprint"],
            "Exact server source, private GPU request or version changed")
    return dict(job=job, proof=proof, point=point)


def prepare(registration, bank_path, task, candidate):
    anchor = load_anchor(registration, task)
    reg, old = anchor["reg"], anchor["data"]
    bank = read(bank_path)
    require(bank.get("schema") == BANK_SCHEMA and bank.get("status") == "verified"
            and bank.get("held_human_outcomes_read") is False and bank["registration"] == bind(registration),
            "An exact registered independently verified native bank is required")
    matching = [e for e in bank["candidates"] if e["task"] == task
                and (e.get("candidate", {}).get("id") == candidate or e.get("job") == candidate)]
    require(len(matching) == 1, "Exactly one actual registered point must match the candidate")
    entry = matching[0]
    native = native_provenance(bank, entry, registration, reg)
    point, setting, job = native["point"], entry["candidate"], native["job"]
    unit = point["unit_point"]
    n = 180 * int(task[0])
    require(point["schema"] == "goal37_recurrence_interaction_point_v1"
            and point["task"] == task and point["context"] == "source_0"
            and type(point["trial_index"]) is int and 1 <= point["trial_index"] <= 6
            and point["parameter_order"] == list(ORDER)
            and point["parameter_key"] == key(task, "source_0", unit)
            and point["parameters"] == circuit(task, unit).to_dict()
            and entry["recurrence_point"] == point
            and setting["circuit"] == circuit(task, unit).to_dict()
            and setting["mapping_sha256"] == HEADS[task] and entry["context"] == "source_0",
            "Protected three-dimensional point differs")
    require(all(setting[k] == v for k, v in INPUTS[task].items()), "Protected sensory interface changed")
    endpoint = dict(path=entry["endpoint_path"], sha256=entry["endpoint_sha256"])
    require(bind(endpoint["path"]) == endpoint
            and Path(endpoint["path"]).resolve().is_relative_to(Path(bank_path).resolve().parent),
            "Verified native endpoint bytes or containment changed")
    if entry.get("status") == "native_control_infeasible":
        require(entry["native_paths"] == 0 and entry["image_indices"] == []
                and entry["expected_native_paths"] == n and entry["readout_eligible"] is False
                and entry["full_presented_stimulus_coverage"] is False
                and not Path(endpoint["path"]).read_bytes(), "Guard-only failure cannot borrow image outcomes")
        return dict(reg=reg, anchor=anchor, entry=entry, bank=bank, point=point, job=job,
                    fold=old["fold"], train=old["train"], target=old["target"], rows=[], reference=old["rows"],
                    endpoint=endpoint, reference_endpoint=old["endpoint"], models=None,
                    gate=dict(guards=None, controls_eligible=False, eligible=False))
    require(entry["native_paths"] == n and entry["image_indices"] == list(range(n))
            and entry["native_repeats_per_image"] == 1 and entry["full_presented_stimulus_coverage"] is True
            and entry["final_R10_confirmation"] is False and entry["status"] == "native_paths_verified"
            and type(entry["readout_eligible"]) is bool, "Complete actual R1 coverage differs")
    from behavioral.research.recurrence_interaction_plan import DATA_PHASE
    full_anchor = [read_row for read_row in map(json.loads,
                   Path(old["endpoint"]["path"]).read_text(encoding="utf-8").splitlines())]
    samples = {r["index"]: r for r in full_anchor}
    rows, seen, paths = [], set(), set()
    for row in map(json.loads, Path(endpoint["path"]).read_text(encoding="utf-8").splitlines()):
        i, physical = row["index"], row["physical_native_path"]
        require(i in samples and i not in seen, "Native image support is foreign or duplicated")
        sample = samples[i]
        require(row["task"] == task and row["split"] == "test_noisy" and row["repeat"] == 0
                and row["phase"] == DATA_PHASE
                and row["setting"] == setting and physical["ref"] == job["kernel_slug"]
                and physical["version"] == 1 and physical["seed"] == row["native_seed"] == NATIVE_SEED
                and physical["batch"] == row["batch"] and physical["slot"] == row["expected_slot"] == row["slot"]
                and 0 <= row["slot"] < 20 and all(row[k] == sample[k] for k in
                    ("source_id", "label", "noise_level", "slot", "native_seed")),
                "Native sensory identity or paired physical stream changed")
        require_row_policy(row, POLICIES[task])
        identity = tuple(physical[k] for k in ("ref", "version", "batch", "slot", "seed"))
        require(identity not in paths and type(row["choice"]) is int and -1 <= row["choice"] < int(task[0])
                and type(row["tie"]) is bool and type(row["timeout"]) is bool,
                "Every native trajectory must be a distinct actual response")
        if row["choice"] >= 0:
            require(not row["tie"] and not row["timeout"] and row["L_s"] is not None and row["gap_hz"] is not None
                    and np.isfinite([row["L_s"], row["gap_hz"]]).all() and min(row["L_s"], row["gap_hz"]) >= 0,
                    "Unique decisions require actual finite neural time and rate gap")
        else:
            require(row["tie"] != row["timeout"], "Tie and timeout remain distinct; no fabricated response")
        rows.append(row); seen.add(i); paths.add(identity)
    require(len(rows) == n and seen == set(range(n)), "All full noisy stimuli need an actual native path")
    sources = set(old["fold"]["train_ids"])
    own = [r for r in rows if r["source_id"] in sources]
    require(len(own) == TRAIN_IMAGES[task], "Complete original ownTRAIN images required")
    k = int(task[0])
    models = dict(candidate=metrics(old["target"].matrix, make_native(own, k).matrix, k),
                  reference=metrics(old["target"].matrix, make_native(old["rows"], k).matrix, k))
    controls = bool(entry["readout_eligible"] and old["entry"]["readout_eligible"])
    return dict(reg=reg, anchor=anchor, entry=entry, bank=bank, point=point, job=job,
                fold=old["fold"], train=old["train"], target=old["target"], rows=own, reference=old["rows"],
                endpoint=endpoint, reference_endpoint=old["endpoint"], models=models,
                gate=choice_gate(models["candidate"], models["reference"], controls))
