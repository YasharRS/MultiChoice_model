"""Independently recompute a complete sized Wang release from its preserved native traces."""

from argparse import ArgumentParser
import ast
from base64 import b64decode
from hashlib import sha256
from io import BytesIO
from itertools import combinations
import json
from pathlib import Path, PurePosixPath
import re
from zipfile import ZipFile

import numpy as np
from threadpoolctl import threadpool_limits

from behavioral.research.case_locked_readout import apply_policy
from behavioral.research.control_eligibility import preferred_response
from behavioral.research.final_wang_native import PROTECTED, load_archive
from behavioral.research.intrinsic_plan import control_evidence
from decision.inputs import RateSchedule
from decision.readout import causal_rates
from decision.synaptic_precision import SynapticCircuit, parameter_vectors
from decision.validation import compare_snapshots
from tools import continuous_wang_hosted_loop as optimization
from tools import final_wang_kaggle_gpu as gpu
from tools import final_wang_kaggle_loop as tiers
from tools import final_wang_kaggle_objective as objective
from tools import prepare_sized_wang_hosted_resume as custody
from tools import review_final_wang_hosted as legacy
from tools import watch_sized_wang_hosted as observer
from tools.final_wang_kaggle_entry import scoring_record
from tools.propose_final_wang_fit import INITIAL, bind, checked, coordinates, read, require, save
from tools.review_continuous_wang_hosted import compare_values
from tools.sized_wang_hosted_entry import REFERENCE_FIELDS, center_accepts, verify_rows
from tools.windows_artifact_inventory import WindowsArtifactInventory


SCHEMA = "sized_wang_hosted_independent_review_v1"
R1, R3, R10 = optimization.R1, optimization.R3, optimization.R10
NATIVE = "wang_fit/native/"
RELEASE = "wang_fit/release_sha256.json"
FINAL = "wang_fit/final_result.json"
PARAMETERS = "wang_fit/optimized_wang_parameters.json"
PLOT_STEMS = {"pooled_curves", "class_noise_curves", "response_matrix", "missing_choices", "optimization_trace"}


def member_bytes(archive, manifest, name):
    data = archive.read(name)
    require(sha256(data).hexdigest() == manifest["files"][name], f"Frozen input member changed: {name}")
    return data


def notebook_overlay(item):
    notebook = checked(item["notebook"])
    cells = [cell["source"] for cell in notebook["cells"] if cell["cell_type"] == "code"]
    require(len(cells) == 1, "Use the sealed one-cell sized notebook")
    constants = {}
    for statement in ast.parse("".join(cells[0])).body:
        if isinstance(statement, ast.Assign) and len(statement.targets) == 1 and isinstance(statement.targets[0], ast.Name):
            name = statement.targets[0].id
            if name in {"OVERLAY", "PAYLOAD_SHA256", "PACKAGE_SHA256", "GEOMETRY_SHA256"}:
                require(name not in constants, "Duplicate sealed notebook assignment")
                constants[name] = ast.literal_eval(statement.value)
    overlay = {name: b64decode(text, validate=True) for name, text in constants["OVERLAY"].items()}
    hashes = {name: sha256(data).hexdigest() for name, data in overlay.items()}
    require(hashes == item["source_overlay_sha256"]
            and constants["PAYLOAD_SHA256"] == item["input_capsule"]["sha256"]
            and constants["PACKAGE_SHA256"] == item["incarnation"]
            == gpu.digest(dict(base_sha256=item["input_capsule"]["sha256"], overlay_sha256=hashes))
            and constants["GEOMETRY_SHA256"] == item["geometry"]["geometry_sha256"],
            "Sized notebook, immutable capsule or source overlay changed")
    return overlay


def frozen_inputs(item, pin):
    overlay = notebook_overlay(item)
    job = json.loads(overlay["base_job.json"])
    target = json.loads(overlay["objective_summary.json"])
    study = json.loads(overlay["hosted_study.json"])
    geometry = gpu.native_geometry(job, pin["task"])
    require(geometry == item["geometry"] and geometry["geometry_sha256"] == pin["geometry_sha256"]
            and target["registration_sha256"] == study["registration_sha256"] == pin["objective"]
            and target["task"] == study["task"] == pin["task"] and not any(study["search"].values())
            and not (REFERENCE_FIELDS & target.keys()), "Original (N=2000) scores cannot enter sized verification")
    require(bind(item["input_capsule"]["path"]) == item["input_capsule"], "Private input capsule changed")
    with ZipFile(item["input_capsule"]["path"]) as archive:
        manifest = json.loads(archive.read("hosted_manifest.json"))
        require(manifest["task"] == pin["task"] and manifest["raw_human_records_included"] is False
                and manifest["image_level_human_outcomes_included"] is False
                and manifest["aggregate_human_targets_included"] is True,
                "Require the aggregate-only originally verified objective")
        original = json.loads(member_bytes(archive, manifest, "base_job.json"))
        original_target = json.loads(member_bytes(archive, manifest, "objective_summary.json"))
        paired = json.loads(member_bytes(archive, manifest, "paired_plan.json"))
        require({key: value for key, value in job.items() if key != "geometry"} == original
                and target == {key: value for key, value in original_target.items() if key not in REFERENCE_FIELDS},
                "Sized jobs may change geometry but must preserve the exact frozen human target, stimuli and rules")
        spec = job["descriptive_evidence"]
        root = spec["relative_directory"]
        payload = member_bytes(archive, manifest, f"{root}/manifest.json")
        rates = json.loads(payload)
        base = PROTECTED[pin["task"]]
        require(sha256(payload).hexdigest() == spec["manifest_sha256"]
                and rates["checkpoint_sha256"] == base["checkpoint"]
                and rates["mapping_sha256"] == base["mapping"], "Frozen sensory identity changed")
        raw = member_bytes(archive, manifest, f"{root}/evidence.npz")
        require(sha256(raw).hexdigest() == rates["evidence_sha256"], "Frozen sensory payload changed")
        with np.load(BytesIO(raw), allow_pickle=False) as values:
            evidence = values["input_evidence"]
            gain = float(values["gain_hz"])
            require(np.array_equal(values["index"], np.arange(base["images"]))
                    and evidence.dtype == np.float64 and evidence.shape == (base["images"], 30, job["n_choices"])
                    and np.isfinite(evidence).all() and np.all(evidence >= 0)
                    and np.isfinite(gain) and gain > 0., "Malformed frozen sensory evidence")
    objective.checked_target(target)
    gpu.coverage(paired["repeats"], pin["task"])
    return job, target, paired, evidence, gain, overlay


def exact_archive(terminal_path):
    terminal_ref = bind(terminal_path)
    terminal = checked(terminal_ref)
    require(Path(terminal_ref["path"]).name == "terminal_receipt.json" and terminal["schema"] == observer.TERMINAL_SCHEMA
            and terminal["remote_terminal_status"] == "COMPLETE" and terminal["artifacts_complete"] is True,
            "Scientific review requires a complete exact-version terminal backup")
    pin = terminal["pin"]
    require(observer.load_pin(pin["manifest"]["path"], pin["task"]) == pin,
            "Terminal proof does not bind the verified private notebook and version")
    root = Path(terminal_ref["path"]).parent
    inventory_ref = terminal["inventory"]
    inventory_path = Path(inventory_ref["path"])
    require(inventory_path.parent == root and inventory_path.name == f"terminal_inventory_{inventory_ref['sha256']}.json",
            "Use the sealed inventory from the exact terminal watcher")
    inventory = checked(inventory_ref)
    observer.inventory_identity(inventory, pin)
    require(inventory["session_status"] == terminal["remote_terminal_status"] and inventory["backup_complete"] is True
            and inventory["listing_stale"] is False and terminal["file_count"] == inventory["available_files"]
            == inventory["downloaded_files"] == len(inventory["files"])
            and all(row["currently_published"] for row in inventory["files"]),
            "Scientific review cannot use partial, stale or unpublished output")
    job = dict(job=inventory["job"], account=pin["owner"], kernel_slug=pin["ref"])
    archive = WindowsArtifactInventory(inventory_path, job, dict(version_number=pin["version"]), root)
    require(not archive.unavailable, "Some exact terminal files have no verified local archive")
    return terminal_ref, terminal, pin, checked(pin["handoff"]), archive


def checked_release(archive, identity, geometry):
    files = archive.verified
    require({RELEASE, FINAL, PARAMETERS, custody.CENTER, custody.IDENTITY} <= files.keys()
            and "wang_fit/center_refusal.json" not in files,
            "An optimizer log, pause or refusal cannot be a successful sized R10 release")
    released = read(files[RELEASE])
    figures = {f"figures/{stem}.{suffix}" for stem in PLOT_STEMS for suffix in ("png", "pdf")}
    mandatory = figures | {"final_result.json", "optimized_wang_parameters.json", "center_reference.json", "source_identity.json"}
    require(mandatory <= released.keys(), "Incomplete scoped final report or plot inventory")
    for name, fingerprint in released.items():
        path = PurePosixPath(name)
        require(path.as_posix() == name and not path.is_absolute() and ".." not in path.parts
                and (len(path.parts) == 1 or (len(path.parts) == 2 and path.parts[0] == "figures"))
                and f"wang_fit/{name}" in files and archive.files[f"wang_fit/{name}"]["sha256"] == fingerprint,
                f"Released file is missing, mismatched, or outside its scope: {name}")
    report = read(files[FINAL])
    selected = read(files[PARAMETERS])
    require(SynapticCircuit.from_dict(selected).to_dict() == selected and report["accepted"] is True
            and report["status"] == "accepted" and report["schema"] == optimization.SCHEMA
            and report["task"] == identity["task"] and report["identity"] == identity
            and report["incarnation"] == report["package_sha256"] == identity["package_sha256"]
            and report["objective_registration_sha256"] == identity["objective"]
            and report["resized_geometry"] == geometry and report["reused_legacy_geometry_costs"] == 0
            and report["RT_scored"] is False and report["used_raw_human_data"] is False
            and report["selected_wang_parameters"] == report["recommended_wang_parameters"]
            == report["selection"]["parameters"] == selected and report["fit_scope"] == "descriptive_same_human_cohort",
            "Reported parameters do not bind one accepted sized identity")
    require(report["selection"]["kind"] in ("verified_sized_center", "paired_R3_candidate"),
            "Unknown sized selection method")
    return report, selected, released


def expected_variables(cfg, parameters):
    v = parameter_vectors(cfg, SynapticCircuit.from_dict(parameters))
    values = {"wang_e.fit_wp":v["wp"], "wang_e.fit_wm":v["wm"],
              "wang_e.fit_tau_nmda":v["tau_nmda_ms"] * .001,
              "wang_e.fit_inhibition":v["inhibition_e"], "wang_i.fit_inhibition":v["inhibition_i"],
              "wang_e.tau":v["excitatory_tau_ms"] * .001, "wang_i.tau":v["inhibitory_tau_ms"] * .001,
              "wang_input_background_e.rates":v["background_e_hz"], "wang_input_background_i.rates":v["background_i_hz"]}
    for group in ("e", "i"):
        values.update({f"wang_{group}.fit_nmda_conductance":v[f"nmda_{group}"],
                       f"wang_{group}.fit_tau_ampa":v[f"ampa_decay_ms_{group}"] * .001,
                       f"wang_{group}.fit_tau_gaba":v[f"gaba_decay_ms_{group}"] * .001,
                       f"wang_{group}.fit_sensory_jump":v[f"sensory_event_scale_{group}"]})
    return values


def expected_control_evidence(item, n_choices, gain, protocol):
    """Rebuild the registered preferred stimulus independently of the GPU worker."""
    if (protocol is None or gpu.short_stimulus().positive_control_name(protocol) == "40 Hz"
            or item["control"] != "preferred"):
        return control_evidence(item, n_choices, gain)
    require(gpu.short_stimulus().positive_control_name(protocol) == "240/40 Hz"
            and type(item["preferred"]) is int and item["preferred"] in range(n_choices),
            "Unknown registered positive control or preferred population")
    rates = np.full(n_choices, 40.)
    rates[item["preferred"]] = 240.
    return np.broadcast_to(rates / gain, (30, n_choices)).copy()


def audit_batch(archive, folder, mode, items, parameters, cfg, job, evidence, gain, slots=None, *, raw_output=None):
    files = archive.verified
    geometry = job["geometry"]
    protocol = gpu.protocol_for_job(job, geometry)
    tags = gpu.native_tags(geometry, protocol)
    slots = list(range(cfg.batch_size)) if slots is None else slots
    proof = read(files[folder + "/verified.json"])
    attempt = proof["activity"]
    require(proof["key"] == gpu.batch_identity(mode, items, parameters, cfg.seed, slots, geometry, protocol)
            and proof["native_end"] > proof["native_start"]
            and all(proof.get(key) == value for key, value in tags.items())
            and re.fullmatch(r"attempt-[0-9a-f]{32}/activity\.npz", attempt),
            "Actual batch did not bind the sized geometry, physical arguments and seed")
    artifact = folder + "/" + attempt
    prefix = artifact.removesuffix("activity.npz")
    argument = prefix + "runtime_arguments.json"
    require(archive.files[artifact]["sha256"] == proof["activity_sha256"]
            and archive.files[argument]["sha256"] == proof["argument_receipt_sha256"],
            "Native activity or runtime argument receipt changed")
    values = load_archive(files[artifact])
    gpu.validate_sized_counts(values, cfg)
    require(values["pool_counts"].dtype == np.uint16, "Reject truncated or legacy uint8 population counts")
    requested = np.zeros((cfg.batch_size, 30, cfg.n_choices), dtype=np.float64)
    for slot in slots:
        item = items[slot]
        requested[slot] = (expected_control_evidence(item, cfg.n_choices, gain, protocol) if mode == "control"
                           else evidence[item["index"]])
    require(float(values["gain_hz"]) == gain and np.array_equal(values["input_evidence"], requested),
            "Raw timed sensory evidence changed")
    transport = read(files[argument])
    returned = transport["readback_payload"]
    name = prefix + "runtime_arguments.readback.npz"
    require(transport["status"] == "device_run_completed_readback_verified"
            and transport["parameter_readback"] and all(check["passed"] is True for check in transport["parameter_readback"])
            and returned["file_name"] == "runtime_arguments.readback.npz"
            and archive.files[name]["sha256"] == returned["sha256"] and archive.files[name]["downloaded_bytes"] == returned["bytes"],
            "Missing completed physical parameter readback")
    actual = load_archive(files[name])
    expected = expected_variables(cfg, parameters)
    require(actual.keys() == expected.keys() and all(actual[key].dtype == expected[key].dtype
            and np.array_equal(actual[key], vector) for key, vector in expected.items()),
            "Returned circuit arrays differ from the requested same-geometry physical parameters")
    if protocol is None:
        legacy.audit_transport(transport, files[name], requested, gain, cfg.n_choices, cfg.seed)
        raw_rate = causal_rates(values["pool_counts"], dt_ms=cfg.dt_ms, pool_size=cfg.pool_size, window_ms=50.)
        chosen = apply_policy(raw_rate, values["time_ms"], job["decision_readout"], window_ms=1000.)
    else:
        stimulus = gpu.short_stimulus().stimulus_schedule(requested, gain, cfg, protocol, control=(mode == "control"))
        schedule = RateSchedule(stimulus, dt_ms=cfg.dt_ms).packed(cfg)
        legacy.audit_transport(transport, files[name], requested, gain, cfg.n_choices, cfg.seed, physical_schedule=schedule)
        chosen = gpu.short_stimulus().decode(values["pool_counts"], values["time_ms"], cfg, protocol)
    require(all(np.array_equal(values[key], field, equal_nan=True) for key, field in chosen.items()),
            "Saved choices do not replay using the true pool size and locked decision rule")
    if raw_output is not None:
        raw_output(values)
    if mode == "anchor":
        name = prefix + "replay_raster.npz"
        require(archive.files[name]["sha256"] == proof["raster_sha256"], "Sized replay raster changed")
        return proof, dict(values, **load_archive(files[name]))
    if mode == "control":
        stimulus_label = gpu.short_stimulus().positive_control_name(protocol) if protocol is not None else "40 Hz"
        result = (dict(background_crossings=int(np.count_nonzero(~chosen["timeout"])))
                  if items[0]["control"] == "background" else
                  dict(preferred=preferred_response(items, chosen["choice"], cfg.n_choices, stimulus_label=stimulus_label)))
        require(result == proof["gate"], "Native control gate was inaccurately reported")
        return proof, result
    rows = [dict(gpu.endpoint(item, chosen, slot, cfg.seed), **tags) for slot, item in enumerate(items)]
    require(rows == proof["rows"], "Native decisions differ from independently replayed image rows")
    return proof, rows


def verify_kinetic(archive, worker, cfg, overlay, expected):
    files = archive.verified
    root = worker + "/kinetic_fixture/"
    gate = read(files[worker + "/kinetic_gate.json"])
    require(expected == archive.files[worker + "/kinetic_gate.json"]["sha256"]
            and gate == read(files[root + "report.json"])
            and gate["schema"] == "sized_wang_kinetic_cpu_cuda_v1"
            and gate["passed"] is True and gate["cpu_cuda_validated"] is True
            and gate["full_neurons_per_replica"] == cfg.total_neurons
            and gate["config"]["n_choices"] == cfg.n_choices and gate["batch_size"] == 2
            and gate["selective_neurons_per_choice"] == cfg.pool_size,
            "Both devices require a real sized CPU/CUDA fixture")
    for name in ("config.py", "synaptic_precision_graph.py", "sized_kinetic_validation.py"):
        require(gate["source_sha256"][name] == sha256(overlay["decision/" + name]).hexdigest(),
                "The kinetic fixture used a different geometry implementation")
    for name, fingerprint in gate["artifacts"].items():
        require(PurePosixPath(name).name == name and root + name in files
                and archive.files[root + name]["sha256"] == fingerprint,
                "Kinetic fixture evidence was not preserved")
    require(set(gate["cases"]) == {"default", "mixed_ab", "mixed_ba"}, "Incomplete sized CPU/CUDA fixture cases")
    for name, checks in gate["cases"].items():
        require(checks["cpu"]["passed"] is True and checks["cpu_cuda"]["passed"] is True
                and compare_snapshots(load_archive(files[root + f"cpu_{name}.npz"]),
                                      load_archive(files[root + f"cuda_{name}.npz"]))["passed"],
                "Archived fresh sized CPU/CUDA arrays do not independently agree")
    require(all(gate["cases"]["mixed_ab"][f"isolated_slot_{n}"]["passed"] for n in range(2)),
            "Sized CPU fixture lacks verified replica isolation")


def audit_seed_replay(archive, job, paired, evidence, gain, overlay, *, required_seeds=None):
    geometry = job["geometry"]
    protocol = gpu.protocol_for_job(job, geometry)
    tags = gpu.native_tags(geometry, protocol)
    approvals = {}
    kinetic_sessions = set()
    pattern = re.compile(rf"{NATIVE}sessions/([0-9a-f]{{32}})/(\d+)/replay/approved\.json")
    for name, path in archive.verified.items():
        match = pattern.fullmatch(name)
        if match is None:
            continue
        session, number = match.groups()
        seed = int(number)
        replay = name.removesuffix("/approved.json")
        root = replay.removesuffix("/replay")
        cfg = gpu.native_config(geometry["task"], seed, geometry, protocol)
        anchor = paired["anchors"][number]
        saved = read(path)
        devices = saved["physical_devices"]
        require(all(saved.get(key) == value for key, value in tags.items()) and saved["seed"] == seed
                and len(devices) == len(set(devices)) == 2 and all(isinstance(pci, str) and pci for pci in devices),
                "Replay did not use two distinct physical GPUs")
        flags = []
        for index, pci in enumerate(devices):
            worker = f"{root}/gpu{index}"
            setup = read(archive.verified[worker + "/setup.json"])
            ready = read(archive.verified[worker + "/ready.json"])
            generated = archive.verified[worker + "/generated_main.cu"].read_bytes()
            seed_proof = ready["seed_receipt"]
            require(setup["seed"] == seed and setup["anchor"] == anchor and type(setup["run_kinetic_gate"]) is bool
                    and ready["pci"] == pci and ready["config"] == cfg.to_dict()
                    and all(setup.get(key) == ready.get(key) == value for key, value in tags.items())
                    and seed_proof["seed"] == seed and seed_proof["source_sha256"] == sha256(generated).hexdigest()
                    and re.fullmatch(r"[0-9a-f]{64}", seed_proof["binary_sha256"])
                    and re.findall(rb"random_number_buffer\.set_seed\(\s*(\d+)ULL\s*\)\s*;", generated)
                    == [number.encode()], "Actual generated CUDA source or architecture does not match the replay")
            flags.append(setup["run_kinetic_gate"])
            if flags[-1]:
                verify_kinetic(archive, worker, cfg, overlay, saved["kinetic_fixture_reports"][index])
        require(flags[0] == flags[1], "The two sized workers must run the same fresh kinetic gate")
        if flags[0]:
            kinetic_sessions.add(session)
        mask = list(range(0, cfg.batch_size, 2))
        outcomes = []
        for phase, slots in (("full", None), ("masked", mask)):
            pair = [audit_batch(archive, f"{replay}/{phase}-{d}", "anchor", anchor["items"], geometry["center"],
                                cfg, job, evidence, gain, slots) for d in range(2)]
            a, b = (row[0] for row in pair)
            require(max(a["native_start"], b["native_start"]) < min(a["native_end"], b["native_end"]),
                    "Sized technical replays did not actually overlap across devices")
            outcomes.extend(raw for _, raw in pair)
        rebuilt = gpu.sized_replay_check(outcomes, cfg, job["decision_readout"], mask, protocol)
        require(rebuilt == saved["fresh_sized_replay"], "Published full/masked sized replay proof differs")
        approvals.setdefault(seed, set()).add((session, root))
    observed = set(approvals)
    native_seeds = {row["seed"] for row in paired["repeats"]}
    required = native_seeds if required_seeds is None else set(required_seeds)
    require(required <= observed <= native_seeds
            and all(session in kinetic_sessions for paths in approvals.values() for session, _ in paths),
            "All exact physical repeat seeds need verified sized two-device proofs")
    return {seed: [root for _, root in sorted(paths)] for seed, paths in approvals.items()}


def assigned_pair(archive, approved, parameters, specs, proofs, *, mode):
    """Check both recorded GPU commands and their actual published results."""
    files = archive.verified
    for root in approved:
        prefix = root + "/gpu0/command-"
        for name, path in files.items():
            if not (name.startswith(prefix) and name.endswith(".json")):
                continue
            guid = name.removeprefix(prefix)
            expected = dict(mode=mode, parameters=parameters, batches=specs[0])
            if read(path) != expected:
                continue
            for device in range(2):
                folder = root + f"/gpu{device}/"
                command, result = folder + "command-" + guid, folder + "result-" + guid
                if (command not in files or result not in files
                        or read(files[command]) != dict(mode=mode, parameters=parameters, batches=specs[device])
                        or read(files[result]) != dict(ok=True, records=proofs[device])):
                    break
            else:
                return True
    return False


def audit_repeat(archive, record, parameters, job, evidence, gain, approved):
    geometry = job["geometry"]
    tags = gpu.geometry_tags(geometry)
    identity = gpu.trial_identity(parameters, geometry)
    repeat, seed = record["repeat"], record["seed"]
    cfg = gpu.native_config(geometry["task"], seed, geometry)
    folder = f"{NATIVE}trials/{identity}/repeat-{repeat:02d}"
    proof = read(archive.verified[folder + "/complete.json"])
    require(proof["identity"] == identity and proof["repeat"] == repeat and proof["seed"] == seed
            and all(proof.get(key) == value for key, value in tags.items()), "Trial uses another geometry or physical repeat")

    def batch_paths(batches, mode):
        ready, results, specs = [], [], []
        for n, items in enumerate(batches):
            stem = folder + (f"/control-{n}" if mode == "control" else f"/batch-{n:04d}")
            checked, outcome = audit_batch(archive, stem, mode, items, parameters, cfg, job, evidence, gain)
            ready.append(checked)
            results.append(outcome)
            specs.append(dict(items=items, slots=list(range(cfg.batch_size)), path=f"/kaggle/working/{stem}"))
        require(assigned_pair(archive, approved[seed], parameters, [specs[::2], specs[1::2]],
                              [ready[::2], ready[1::2]], mode=mode),
                "This repeat lacks recorded native commands and results on both approved CUDA workers")
        return results

    controls = batch_paths([row["items"] for row in job["native_plan"]["batches"][:2]], "control")
    require(controls[0]["background_crossings"] <= 1 and controls[1]["preferred"]["eligible"] is True
            and proof["controls"] == controls and proof["eligible"] is True,
            "An interpreted R10 repeat must pass both independently replayed native controls")
    data_batches = batch_paths(record["batches"], "data")
    rows = [row for batch in (*data_batches[::2], *data_batches[1::2]) for row in batch]
    require(rows == proof["rows"], "Completed sized repeat differs from its native batch endpoints")
    return rows


def recheck_score(saved, reconstructed):
    legacy.compare_score(saved, reconstructed)
    require(compare_values(saved, reconstructed), "Full condition metrics or score changed on native replay")


def reference_target(target, center_rows, saved):
    """Recompute every reference scoring arm independently, without drawing new uncertainty samples."""
    arms = {str(len(tier)): objective.native_arm(target, [row for row in center_rows if row["repeat"] in tier], tier)
            for tier in (R1, R3, R10)}
    per_repeat = {str(repeat): objective.native_arm(target, [r for r in center_rows if r["repeat"] == repeat], [repeat])
                  for repeat in R10}
    require(all(arm["objective"] is not None for arm in (*arms.values(), *per_repeat.values()))
            and compare_values(saved["reference_arms"], arms) and compare_values(saved["reference_repeats"], per_repeat),
            "Reported sized reference does not match the new native R10")
    repeats = [dict(J=arm["objective"]["J"], **{key: arm["metrics"][key] for key in objective.CHOICE_GUARDS})
               for arm in per_repeat.values()]
    guide = {key: float(np.quantile([abs(a[key] - b[key]) for a, b in combinations(repeats, 2)], .90))
             for key in tiers.OUTCOMES}
    require(compare_values(saved["repeat_variability_guide"], guide), "Sized reference variability guide changed")
    return dict(target, reference_arms=arms, reference_repeats=per_repeat, repeat_variability_guide=guide)


def verify_acceptance(archive, report, selected, identity, target, reference, candidate_rows):
    if report["selection"]["kind"] == "verified_sized_center":
        require(selected == identity["center"] and candidate_rows is None
                and report["optimizer_started"] is False and report["recommended"] == "sized_center"
                and report["R1_waves"] == report["R3"] == report["R10_attempts"] == []
                and custody.OPTIMIZER not in archive.verified, "An accepted center is the one measured sized identity")
        require(center_accepts(reference), "Sized center does not satisfy the original separate margins and no-image control")
        locked = reference
    else:
        require(selected != identity["center"] and candidate_rows is not None and report["optimizer_started"] is True
                and report["recommended"] == "locked_candidate", "A selected candidate requires matched sized R10 evidence")
        require(coordinates(selected, identity["center"], INITIAL) is not None,
                "Selected circuit is outside the registered sized search slice")
        state = read(archive.verified[custody.OPTIMIZER])
        final = state["final"]
        guide = target["repeat_variability_guide"]
        # Use the archived decimal values for this byte hash. Their equivalence
        # to the independently measured reference and guide was checked above.
        center = read(archive.verified[custody.CENTER])
        expected = tiers.digest(dict(task=identity["task"], incarnation=identity["package_sha256"],
            center=identity["center"], initial=[dict(parameters=identity["center"], score=center["reference_R1"])],
            baseline_R10=center["reference_R10"], guide=center["repeat_variability_guide"], reservations=[],
            nominal_observations=[dict(parameters=identity["center"], passed=True)], archived_R3_resolved=[]))
        require(state["schema"] == optimization.SCHEMA and state["task"] == identity["task"]
                and state["incarnation"] == identity["package_sha256"] and state["pending"] is None
                and state["specification"] == expected and final is not None and final["accepted"] is True
                and all(report.get(k) == v for k, v in final.items()), "Release is not bound to the verified optimizer identity")
        require(report["R1_waves"] == state["waves"] and report["R3"] == state["R3"]
                and report["R10_attempts"] == state["R10_attempts"]
                and report["archived_R1_count"] == 1, "Release omitted prior physical trial records")

        def from_tier(tier, record):
            proof = tiers._evaluation_path(state, Path("wang_fit/optimization"), selected, tier, False).as_posix()
            rebuilt = scoring_record(target, selected, tier, [row for row in candidate_rows if row["repeat"] in tier])
            recheck_score(record["score"], rebuilt)
            recheck_score(read(archive.verified[proof]), rebuilt)
            return rebuilt

        selected_r1 = [record for wave in state["waves"] for record in wave["records"]
                       if wave["proposals"] == [selected] and record["parameters"] == selected]
        require(len(selected_r1) == 1, "Selected R10 lacks its one actual R1 evaluation")
        r1 = from_tier(R1, selected_r1[0])
        require(optimization.choose_repeat(dict(parameters=selected, score=r1), guide, set()),
                "Selected identity did not qualify for the registered repeat-extension rule")
        accepted_r3 = [record for record in state["R3"] if record["parameters"] == selected]
        require(len(accepted_r3) == 1 and accepted_r3[0]["eligible_to_lock"] is True,
                "Selected R10 requires a verified preceding R3 lock")
        r3 = from_tier(R3, accepted_r3[0])
        wins = sum(v < -objective.TOLERANCE for v in r3["per_repeat_J_delta"])
        require(optimization.accepted_r10(r3) and wins == accepted_r3[0]["improved_pairs"] and wins >= 2,
                "Selected identity did not pass the matched original R3 promotion requirements")
        accepted_r10 = [record for record in state["R10_attempts"] if record["accepted"]]
        require(len(accepted_r10) == 1 and accepted_r10[0]["parameters"] == selected,
                "Optimizer checkpoint must accept one exact sized R10 identity")
        locked = from_tier(R10, accepted_r10[0])
        require(optimization.accepted_r10(locked),
                "Paired R10 failed human-human margins, native choice or reference/no-image controls")
    recheck_score(report["locked_R10_report"], locked)
    recheck_score(report["recommended_R10_report"], locked)
    return locked


def audit(terminal_path):
    terminal_ref, terminal, pin, handoff, archive = exact_archive(terminal_path)
    item = handoff["tasks"][pin["task"]]
    checked(handoff["objective"])
    geometry = item["geometry"]
    identity = {name: pin[name] for name in ("task", "package_sha256", "objective", "total_neurons", "geometry_sha256")}
    identity.update(sized_fit_sha256=item["source_overlay_sha256"]["sized_fit.json"], center=geometry["center"])
    require(read(archive.verified[custody.IDENTITY]) == identity
            and custody.receipt(archive, custody.IDENTITY) == terminal["checkpoint"]["identity"]
            and custody.receipt(archive, custody.CENTER) == terminal["checkpoint"]["sized_center"],
            "Release lacks exact same-geometry native custody")
    report, selected, files = checked_release(archive, identity, geometry)
    job, target, paired, evidence, gain, overlay = frozen_inputs(item, pin)
    plan = paired["repeats"]
    streams = {(record["repeat"], sample["index"]): (sample, record["seed"])
               for record in plan for batch in record["batches"] for sample in batch}
    with threadpool_limits(limits=1):
        approvals = audit_seed_replay(archive, job, paired, evidence, gain, overlay)

        def full_rows(parameters):
            rows = [row for repeat in plan for row in audit_repeat(archive, repeat, parameters, job, evidence, gain, approvals)]
            return verify_rows(rows, streams, geometry, R10)

        center_rows = full_rows(geometry["center"])
        center = read(archive.verified[custody.CENTER])
        require(center["identity"] == identity and center["schema"] == "sized_wang_measured_reference_v1"
                and center["same_sized_geometry"] is True and center["repeat_ids"] == list(R10)
                and center["native_paths"] == len(center_rows) and center["native_rows_sha256"] == gpu.digest(center_rows),
                "The reported sized reference must cover all original images and ten actual repeats")
        target = reference_target(target, center_rows, center)
        reference = scoring_record(target, geometry["center"], R10, None, reference=True)
        recheck_score(center["reference_R10"], reference)
        recheck_score(center["reference_R1"], scoring_record(target, geometry["center"], R1, None, reference=True))
        recheck_score(report["reference_R10_report"], reference)
        candidate = None if selected == geometry["center"] else full_rows(selected)
        locked = verify_acceptance(archive, report, selected, identity, target, reference, candidate)
    require(bind(terminal_path) == terminal_ref and bind(archive.path) == terminal["inventory"],
            "Terminal evidence changed while replaying")
    return dict(schema=SCHEMA, status="independently_accepted_sized_R10", source=bind(__file__),
        terminal_receipt=terminal_ref, inventory=terminal["inventory"], pin=pin, identity=identity,
        release=custody.receipt(archive, RELEASE), released_files_sha256=files, selected_parameters=selected,
        selection=report["selection"]["kind"], verified_repeat_seeds=len(approvals), verified_physical_devices_per_pair=2,
        center_native_paths=len(center_rows), candidate_native_paths=len(candidate) if candidate is not None else 0,
        repeats_per_image=len(R10), score=locked, matched_reference_score=reference,
        separate_endpoints_pass=True, scientific_acceptance_verified=True, statistical_scope=report["fit_scope"],
        raw_human_rows_opened=False, model_fits=0, new_native_runs=0, remote_submissions=0)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--terminal-receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="Optional fresh local receipt; no remote or archive mutation")
    args = parser.parse_args()
    if args.output:
        require(not args.output.exists(), "Choose a fresh review receipt")
    result = audit(args.terminal_receipt)
    print(json.dumps(save(args.output, result) if args.output else result, ensure_ascii=False))


if __name__ == "__main__":
    main()
