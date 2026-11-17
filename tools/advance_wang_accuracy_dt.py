"""Advance the Wang accuracy–DT study from auditable local TRAIN measurements."""

from argparse import ArgumentParser
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from zipfile import ZipFile
import json
from statistics import pstdev

from behavioral.research import pooled_protocol
from behavioral.research.roshan_native_protocol import at_threshold
from behavioral.research.wang_accuracy_dt_stage import (
    activity_identity, compact_plan, image_ids_for_phase, phase_batches, verify_compact_plan,
)
from tools import plan_wang_accuracy_dt_search as search, score_wang_accuracy_dt as scoring
from tools.wang_accuracy_dt_gap_monitor import summarize_review
from tools.propose_final_wang_fit import INITIAL, bind, checked, circuit, require, save


SCHEMA = "wang_accuracy_dt_next_action_v1"
TRAIN_PHASES = {40: "train40", 100: "train100", 140: "train_full"}
FIDELITY = {phase: count for count, phase in TRAIN_PHASES.items()} | {"all": 180}
R1, R3, R10 = [0], list(range(3)), list(range(10))
REFERENCE_THRESHOLD = 25.0
PILOT_DIRECTIONS = (
    (1, 1, 1, 1),
    (1, -1, -1, 1),
    (-1, 1, -1, 1),
    (-1, -1, 1, -1),
)


def pilot_circuits(center):
    """Four deterministic joint perturbations in the interior of the approved bounds."""
    instance = circuit(center)
    rows = []
    for directions in PILOT_DIRECTIONS:
        values = {}
        for (name, bounds), direction in zip(INITIAL.items(), directions, strict=True):
            anchor = getattr(instance, name)
            bound = bounds[direction > 0]
            values[name] = anchor + .35 * (bound - anchor)
        rows.append(replace(instance, **values).to_dict())
    return rows


def trial(identifier, parameters, repeats, thresholds=search.THRESHOLDS):
    return dict(id=identifier, parameters=parameters, repeat_ids=list(repeats),
                threshold_hz=REFERENCE_THRESHOLD if REFERENCE_THRESHOLD in thresholds else float(thresholds[0]),
                thresholds_hz=tuple(thresholds))


def sequences(plan, phase, repeat_ids):
    return [
        (plan["repeats"][rep]["seed"], row)
        for rep in repeat_ids
        for batch in plan["repeats"][rep]["batches"][:phase_batches(plan, phase)]
        for row in batch
    ]


def archive_study(preflight_path, deployment_path):
    preflight = bind(preflight_path)
    prepared = checked(preflight)
    deployment_ref = bind(deployment_path)
    deployment = checked(deployment_ref)
    require(prepared["schema"] == "wang_accuracy_dt_study_preparation_v1"
            and deployment["schema"] == "wang_accuracy_dt_private_deployment_v1"
            and deployment["preflight"] == preflight,
            "Use a sealed native deployment of this exact prepared study")
    task = deployment["task"]
    registration = prepared["registration"]
    registered = checked(registration)
    base = registered["tasks"][task]
    plan_pin = deployment["plan"]
    plan = checked(plan_pin)
    verify_compact_plan(plan, task)
    capsule = base["capsule"]
    require(bind(capsule["path"]) == capsule, "Frozen paired stimulus capsule changed")
    with ZipFile(capsule["path"]) as archive:
        original = json.loads(archive.read("paired_plan.json"))
    require(plan == compact_plan(original, task, base["split"], registration["sha256"]),
            "The compact plan does not preserve the sealed original sensory identity")
    target = checked(prepared["files"][task]["train_target"])
    scoring.checked_target(target, allow_uncalibrated=True)
    require(target["task"] == task and target["registration_sha256"] == registration["sha256"]
            and target["image_ids"] == image_ids_for_phase(plan, "train_full")
            and target["DT_offset_s"] is None,
            "Frozen behavioral target differs from the compact source-fold TRAIN")
    return deployment_ref, registration, registered, base, plan_pin, plan, target


def append_reviews(reviews, registration, task, base, plan_pin, plan):
    """Catalog only separate, verified runs; nominal failures remain negative findings."""
    catalog, incomplete = {}, []
    for review_path in reviews:
        review_pin = bind(review_path)
        report = checked(review_pin)
        require(report["schema"] == "wang_accuracy_dt_native_review_v1" and report["task"] == task
                and report["registration"] == registration and report["raw_human_outcomes_used"] is False,
                "Use independent native reviews from the registered task")
        for pin in report["banks"]:
            bank = checked(pin)
            params = circuit(bank["parameters"]).to_dict()
            seed_ids = bank["repeat_ids"]
            phase = bank["phase"]
            threshold = bank["threshold_hz"]
            logical = at_threshold(base["native_protocol"], threshold)
            identity = activity_identity(params, base["geometry"], logical, plan["phase_manifest_sha256"])
            require(bank["schema"] == search.BANK_SCHEMA and bank["task"] == task
                    and bank["registration"] == registration and seed_ids in (R1, R3, R10)
                    and phase in FIDELITY and threshold in search.THRESHOLDS
                    and bank["paired_plan"]["sha256"] == plan_pin["sha256"]
                    and bank["geometry_sha256"] == base["geometry"]["geometry_sha256"]
                    and bank["physical_trial_identity"] == identity
                    and bank["protocol_sha256"] == logical["protocol_sha256"]
                    and bank["image_ids"] == image_ids_for_phase(plan, phase),
                    "Native bank differs from its exact circuit, threshold, plan or scoped image stream")
            status = bank["status"]
            if status == "native_coverage_incomplete":
                incomplete.append(dict(bank=pin, phase=phase, repeats=seed_ids, physical_identity=identity))
                continue
            require(status in ("independently_verified_native_bank", "native_controls_ineligible")
                    and type(bank["native_controls_eligible"]) is bool
                    and (status == "independently_verified_native_bank") == bank["native_controls_eligible"]
                    and bool(bank["endpoints"]) == bank["native_controls_eligible"],
                    "A native measurement needs observed control eligibility and original endpoint evidence")
            key = (identity, len(seed_ids), FIDELITY[phase], threshold)
            if key in catalog:
                before = catalog[key][1]
                require(before["status"] == status and before["controls"] == bank["controls"]
                        and (not bank["endpoints"] or checked(before["endpoints"]) == checked(bank["endpoints"])),
                        "Duplicate measurements disagree at an identical physical stream")
                continue
            catalog[key] = pin, bank
    return catalog, incomplete


def derive_prefix(pin, bank, plan, phase, output):
    """Export an exact subset of a verified physical bank, with its parent receipt."""
    require(FIDELITY[phase] <= FIDELITY[bank["phase"]], "A screened bank cannot stand in for a larger stage")
    if phase == bank["phase"]:
        return pin
    image_ids = image_ids_for_phase(plan, phase)
    allowed = set(image_ids)
    subset = None
    if bank["native_controls_eligible"]:
        original = checked(bank["endpoints"])
        rows = [row for row in original if row["index"] in allowed]
        mapped = {(item["repeat"], item["index"]): (seed, item)
                  for seed, item in sequences(plan, phase, bank["repeat_ids"])}
        require(len(rows) == len(mapped) and {(row["repeat"], row["index"]) for row in rows} == set(mapped),
                "A verified source prefix has missing or duplicate paths")
        for row in rows:
            seed, item = mapped[(row["repeat"], row["index"])]
            require(row["native_seed"] == seed and row["slot"] == item["expected_slot"]
                    and all(row[k] == item[k] for k in ("source_id", "label", "noise_level")),
                    "A decoded prefix does not preserve the original physical slot or sensory image")
        output.parent.mkdir(parents=True, exist_ok=True)
        subset = save(output.with_suffix(".endpoints.json"), rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    return save(output, dict(bank, phase=phase, image_ids=image_ids, endpoints=subset,
                             evidence_kind="deterministic_prefix_of_independently_verified_bank",
                             derived_from=pin, new_native_runs=0,
                             coverage=[dict(repeat=rep, expected_batches=phase_batches(plan, phase),
                                            published_batches=phase_batches(plan, phase)
                                            if bank["native_controls_eligible"] else 0)
                                       for rep in bank["repeat_ids"]]))


def measurement_view(catalog, identity, repeat_count, fidelity, plan, output):
    """Collect positive/negative per-threshold views from the smallest covering native bank."""
    chosen = {}
    for (physical, reps, size, theta), (pin, bank) in catalog.items():
        if physical != identity or reps != repeat_count or size < fidelity:
            continue
        if theta not in chosen or chosen[theta][0] > size:
            chosen[theta] = size, pin, bank
    return [derive_prefix(pin, bank, plan, TRAIN_PHASES[fidelity],
                          output / identity / f"r{repeat_count}-{fidelity}-{theta:g}.json")
            for theta, (_, pin, bank) in sorted(chosen.items())]


def train_rows(registered, task, base):
    pooled = checked(registered["pooled_provenance"])
    require(bind(pooled["trials"]["path"]) == pooled["trials"], "Original behavioral source bytes changed")
    allowed = set(base["split"]["train_sources"])
    rows = [row for row in pooled_protocol.read_rows(pooled["trials"]["path"])
            if row["task"] == task and row["source_id"] in allowed]
    require(pooled_protocol.training_signature(rows) == base["training_signature"],
            "TRAIN outcomes differ from the pre-existing original source-fold lock")
    return rows


def native_key(parameters, base, plan):
    return activity_identity(parameters, base["geometry"], base["native_protocol"], plan["phase_manifest_sha256"])


def reference_noise(target, reference_pin):
    """Use the spread of independently measured reference repeats as a screening guide."""
    reference = checked(reference_pin)
    rows = checked(reference["endpoints"])
    view = search._stage_view(target)
    arms = [scoring.score_arm(view, [row for row in rows if row["repeat"] == repeat],
                              target["margins"], target["DT_offset_s"]) for repeat in R3]
    if any(arm["objective"] is None or arm["invalid_additive_DT_paths"] for arm in arms):
        return None
    costs = [dict(J=arm["objective"]["J"], **arm["metrics"]) for arm in arms]
    return {key: max(c[key] for c in costs) - min(c[key] for c in costs)
            for key in ("J", *scoring.CHOICE_GUARDS)}


def reference_has_DT(target, pins):
    for pin in pins:
        bank = checked(pin)
        if bank["threshold_hz"] == REFERENCE_THRESHOLD and bank["native_controls_eligible"]:
            return search._usable_arm(search._stage_view(target), checked(bank["endpoints"]), target) is not None
    return False

def baseline_qualifies(target, pins):
    view = search._stage_view(target)
    for pin in pins:
        bank = checked(pin)
        if bank["threshold_hz"] != REFERENCE_THRESHOLD or not bank["native_controls_eligible"]:
            continue
        arm = scoring.score_arm(view, checked(bank["endpoints"]), target["margins"], target["DT_offset_s"])
        control = scoring.score_no_image(view, target["margins"])
        if (arm["objective"] is not None and arm["invalid_additive_DT_paths"] == 0
                and all(arm["metrics"][metric] <= target["margins"][limit]
                        for metric, limit in scoring.ERROR_KEYS.items())
                and arm["objective"]["J"] < control["objective"]["J"]):
            return True
    return False


def failed_reference_diagnostics(catalog, identity, repeats):
    profiles = {}
    for (key, tier, size, threshold), (pin, bank) in sorted(catalog.items()):
        if key != identity or tier != repeats or size != 140:
            continue
        findings = []
        for row in bank["controls"]:
            background, preferred = row["gates"]
            failed = []
            if background["background_crossings"] > 1:
                failed.append("background_crosses_threshold")
            if not preferred["preferred"]["eligible"]:
                failed.append("insufficient_preferred_response")
            findings.append(dict(repeat=row["repeat"], failed=failed,
                                 background_crossings=background["background_crossings"],
                                 preferred=preferred["preferred"]))
        profiles[str(threshold)] = dict(bank=pin, eligible=bank["native_controls_eligible"], findings=findings)
    eligible = [float(threshold) for threshold, profile in profiles.items() if profile["eligible"]]
    nearby = min(eligible, key=lambda theta: (abs(theta-REFERENCE_THRESHOLD), theta)) if eligible else None
    return dict(threshold_profile=profiles, nearest_attested_eligible_alternative=nearby,
                proposed_operation="review_existing_paired_control_trajectories_before_any_new_reference_request",
                automatic_resubmission=False)


def confirmed_gain(record):
    selected = record["selected"]
    if selected is None or not selected["score"]["eligible_for_promotion"]:
        return None
    differences = selected["per_repeat_J_delta"]
    if len(differences) != len(R3) or any(delta is None for delta in differences):
        return None
    noise = pstdev(differences)
    gain = record["reference_J"] - selected["J"]
    if selected["paired_improvement_repeats"] < 2 or gain <= noise + scoring.TOLERANCE:
        return None
    return dict(J=selected["J"], gain_vs_reference=gain, paired_delta_spread=noise,
                physical_identity=record["physical_trial_identity"], threshold_hz=selected["threshold_hz"])


def pilot_screen(pilot_records):
    measured = sum(row["stage"] == 140 and row["actual_native_objective"] for row in pilot_records)
    if measured < 4:
        # Use the registered 100-image fallback without letting an unvalidated
        # prefix eliminate a circuit whose full TRAIN score is still unknown.
        return dict(first_stage=100, full_pilot_circuits=measured, full_followup_for_control_eligible_R1=True,
                    reason="too_few_measured_pilots_to_validate_40_image_screening")
    return dict(search.qualify_screen(pilot_records), full_followup_for_control_eligible_R1=False)


def stage_transition(record, *, noise=None, full_followup=False):
    if full_followup and record["stage"] == 100 and any(
        row["native_controls_eligible"] for row in record["threshold_results"]
    ):
        return "extend_same_repeat_to_140"
    return search.next_stage(record, noise=noise)


def proposal_execution(qualification):
    """Combine mandatory full TRAIN follow-up into a new proposal's first run."""
    objective = qualification["first_stage"]
    combine = objective == 100 and qualification["full_followup_for_control_eligible_R1"]
    return dict(objective_fidelity=objective, execution_fidelity=140 if combine else objective,
                execution_reason="control_eligible_R1_already_requires_full_TRAIN" if combine
                else "follow_registered_stage_policy")


def round_progress(previous, registration, task, base, plan, records, pending, noise):
    """Close only measured proposal rounds and compare repeat-stable progress with the incumbent."""
    existing = {(row["physical_trial_identity"], row["stage"], len(row["repeat_ids"])): row
                for row in records}
    r3 = [row for row in records if row["repeat_ids"] == R3]
    best = None
    reports = []
    consecutive = 0
    visited = set()
    for path in previous:
        pin = bind(path)
        decision = checked(pin)
        require(decision["schema"] == SCHEMA and decision["task"] == task
                and decision["registration"] == registration
                and decision["plan"]["sha256"] == base["plan_sha256"],
                "Previous scientific rounds must bind the exact task and stage plan")
        if decision["action"] != "measure_BoTorch_proposals":
            continue
        dispatch = decision["dispatch"]
        identities = [native_key(row["parameters"], base, plan) for row in dispatch["trials"]]
        require(decision["proposal"]["actual_costs_only"] and bool(identities)
                and len(set(identities)) == len(identities) and not set(identities) & visited,
                "Completed rounds must originate distinct optimizer suggestions")
        visited.update(identities)
        first = FIDELITY[dispatch["phase"]]
        finished = True
        for identity in identities:
            size = first
            while True:
                record = existing.get((identity, size, 1))
                if identity in pending or record is None:
                    finished = False
                    break
                status = stage_transition(record, noise=noise if size == 140 else None,
                                          full_followup=decision["proposal"].get("full_followup_for_control_eligible_R1", False))
                if status in ("extend_same_repeat_to_100", "extend_same_repeat_to_140"):
                    size = 100 if size == 40 else 140
                    continue
                if status == "extend_to_paired_R3" and (identity, 140, 3) not in existing:
                    finished = False
                break
        reports.append(dict(proposal=pin, complete=finished, trials=identities))
        if not finished:
            # In-flight candidates cannot buy unearned quiet rounds.
            continue
        gains = [gain for row in r3 if row["physical_trial_identity"] in identities
                 if (gain := confirmed_gain(row)) is not None]
        gains.sort(key=lambda entry: (entry["J"], entry["physical_identity"]))
        updated = next((row for row in gains if best is None or
                        row["J"] + row["paired_delta_spread"] + scoring.TOLERANCE < best["J"]), None)
        if updated is None:
            consecutive += 1
        else:
            best = updated
            consecutive = 0
        reports[-1].update(gain=updated, consecutive_complete_rounds_without_gain=consecutive)
    available = [row for row in records if row["stage"] == 140 and row["selected"] is not None]
    best_measured = min(
        available, key=lambda row: (not row["selected"]["score"]["eligible_for_promotion"],
                                    len(row["repeat_ids"]) == 1, row["selected"]["J"],
                                    row["physical_trial_identity"]), default=None)
    return dict(consecutive_complete_rounds_without_gain=consecutive, best_repeatable=best,
                best_measured=best_measured, best_measured_is_scientific_acceptance=False, rounds=reports)


def propose_with_reference(center, records, pending, target, reference_banks, *, count, seed):
    """Include the measured fixed-threshold reference in this fidelity's GP input."""
    reference = [pin for pin in reference_banks if checked(pin)["threshold_hz"] == REFERENCE_THRESHOLD]
    require(len(reference) == 1, "BO needs one exact fixed-threshold reference bank")
    measured = search.measure(target, reference, reference, reference_threshold_hz=REFERENCE_THRESHOLD)
    require(measured["parameters"] == center and measured["repeat_ids"] == R1
            and measured["actual_native_objective"],
            "BO reference feedback must be the measured R1 center at this TRAIN fidelity")
    proposal = search.propose(center, [*records, measured], pending, fidelity=target["fidelity"],
                              count=count, seed=seed)
    return measured, proposal


def advance(preflight, deployment, reviews, output, *, pending=(), count=2, past_decisions=()):
    """Produce one sealed local decision. It never submits a cloud request."""
    require(type(count) is int and count >= 1, "The proposal batch must be positive")
    dep_pin, registration, registered, base, plan_pin, plan, full = archive_study(preflight, deployment)
    task, center = full["task"], base["geometry"]["center"]
    base = dict(base, plan_sha256=plan_pin["sha256"])
    reviews = list(reviews)
    catalog, incomplete = append_reviews(reviews, registration, task, base, plan_pin, plan)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    center_key = native_key(center, base, plan)
    pending_keys = {native_key(parameters, base, plan) for parameters in pending}
    meta = dict(schema=SCHEMA, task=task, registration=registration, deployment=dep_pin, plan=plan_pin,
                review_pins=[bind(path) for path in reviews], pending=sorted(pending_keys), incomplete=incomplete,
                confidence_used_in_selection=False, held_outcomes_scored=False,
                remote_submissions=0, native_runs_added=0)

    def done(action, *, phase=None, trials=(), **detail):
        result = dict(meta, action=action, **detail)
        result["dispatch"] = dict(phase=phase, trials=list(trials)) if trials else None
        save(output / "next.json", result)
        return result

    reference = catalog.get((center_key, 1, 140, REFERENCE_THRESHOLD))
    if reference is None:
        if incomplete:
            return done("native_archive_incomplete")
        if center_key in pending_keys:
            return done("await_reference_R1")
        return done("measure_reference_R1", phase="train_full",
                    trials=[trial("center", center, R1)])
    gap_monitoring = []
    for previous_review in reviews:
        try:
            previous_review = Path(previous_review)
            gap_monitoring.append(summarize_review(bind(preflight), bind(previous_review),
                previous_review.parent / "train_native_confidence_signal.json"))
        except (OSError, ValueError, KeyError, TypeError) as error:
            gap_monitoring.append(dict(review=bind(previous_review), status="monitor_unavailable", reason=str(error)))
    meta["confidence_signal_monitoring"] = gap_monitoring

    if not reference[1]["native_controls_eligible"]:
        return done("review_failed_reference_native_controls", reference=reference[0],
                    observed_controls=reference[1]["controls"],
                    diagnosis=failed_reference_diagnostics(catalog, center_key, 1))
    reference_rows = checked(reference[1]["endpoints"])
    try:
        offset = scoring.calibrate_dt_aggregate(full, reference_rows)
    except ValueError as exc:
        return done("review_reference_DT_coverage", reference=reference[0], detail=str(exc))
    meta["DT_calibration"] = save(output / "DT_calibration.json",
        dict(schema="wang_accuracy_dt_fixed_train_reference_offset_v1", task=task, registration=registration,
             threshold_hz=REFERENCE_THRESHOLD, reference=reference[0], DT_offset_s=offset))
    human = train_rows(registered, task, base)
    targets = {}
    for value, phase in TRAIN_PHASES.items():
        target = search.make_stage_target(full, [row for _, row in sequences(plan, phase, R1)],
                                          human, dt_offset_s=offset)
        targets[value] = target
    meta["stage_targets"] = {str(n): save(output / f"target-{n}.json", target) for n, target in targets.items()}
    derived = output / "prefix_views"
    ref_views = {(n, r): measurement_view(catalog, center_key, r, n, plan, derived)
                 for n in TRAIN_PHASES for r in (1, 3)}
    ref_r3 = catalog.get((center_key, 3, 140, REFERENCE_THRESHOLD))
    if ref_r3 is not None and not ref_r3[1]["native_controls_eligible"]:
        return done("review_failed_reference_R3_controls", reference=ref_r3[0],
                    observed_controls=ref_r3[1]["controls"],
                    diagnosis=failed_reference_diagnostics(catalog, center_key, 3))
    if baseline_qualifies(targets[140], ref_views[140, 1]) and ref_r3 is None:
        if center_key in pending_keys:
            return done("await_reference_R3")
        return done("confirm_reference_on_TRAIN_R3", phase="train_full",
                    trials=[trial("center-r3", center, R3, (REFERENCE_THRESHOLD,))])

    records = []
    physical = {key[0] for key in catalog} - {center_key}
    for identity in sorted(physical):
        for n in TRAIN_PHASES:
            for repeats in (1, 3) if n == 140 else (1,):
                refs = ref_views[n, repeats]
                have = [bank for (key, tier, fidelity, _), (_, bank) in catalog.items()
                        if key == identity and tier == repeats and fidelity >= n]
                if refs and have and reference_has_DT(targets[n], refs):
                    views = measurement_view(catalog, identity, repeats, n, plan, derived)
                    records.append(search.measure(targets[n], refs, views))
    meta["measurements"] = save(output / "measurements.json", records)

    locked = [record for record in records if record["repeat_ids"] == R3
              and search.next_stage(record) == "lock_on_TRAIN_for_R10" and confirmed_gain(record) is not None]
    if locked or (ref_r3 is not None and baseline_qualifies(targets[140], ref_views[140, 3])):
        best = min(locked, key=lambda record: (record["selected"]["J"], record["physical_trial_identity"])) if locked else None
        chosen = best["parameters"] if best else center
        threshold = best["selected"]["threshold_hz"] if best else REFERENCE_THRESHOLD
        identity = native_key(chosen, base, plan)
        meta["train_lock"] = save(output / "train_lock.json", dict(task=task, registration=registration,
            plan=plan_pin, parameters=chosen, threshold_hz=threshold, physical_identity=identity,
            selection=best, reference=ref_r3[0], DT_offset_s=offset,
            confidence_used_in_selection=False, held_outcomes_used=False))
        required = [(center_key, center, REFERENCE_THRESHOLD), (identity, chosen, threshold)]
        if required[0] == required[1]:
            required.pop()
        available = [catalog.get((key, 10, 180, theta)) for key, _, theta in required]
        if all(bank is not None for bank in available):
            return done("verify_locked_R10_and_held", final_banks=[bank[0] for bank in available])
        requests = [trial(f"locked-r10-{i}", params, R10, (theta,))
                    for i, ((key, params, theta), bank) in enumerate(zip(required, available, strict=True))
                    if bank is None and key not in pending_keys]
        return done("measure_locked_R10" if requests else "await_locked_R10", phase="all", trials=requests)

    pilot = [(native_key(params, base, plan), params) for params in pilot_circuits(center)]
    answered = {record["physical_trial_identity"] for record in records
                if record["stage"] == 140 and record["repeat_ids"] == R1}
    missing = [(key, params) for key, params in pilot if key not in answered]
    if missing:
        actionable = [(key, params) for key, params in missing if key not in pending_keys]
        if incomplete:
            return done("complete_incomplete_archive_before_replanning")
        if actionable:
            return done("measure_screen_pilot_R1", phase="train_full",
                        trials=[trial("pilot-"+key[:12], params, R1) for key, params in actionable[:count]])
        return done("await_screen_pilot_R1")
    pilot_keys = {key for key, _ in pilot}
    pilot_records = [row for row in records
                     if row["physical_trial_identity"] in pilot_keys and row["repeat_ids"] == R1]
    qualification = pilot_screen(pilot_records)
    meta["screen_qualification"] = save(output / "screen_qualification.json", qualification)
    first = qualification["first_stage"]
    noise = None
    if ref_r3 is not None:
        noise = reference_noise(targets[140], ref_r3[0])

    by_size = {(row["physical_trial_identity"], row["stage"], len(row["repeat_ids"])): row for row in records}
    promotions = defaultdict(list)
    for row in records:
        if row["repeat_ids"] != R1:
            continue
        identity, stage = row["physical_trial_identity"], row["stage"]
        if identity in pending_keys or stage < first:
            continue
        status = stage_transition(row, noise=noise if stage == 140 else None,
                                  full_followup=qualification["full_followup_for_control_eligible_R1"])
        target = {"extend_same_repeat_to_100": (100, 1), "extend_same_repeat_to_140": (140, 1),
                  "extend_to_paired_R3": (140, 3)}.get(status)
        if target is None:
            continue
        n, repeat_count = target
        already = any(key[0] == identity and key[2] == repeat_count and key[1] >= n for key in by_size)
        measured = any(key[0] == identity and key[1] == repeat_count and key[2] >= n for key in catalog)
        if not already and not measured:
            promotions[target].append(row)
    if promotions:
        n, repeat_count = max(promotions, key=lambda pair: (pair[1], pair[0]))
        repeat_ids = list(range(repeat_count))
        eligible = sorted(promotions[n, repeat_count],
                          key=lambda row: row["selected"]["J"] if row["selected"] else float("inf"))
        requests = []
        if repeat_count == 3 and ref_r3 is None and center_key not in pending_keys:
            requests.append(trial("center-r3", center, R3, (REFERENCE_THRESHOLD,)))
        requests += [trial(f"expand-{repeat_count}-{row['physical_trial_identity'][:12]}",
                           row["parameters"], repeat_ids) for row in eligible[:count]]
        return done("promote_matched_native_measurements", phase=TRAIN_PHASES[n], trials=requests)
    if pending_keys:
        return done("await_measured_feedback", screen_fidelity=first)
    if incomplete:
        return done("complete_incomplete_archive_before_replanning", screen_fidelity=first)
    if ref_r3 is None:
        return done("measure_reference_R3_for_paired_repeat_guide", phase="train_full",
                    trials=[trial("center-r3", center, R3, (REFERENCE_THRESHOLD,))], screen_fidelity=first)
    progress = round_progress(past_decisions, registration, task, base, plan, records, pending_keys, noise)
    meta["science_rounds"] = save(output / "science_rounds.json", progress)
    if progress["consecutive_complete_rounds_without_gain"] >= 2:
        return done("recheck_fit_bottleneck_after_two_complete_rounds", screen_fidelity=first,
                    best_repeatable=progress["best_repeatable"], best_measured=progress["best_measured"],
                    scientific_fit_accepted=False)
    reference_feedback, proposal = propose_with_reference(
        center, records, pending, targets[first], ref_views[first, 1],
        count=count, seed=20261117 + len(physical))
    proposal["reference_measurement"] = save(output / "bo_reference_measurement.json", reference_feedback)
    proposal["full_followup_for_control_eligible_R1"] = qualification["full_followup_for_control_eligible_R1"]
    proposal.update(proposal_execution(qualification))
    requests = [trial(f"search-{first}-{native_key(params, base, plan)[:12]}", params, R1)
                for params in proposal["params"]]
    return done("measure_BoTorch_proposals", phase=TRAIN_PHASES[proposal["execution_fidelity"]],
                trials=requests, proposal=proposal)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", type=Path, required=True)
    parser.add_argument("--deployment", type=Path, required=True)
    parser.add_argument("--reviews", type=Path, nargs="*", default=())
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=2)
    parser.add_argument("--past-decisions", type=Path, nargs="*", default=())
    parser.add_argument("--pending", type=Path, help="Local JSON array of circuit parameters in flight")
    args = parser.parse_args()
    pending = checked(bind(args.pending)) if args.pending else ()
    result = advance(args.preflight, args.deployment, args.reviews, args.output, pending=pending, count=args.count,
                     past_decisions=args.past_decisions)
    print(json.dumps(dict(action=result["action"], task=result["task"], dispatch=result["dispatch"],
                          output=bind(args.output / "next.json")), allow_nan=False))


if __name__ == "__main__":
    main()
