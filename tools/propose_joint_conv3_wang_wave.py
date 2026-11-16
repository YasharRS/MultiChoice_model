"""Propose a local joint-fit wave from verified five-endpoint Wang measurements."""

from argparse import ArgumentParser
import hashlib
import json
import math
from pathlib import Path

from tools.kaggle_parallel_vision import now, state_lock, write_json
from tools.protected_kinetic_api import bind, read


EXECUTION = "parallel_conv3_wang_joint_fit_v1"
PREPARATION = "joint_conv3_wang_native_preparation_v1"
SCORE = "joint_conv3_wang_behavioral_score_v1"
BANK = "joint_conv3_wang_native_bank_v1"
SCHEMA = "joint_conv3_wang_wave_proposal_v1"
TASKS = ("3class", "4class")
VARIANTS = ("competition", "kinetics", "drive")
METRICS = ("choice_jsd", "accuracy_mae", "DT_mean_mae_s", "RT_mean_mae_s", "C_mean_mae")
DELIVERY_MODES = {None: "weighted_Conv3_rate_Poisson", "events": "binned_Conv3_weighted_AMPA",
                  "routed_rate": "rate_matched_per_target_Poisson"}
MEASURED = "measured_joint_objectives"
INCOMPLETE = "measured_incomplete_continuous_conditions"
NOMINAL = "nominal_control_ineligible"
PENDING = "pending"
FRACTION_STEP = .20
MIN_FRACTION = .15
GAIN_STEP = .10
MIN_GAIN, MAX_GAIN = .8, 1.2
TOL = 1e-12


def require(condition, explanation):
    if not condition:
        raise ValueError(explanation)


def checked(reference):
    require(isinstance(reference, dict) and bind(reference["path"]) == reference,
            "Registered input hash differs")
    return read(reference["path"])


def stable_digest(value):
    text = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def coordinates(point):
    return point["variant"], round(float(point["direct_fraction"]), 5), round(float(point["direct_gain"]), 5)


def observation_identity(point):
    return tuple(point[name] for name in (
        "observer_identity", "reference_response_identity", "shared_baseline",
    )) + (stable_digest(point["normalization"]),)


def prepared_point(registration):
    preparation = checked(registration["preparation"])
    manifest = checked(registration["manifest"])
    job, = manifest["jobs"]
    require(preparation["schema"] == PREPARATION and preparation["phase"] == "screen"
            and preparation["jobs_manifest"] == registration["manifest"]
            and preparation["task"] == registration["task"] in TASKS
            and job["job"] == registration["job"] and job["tasks"] == [preparation["task"]]
            and preparation["variant"] in VARIANTS, "Incompatible joint screen registration")
    receipt = checked(preparation["rate_package"])
    require(receipt["schema"] == "joint_conv3_connector_v1" and receipt["status"] == "connector_inputs_verified"
            and receipt["panel"] == preparation["panel"] and receipt["task"] == preparation["task"],
            "Connector does not bind the registered panel or task")
    variant = preparation["variant"]
    coordinate = coordinates(dict(variant=variant,
                                  direct_fraction=preparation.get("direct_fraction", 1.),
                                  direct_gain=preparation.get("direct_gain", 1.)))
    require(all(math.isfinite(x) for x in coordinate[1:]) and 0 < coordinate[1] <= 1. and coordinate[2] > 0.,
            "Invalid physical connector coordinate")
    registered_delivery = preparation.get("binned_delivery")
    require(registered_delivery == job.get("binned_delivery") and registered_delivery in DELIVERY_MODES,
            "Preparation and native job delivery modes differ")
    delivery = DELIVERY_MODES[registered_delivery]
    require(preparation.get("stimulus_delivery", delivery) == job.get("stimulus_delivery", delivery) == delivery,
            "Unexpected native delivery identity")
    cable = dict(task=preparation["task"], panel=preparation["panel"],
                 backend=job["native_execution"],
                 circuit_variant=job["circuit_variant"], readout=job["decision_readout"],
                 delivery=delivery)
    candidate, = job["native_plan"]["candidates"]
    return preparation, job, dict(task=preparation["task"], preparation=registration["preparation"],
                                 controller=registration["controller"], job=registration["job"],
                                 variant=coordinate[0], direct_fraction=coordinate[1], direct_gain=coordinate[2],
                                 connector=preparation["rate_package"], delivery=cable["delivery"],
                                 intrinsic_parameters_sha256=stable_digest(candidate["circuit"]),
                                 comparable_family=stable_digest(cable), scope=cable)


def observed_constraint_margins(score):
    """Signed science controls; <=0 means nonworse, strictly lower for focal errors."""
    choice = score["native_choice"]
    values = {"nominal_controls": -1.}
    before, after = (choice["metrics"][name] for name in ("reference", "candidate"))
    for field in ("max_response_bias", "tie_fraction", "timeout_fraction"):
        values[field] = float(after[field] - (before[field] + TOL))
    for field in ("easy_accuracy_mae", "highest_noise_accuracy_mae"):
        gate = field.replace("_mae", "_error")
        if gate in score["guards"]:
            record = choice[field]
            values[gate] = float(record["candidate"] - (record["reference"] + TOL))
    pairs = choice["focal"] if isinstance(choice["focal"], list) else [choice["focal"]]
    require(bool(pairs), "Focal error controls require actual response measurements")
    focal_margin = float(max(r["candidate_error"] - (r["reference_error"] - TOL) for r in pairs))
    values["focal_directions"] = focal_margin if focal_margin != 0. else TOL
    require(all(math.isfinite(v) and (v <= 0.) == score["guards"][name]
                for name, v in values.items()), "Native constraint observations disagree with scientific guards")
    return values


def measurement(preparation, job, point, terminal):
    score_ref = terminal.get("score")
    if not score_ref:
        stage = terminal.get("stage")
        result = dict(point, stage=stage, score=None)
        result["state"] = stage if stage in {"remote_failed_preserved", "requires_review"} else PENDING
        return result

    score = checked(score_ref)
    bank = checked(score["bank"])
    require(score["schema"] == SCORE and score["task"] == point["task"] and score["phase"] == "screen"
            and score["held_outcomes_read"] is False and score["panel"] == preparation["panel"]
            and bank["schema"] == BANK and bank["preparation"] == point["preparation"]
            and bank["variant"] == point["variant"] and bank["rate_package"] == preparation["rate_package"]
            and bank["panel"] == preparation["panel"]
            and bank["stimulus_delivery"] == point["delivery"]
            and bank["changed_Wang_parameters"] == job["changed_parameters"]
            and coordinates(bank) == coordinates(point), "Score bank scientific identity changed")
    state = score["status"]
    require(state in (MEASURED, INCOMPLETE, NOMINAL, "technical_result_unscored"),
            "Unknown native score status")
    raw = score["optimization_objectives"]
    require(set(raw) == set(METRICS), "All five objective fields are required")
    result = dict(point, state=state, stage=terminal.get("stage"), score=score_ref,
                  bank=score["bank"], scientific_status=bank.get("scientific_status"),
                  changed_Wang_parameters=bank["changed_Wang_parameters"],
                  measured_guard_failures=[], screen_noise_variance=None)

    if state == NOMINAL:
        require(bank["status"] == "verified" and bank["readout_eligible"] is False
                and all(value is None for value in raw.values()), "A verified nominal failure cannot have objectives")
        result["measured_guard_failures"] = ["nominal_controls"]
        result["constraint_margins"] = {"nominal_controls": 1.}
    elif state in (MEASURED, INCOMPLETE):
        require(bank["status"] == "verified" and bank["readout_eligible"] is True
                and score["actual_repeats_per_image"] == bank["native_repetitions_per_image"] == 1
                and score["native_data_paths"] == bank["native_data_paths"] == preparation["native_paths_planned"],
                "Objective did not come from the expected native R1 screen")
        guards = score["guards"]
        require(guards.get("nominal_controls") is True and all(type(value) is bool for value in guards.values()),
                "A measured score requires explicit nominal and scientific guards")
        guard_failures = [name for name, ok in guards.items() if not ok
                          and name not in ("all_five_improved", "all_observed_means_predicted")]
        result.update(measured_guard_failures=guard_failures, guards=guards,
                      constraint_margins=observed_constraint_margins(score))
        if state == MEASURED:
            gains = score["normalized_gain"]
            require(set(gains) == set(METRICS)
                    and all(math.isfinite(raw[key]) and raw[key] >= 0. and math.isfinite(gains[key]) for key in METRICS),
                    "Nonfinite or missing objective measurements")
            minimum = min(gains.values())
            verified_pass = minimum > TOL and not guard_failures
            require(abs(minimum - score["min_normalized_gain"]) <= TOL
                    and verified_pass == score["passes_all_five_with_guards"],
                    "Maximin ranking or feasibility is inconsistent with measured endpoints")
            result.update(objectives=raw, normalized_gains=gains, minimum_normalized_gain=minimum,
                          maximum_normalized_regret=max(-x for x in gains.values()),
                          all_five_and_guards=verified_pass,
                          normalization=score["original_human_margins"],
                          endpoint_sem_status="R1_variance_not_identified",
                          observer_identity=stable_digest(score["shared_observer"]),
                          reference_response_identity=score["reference_endpoint"]["sha256"],
                          shared_baseline=stable_digest({key: score["objectives_human_human_scaled"][key]["reference"]
                                                         for key in METRICS}),
                          paired_uncertainty=score.get("paired_uncertainty"))
        else:
            require(all(value is None for value in raw.values()),
                    "Incomplete continuous conditions cannot enter optimization")
    return result


def read_waves(paths):
    inputs, observations = [], {}
    for path in paths:
        ref = bind(path)
        execution = checked(ref)
        require(execution["schema"] == EXECUTION, "Expected a registered joint execution record")
        inputs.append(ref)
        for wave in execution["waves"]:
            results = {row["job"]: row for row in wave.get("results", [])}
            for registration in wave["jobs"]:
                preparation, job, point = prepared_point(registration)
                terminal = results.get(registration["job"])
                if terminal is None:
                    journal = Path(point["controller"])
                    terminal = read(journal) if journal.is_file() else {}
                    require(not terminal or terminal["preparation"] == point["preparation"],
                            "Live controller belongs to another preparation")
                observation = measurement(preparation, job, point, terminal)
                identity = point["preparation"]["sha256"]
                if identity in observations:
                    require(observations[identity] == observation, "Conflicting duplicate execution receipt")
                observations[identity] = observation
    return inputs, list(observations.values())


def dominates(left, right):
    a, b = left["objectives"], right["objectives"]
    return (all(a[m] <= b[m] + TOL for m in METRICS)
            and any(a[m] < b[m] - TOL for m in METRICS))


def pareto_front(points):
    return [point for point in points if not any(dominates(other, point) for other in points)]


def ranking(point):
    """Prefer guard-feasible points, then the weakest improvement across endpoints."""
    return (len(point["measured_guard_failures"]), -point["minimum_normalized_gain"],
            -sum(value > TOL for value in point["normalized_gains"].values()),
            point["variant"], point["direct_fraction"], point["direct_gain"], point["connector"]["sha256"], point["job"])


def neighbours(anchor, viable_variants):
    variant, fraction, gain = coordinates(anchor)
    for step in (1, 2):
        delta = step * FRACTION_STEP
        yield (variant, max(MIN_FRACTION, fraction - delta), gain), "compare less direct input with the same circuit and gain"
        yield (variant, min(1., fraction + delta), gain), "compare more direct input with the same circuit and gain"
        if step == 1:
            for other in viable_variants:
                if other != variant:
                    yield (other, fraction, gain), "compare circuit families under the identical connector, fraction and gain"
            yield (variant, fraction, max(MIN_GAIN, gain - GAIN_STEP)), "reduce direct gain with fixed connector fraction and circuit"
            yield (variant, fraction, min(MAX_GAIN, gain + GAIN_STEP)), "increase direct gain with fixed connector fraction and circuit"


def propose_family(rows, capacity, *, bayesian=False):
    if any(row["state"] == PENDING for row in rows):
        return dict(status="waiting_for_compatible_results", proposals=[], confirmation=None)
    measured = [row for row in rows if row["state"] == MEASURED]
    if not measured:
        return dict(status="no_complete_five_endpoint_candidate", proposals=[], confirmation=None)
    identities = {observation_identity(row) for row in measured}
    require(len(identities) == 1, "Measured objectives use different reference trajectories, calibration or scales")
    viable = [name for name in VARIANTS if any(row["variant"] == name for row in measured)]
    frontier = sorted(pareto_front(measured), key=ranking)
    feasible_pool = [row for row in measured if not row["measured_guard_failures"]]
    anchor = min(feasible_pool or frontier, key=ranking)
    promotable = [row for row in feasible_pool if row["all_five_and_guards"]]
    confirmation = None
    if promotable:
        leader = min(promotable, key=ranking)
        confirmation = dict(preparation=leader["preparation"], score=leader["score"], job=leader["job"],
                            actual_repeats_required=3,
                            status="screen_nomination_only_independent_R3_required")
        return dict(status="candidate_nominated_for_confirmation", proposals=[], confirmation=confirmation,
                    pareto_scores=[row["score"] for row in frontier])
    bayesian_review = None
    common = dict(pareto_scores=[row["score"] for row in frontier], anchor=anchor["score"], confirmation=None)
    if bayesian:
        from tools.joint_conv3_wang_bayesian import suggest

        bayesian_review = suggest(rows, anchor, capacity)
        if bayesian_review["choices"]:
            candidates = [
                dict(task=anchor["task"], variant=anchor["variant"], direct_fraction=fraction, direct_gain=gain,
                     connector=anchor["connector"], delivery=anchor["delivery"], anchor=anchor["score"],
                     rationale="constrained multi-objective acquisition within matched observed input support",
                     measured_objectives=None, preflight_required=True)
                for fraction, gain in bayesian_review["choices"]
            ]
            return dict(status="new_constrained_bayesian_points", proposals=candidates,
                        bayesian_review=bayesian_review, **common)
    # With no local contrast yet, the cheapest identifiable moves hold the other coordinates fixed.
    used = {coordinates(row) for row in rows if row["connector"] == anchor["connector"]}
    selected = []
    for option, reason in neighbours(anchor, viable):
        option = coordinates(dict(variant=option[0], direct_fraction=option[1], direct_gain=option[2]))
        if option in used:
            continue
        used.add(option)
        variant, amount, gain = option
        selected.append(dict(task=anchor["task"], variant=variant, direct_fraction=amount, direct_gain=gain,
                             connector=anchor["connector"], delivery=anchor["delivery"], anchor=anchor["score"],
                             rationale=reason, measured_objectives=None, preflight_required=True))
        if len(selected) == capacity:
            break
    # A bridge comparison holds the winning circuit and both continuous coordinates fixed.
    used_connectors = {row["connector"]["sha256"] for row in rows
                       if coordinates(row) == coordinates(anchor)}
    for row in frontier:
        other = row["connector"]
        if other["sha256"] in used_connectors:
            continue
        match = dict(task=anchor["task"], variant=anchor["variant"], direct_fraction=anchor["direct_fraction"],
                     direct_gain=anchor["direct_gain"], connector=other, delivery=anchor["delivery"],
                     anchor=anchor["score"], rationale="compare connector representations under an identical circuit, fraction and gain",
                     measured_objectives=None, preflight_required=True)
        selected = [match, *selected][:capacity]
        break
    if bayesian:
        common["bayesian_review"] = bayesian_review
    return dict(status="new_bounded_local_points" if selected else "local_candidates_exhausted",
                proposals=selected, **common)


def propose(rows, capacity, *, bayesian=False):
    require(type(capacity) is int and 1 <= capacity <= 3, "Use one to three proposed points per task")
    tasks = {}
    for task in TASKS:
        task_rows = [point for point in rows if point["task"] == task]
        families = []
        for name in sorted({point["comparable_family"] for point in task_rows}):
            group = [point for point in task_rows if point["comparable_family"] == name]
            families.append(dict(family=name, scope=group[0]["scope"], measurements=group,
                                 **propose_family(group, capacity, bayesian=bayesian)))
        # A remote delivery/backend change needs its own matched reference measurements.
        actionable = [group for group in families if group["proposals"] or group["confirmation"]]
        if len(actionable) == 1:
            state = actionable[0]["status"]
            candidates, offer = actionable[0]["proposals"], actionable[0]["confirmation"]
        else:
            candidates, offer = [], None
            state = ("choose_comparable_family_first" if len(actionable) > 1 else
                     "waiting_for_compatible_results" if any(group["status"] == "waiting_for_compatible_results"
                                                              for group in families) else
                     "no_complete_five_endpoint_candidate" if families else "no_registered_observations")
        tasks[task] = dict(status=state, families=families, proposals=candidates, confirmation=offer)
    return tasks


def run(executions, output, capacity, *, bayesian=False):
    output = output.resolve()
    sources, rows = read_waves(executions)
    tasks = propose(rows, capacity, bayesian=bayesian)
    pending = any(group["status"] == "waiting_for_compatible_results" for group in tasks.values())
    proposed = sum(len(group["proposals"]) for group in tasks.values())
    confirm = sum(group["confirmation"] is not None for group in tasks.values())
    result = dict(schema=SCHEMA, status=("next_measurements_proposed" if proposed or confirm else
                                        "observation_pending" if pending else "no_candidate_nominated"),
                  source=bind(Path(__file__)), executions=sources, tasks=tasks,
                  optimizer=("matched five-endpoint Pareto screen; constrained qLogNEHVI where supported"
                             if bayesian else "matched five-endpoint Pareto screen and bounded local compass search"),
                  rationale=("Bayesian acquisition only inside an identified same-connector design using actual outcomes"
                             if bayesian else "Sparse and initially confounded measurements do not identify a response surface"),
                  submitted_jobs=0, held_outcomes_read=False, joint_fit_accepted=False, recorded_at=now())
    output.parent.mkdir(parents=True, exist_ok=True)
    with state_lock(output):
        require(not output.exists(), "Preserve earlier proposals")
        write_json(output, result)
    return bind(output)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("executions", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-task", type=int, default=3)
    parser.add_argument("--bayesian", action="store_true",
                        help="Use pinned BoTorch once within-connector fraction/gain support is sufficient")
    args = parser.parse_args()
    print(json.dumps(run(args.executions, args.output, args.per_task, bayesian=args.bayesian)))


if __name__ == "__main__":
    main()

