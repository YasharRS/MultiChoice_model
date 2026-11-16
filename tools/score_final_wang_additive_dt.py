"""Score native Wang decisions with a fixed additive DT and the locked confidence observer."""

from argparse import ArgumentParser
import json
from pathlib import Path

from tools import score_final_wang_fixed_dt as fixed

import numpy as np

from behavioral.pilot.observation import make_native
from behavioral.research.pooled_observation import _native_group, _pool
from tools.compare_goal38_sensory_reporting import save_new
from tools.prepare_goal47_regional_rates import bind, checked, read, require


SCHEMA = "final_wang_additive_DT_locked_C_objective_v1"
DT_RULE = "human_DT_s = neural_latency_s + fixed_offset_s"


def native_latency(native):
    return np.array([native.rows[i]["L_s"] for i in native.valid_indices], dtype=float)


def fit_offset(native, human_dt):
    """Exact minimizer of absolute class/noise mean residuals for a unit slope."""
    group, weights, total = _native_group(native)
    reference = _pool(native_latency(native), group, weights, total)
    human_dt = np.asarray(human_dt, dtype=float)
    require(human_dt.shape == reference.shape and np.isfinite(reference).all() and np.isfinite(human_dt).all(),
            "Required reference class/noise DT cells are incomplete")
    residual = human_dt - reference
    offset = float(np.median(residual))
    require(np.isfinite(offset) and np.all(native_latency(native) + offset > 0),
            "Additive offset must yield finite positive DT for every unique reference decision")
    return dict(kind="fixed_unit_slope_additive", offset_s=offset, latency_coefficient=1.,
                reference_raw_L_s_cell_means=reference.tolist(), observed_human_DT_cell_means=human_dt.tolist(),
                reference_cell_residuals_s=residual.tolist(), reference_rows=len(native.rows),
                unique_reference_decisions=len(native.valid_indices), method="median of equally weighted cell residuals")


def register(fixed_registration, output):
    previous_ref, previous, pooled = fixed.open_lock(fixed_registration)
    humans = fixed.old.trials(pooled["trials"])
    specs = {}
    for task in fixed.old.TASKS:
        spec, ids, target, margins = fixed.pooled_spec(pooled, task, humans)
        reference = fixed.old.reference_rows(spec, ids, task, 1)
        native = make_native(list(reference.values()), target.k)
        former = previous["tasks"][task]
        require(former["archived_baseline"] == spec["archived_baseline"] and former["margins"] == margins,
                "Existing reference and confidence calibration must remain exact")
        specs[task] = dict(archived_baseline=spec["archived_baseline"], margins=margins,
                           confidence_calibration=former["calibration"]["C"],
                           DT=fit_offset(native, target.means["DT"]), observations=len(target.rows))
    return save_new(output, dict(
        schema=SCHEMA, status="registered_before_additive_candidate_scoring", scope=fixed.old.SCOPE,
        fixed_registration=previous_ref, pooled_registration=previous["pooled_registration"],
        source=bind(Path(__file__)), DT_rule=DT_RULE, tasks=specs, objective=previous["objective"],
        error_keys=previous["error_keys"], choice_guards=previous["choice_guards"],
        tolerance=previous["tolerance"], observer_refits_per_candidate=0, confidence_recalibrations=0,
        confidence_map_frozen=True, DT_offset_frozen=True, RT_used_to_calibrate=False, RT_in_objective=False,
        new_native_paths=0, new_remote_submissions=0, original_reporting_protocol_changed=False,
    ))


def open_lock(path):
    reference = bind(path)
    lock = read(checked(reference))
    checked(lock["source"])
    checked(lock["fixed_registration"])
    prior_ref, previous, pooled = fixed.open_lock(Path(lock["fixed_registration"]["path"]))
    require(lock["schema"] == SCHEMA and lock["status"] == "registered_before_additive_candidate_scoring"
            and prior_ref == lock["fixed_registration"] and lock["pooled_registration"] == previous["pooled_registration"]
            and lock["DT_rule"] == DT_RULE
            and all(lock[n] == previous[n] for n in ("objective", "error_keys", "choice_guards", "tolerance"))
            and not lock["RT_used_to_calibrate"] and not lock["RT_in_objective"] and lock["confidence_map_frozen"],
            "Separate approved additive DT and fixed confidence registration required")
    for task in fixed.old.TASKS:
        new, old = lock["tasks"][task], previous["tasks"][task]
        require(new["confidence_calibration"] == old["calibration"]["C"] and new["margins"] == old["margins"]
                and new["archived_baseline"] == old["archived_baseline"] and new["DT"]["latency_coefficient"] == 1.
                and np.isfinite(new["DT"]["offset_s"]), "Old confidence map or frozen offset/identity changed")
    return reference, lock, previous, pooled


def additive_means(native, previous, offset):
    """Replay old confidence exactly, replacing only DT with the fixed additive map."""
    projected = fixed.means(native, previous)
    group, weights, total = _native_group(native)
    dt = native_latency(native) + offset
    invalid = ~np.isfinite(dt) | (dt <= 0)
    valid = not np.any(invalid)
    projected["DT"] = _pool(dt, group, weights, total) if valid else np.full(len(total), np.nan)
    return projected, int(invalid.sum())


def native_arm(target, endpoints, previous, offset, margins):
    native = make_native(list(endpoints.values()), target.k)
    observed = {g: [0, 0] for g in target.groups}
    for row in native.rows:
        cell = observed[row["noise_level"], row["label"]]
        cell[0] += 1
        cell[1] += row["choice"] >= 0
    projected, invalid_dt = additive_means(native, previous, offset)
    report = fixed.arm(target, native.matrix, projected, margins, observed)
    return dict(report, native_paths=len(native.rows), native_unique_decisions=len(native.valid_indices),
                invalid_additive_DT_paths=invalid_dt)


def score(ref, lock, previous, pooled, task, repeats, *, bank=None, humans=None):
    spec, ids, target, margins = fixed.pooled_spec(pooled, task, humans)
    new = lock["tasks"][task]
    calibration = previous["tasks"][task]["calibration"]
    offset = new["DT"]["offset_s"]
    reference = fixed.old.reference_rows(spec, ids, task, repeats, bank.get("reference_endpoints") if bank else None)
    arms = {"reference": native_arm(target, reference, calibration, offset, margins),
            "no_image": fixed.no_image(target, margins)}
    settings = spec["archived_setting"]
    if bank is not None:
        require(bank["task"] == task and bank["status"] == "verified" and bank["repeats_per_image"] == repeats
                and bank["native_controls_eligible"] is True, "Exact verified native controls required")
        candidate = fixed.old.validate_native(fixed.old.rows(bank["endpoints"]), task, ids, spec["matched_conditions"], repeats)
        settings = next(iter(candidate.values()))["setting"]
        require(all(row["setting"] == settings for row in candidate.values()), "One recorded candidate setting required")
        fixed.old.pair(candidate, reference)
        arms["candidate"] = native_arm(target, candidate, calibration, offset, margins)
    base, primary = arms["reference"], arms.get("candidate", arms["reference"])
    a, b = primary["objective"], base["objective"]
    covered = a is not None and b is not None
    deltas = {name: primary["metrics"][name] - base["metrics"][name] for name in fixed.GUARDS}
    guards = {name: value <= fixed.old.TOL for name, value in deltas.items()}
    limits = {n: primary["metrics"][n] is not None and primary["metrics"][n] <= margins[m] + fixed.old.TOL
              for n, m in fixed.ERROR_KEYS.items()}
    gains = {name: bool(covered and v["objective"] is not None and a["J"] < v["objective"]["J"] - fixed.old.TOL)
             for name, v in arms.items() if name != "candidate"}
    eligible = covered and all(guards.values()) and all(gains.values())
    return dict(task=task, repeats=repeats, status="scored" if covered else "invalid_additive_DT_or_missing_endpoint",
                registration=ref, scope=fixed.old.SCOPE, J=a["J"] if covered else None,
                complete_coverage=True, actual_native_objective=covered, candidate_setting=settings, arms=arms,
                margins=margins, DT_offset_s=offset, guard_deltas=deltas, matched_reference_choice_guards=guards,
                endpoints_within_pooled_human_margins=limits, joint_better_than=gains,
                original_observations=len(target.rows), eligible_for_promotion=eligible,
                pooled_fit_accepted=bool(repeats == 10 and eligible and all(limits.values())),
                confidence_map_unchanged=True, observer_refits=0, RT_scored=False,
                independent_prediction_established=False, goal_complete=False)


def archive(registration, old_search_path, output):
    ref, lock, previous, pooled = open_lock(registration)
    history_ref = bind(old_search_path)
    history = read(checked(history_ref))
    require(history["schema"] == "final_wang_search_inputs_v1"
            and history["objective_registration"] == lock["fixed_registration"],
            "Use the prior fixed-DT R1 compatible archive manifest")
    humans = fixed.old.trials(pooled["trials"])
    output.mkdir(parents=False, exist_ok=False)
    tasks = {}
    for task, spec in history["tasks"].items():
        measured = []
        for index, entry in enumerate(spec["measurements"]):
            prior = read(checked(entry["score"]))
            require(entry["repeat_ids"] == [0] and prior["task"] == task and prior["complete_coverage"]
                    and prior["registration"] == lock["fixed_registration"],
                    "Original compatible R1 provenance differs")
            bank_ref = prior.get("bank")
            bank = read(checked(bank_ref)) if bank_ref else None
            report = score(ref, lock, previous, pooled, task, 1, bank=bank, humans=humans)
            if bank_ref:
                report["bank"] = bank_ref
            else:
                report["reference"] = lock["tasks"][task]["archived_baseline"]
            record = save_new(output / f"{task}_{index:02d}.json", dict(report, archived_prior_score=entry["score"]))
            if report["actual_native_objective"]:
                measured.append(dict(parameters=entry["parameters"], repeat_ids=[0], score=record))
        require(bool(measured), "Exact archived R1 incumbent must give positive DT")
        tasks[task] = dict(spec, measurements=measured)
    return save_new(output / "search_inputs.json", dict(schema=history["schema"], objective_registration=ref,
        tasks=tasks, archive_history=history_ref, prior_objective_costs_reused=False, new_neural_paths=0,
        new_observer_fits=0, confidence_map_unchanged=True))


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("register", "baseline", "score", "archive"):
        action = commands.add_parser(command)
        action.add_argument("--output", type=Path, required=True)
        action.add_argument("--fixed-registration" if command == "register" else "--registration",
                            type=Path, required=True)
        if command == "baseline":
            action.add_argument("--task", choices=tuple(fixed.old.TASKS), required=True)
            action.add_argument("--repeats", type=int, choices=(1, 3, 10), required=True)
        elif command == "score":
            action.add_argument("--bank", type=Path, required=True)
        elif command == "archive":
            action.add_argument("--old-search", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "register":
        out = register(args.fixed_registration, args.output)
    elif args.command == "archive":
        out = archive(args.registration, args.old_search, args.output)
    else:
        refs = open_lock(args.registration)
        if args.command == "score":
            bank = read(args.bank)
            report = score(*refs, bank["task"], bank["repeats_per_image"], bank=bank)
            report["bank"] = bind(args.bank)
        else:
            report = score(*refs, args.task, args.repeats)
        out = save_new(args.output, report)
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
