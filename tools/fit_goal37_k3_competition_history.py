"""Score one frozen K3 causal readout with matched original ownTRAIN observers."""

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import time

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

from behavioral.pilot.observation import make_native
from behavioral.research.goal32_native_objective import calibrate_and_verify
from behavioral.research.mean_confidence_transfer import means as confidence_means
from behavioral.research.pooled_observation import predict_means
from behavioral.research.population_gain_fit import GUARDS, metrics
from behavioral.research.recurrence_interaction_objective import load_anchor
from tools.kaggle_parallel_vision import state_lock, write_json
from tools.protected_kinetic_api import bind, read
from tools.summarize_pooled_human_fit import learn_noimage, predict_noimage
from tools.transfer_goal37_recurrence import frozen_arm, held_report, held_target


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent / "work" / "pooled_human_fit_20261111_v37"
RESEARCH = ROOT / "research"
SEAL = RESEARCH / "GOAL37_K3_COMPETITION_HISTORY_REVIEW_20261111.json"
ANCHOR = RESEARCH / "GOAL37_RECURRENCE_INTERACTION_20261111_02.json"
NOIMAGE = ROOT.parent / "work" / "pooled_human_fit_20261105_v34" / "incumbent_strength_fit_01" / "candidate" / "fullTRAIN" / "noimage_TRAIN.json"
SCHEMA = "goal37_k3_competition_history_observer_registration_v1"
TOL = 1e-12


def require(test, message):
    if not test:
        raise ValueError(message)


def checked(binding):
    path = Path(binding["path"]).resolve(strict=True)
    require(bind(path) == binding, "Immutable input changed: " + path.name)
    return path


def work_path(path):
    path = path.resolve()
    require(path.is_relative_to(WORK.resolve()) and path.parent.is_dir(), "Use a fresh Goal37 work path")
    return path


def extraction(path, seal):
    data = read(path)
    require(data["status"] == "verified_ownTRAIN_endpoints" and data["seal"] == seal
            and data["native_paths"] == 420 and not data["held_human_outcomes_read"],
            "Only the verified frozen source_0 ownTRAIN extraction may be scored")
    checked(data["original_full_endpoints"])
    for arm in ("reference_endpoints", "candidate_endpoints"):
        checked(data[arm])
    return data


def register(extracted, output):
    seal = bind(SEAL)
    data = extraction(extracted, seal)
    prior = read(SEAL)
    require(all(prior["choice_guards"].values()) and prior["nominal_controls_eligible"]
            and not prior["held_human_outcomes_read"], "Independently eligible choice and nominal controls required")
    paths = ("tools/fit_goal37_k3_competition_history.py", "tools/transfer_goal37_recurrence.py",
             "tools/summarize_pooled_human_fit.py", "behavioral/research/goal32_native_objective.py",
             "tools/review_nmda_charge_observers.py", "behavioral/research/nmda_charge_reporting.py")
    registration = dict(schema=SCHEMA, status="registered_before_observer_fit",
                        recorded_at=datetime.now(timezone.utc).isoformat(),
                        candidate_readout=seal, endpoints_extraction=bind(extracted),
                        reference_registration=bind(ANCHOR), prior_costs=seal,
                        noimage_mapping=bind(NOIMAGE),
                        source_bindings=[bind(ROOT / name) for name in paths],
                        source_0_ownTRAIN_paths=420, source_0_ownTRAIN_observations=8400,
                        reference_endpoints=data["reference_endpoints"],
                        candidate_endpoints=data["candidate_endpoints"],
                        primary_confidence="M1", secondary_confidence="M0",
                        selection="Independently valid original M1/time calibration and all original choice guards "
                                  "with strictly lower original joint J than the exact same-path reference. "
                                  "Report all original margins and the matched noise-only comparator separately.",
                        no_held_scoring=True, native_runs=0, best_promotion=False)
    output = work_path(output)
    with state_lock(output):
        require(not output.exists(), "Preserve the first prospective observer registration")
        write_json(output, registration)
    return registration


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    by_index = {row["index"]: row for row in rows}
    require(len(rows) == len(by_index) == 420, "One saved R0 per original ownTRAIN stimulus required")
    return by_index


def matched_candidate(reg, anchor, extracted):
    data = anchor["data"]
    old = read_rows(checked(reg["reference_endpoints"]))
    new = read_rows(checked(reg["candidate_endpoints"]))
    require(data["endpoint"] == extracted["original_full_endpoints"]
            and set(old) == set(new) == {row["index"] for row in data["rows"]},
            "The extracted rows are not the protected anchor paths")
    mutable = {"choice", "tie", "timeout", "L_s", "gap_hz", "readout_rule", "base_readout_rule", "readout_variant"}
    result = []
    for row in data["rows"]:
        index = row["index"]
        require(old[index] == row and row["repeat"] == 0 and row["source_id"] in data["fold"]["train_ids"],
                "A reference endpoint or original TRAIN source changed")
        candidate = new[index]
        require({k: v for k, v in row.items() if k not in mutable} ==
                {k: v for k, v in candidate.items() if k not in mutable}
                and candidate["readout_rule"] != row["readout_rule"],
                "The change must be confined to readout and its provenance")
        result.append(candidate)
    return result


def prediction(rows, arm, target):
    native = make_native(rows, 3)
    timing = read(checked(arm["time"]))
    confidence = read(checked(arm["confidence"]))
    require(native.groups == target["groups"] and timing["status"] == confidence["status"] == "converged"
            and confidence["family"] == "M1", "Converged original M1/time and all original strata are required")
    means = predict_means(native, timing["theta"], timing["confidence"])
    means["C"] = confidence_means(native, confidence)
    return dict(matrix=native.matrix, means=means)


def fit(registration_path, output):
    reg = read(registration_path)
    require(reg["schema"] == SCHEMA and reg["status"] == "registered_before_observer_fit"
            and reg["primary_confidence"] == "M1" and reg["no_held_scoring"] is True,
            "Prospective original matched observer scope required")
    for binding in (*reg["source_bindings"], reg["prior_costs"]):
        checked(binding)
    seal = read(checked(reg["candidate_readout"]))
    extracted = extraction(checked(reg["endpoints_extraction"]), reg["candidate_readout"])
    require(all(reg[name] == extracted[name] for name in ("reference_endpoints", "candidate_endpoints")),
            "Registered endpoint bindings changed")
    output = work_path(output)
    with state_lock(output):
        require(not output.exists(), "Preserve every completed or interrupted fitting attempt")
        output.mkdir()
        start = time.process_time()
        begin = time.monotonic()
        result = dict(schema="goal37_k3_competition_history_TRAIN_observer_v1", status="started",
                      registration=bind(registration_path), prior_costs=reg["prior_costs"],
                      held_human_outcomes_read=False, native_runs=0, incumbent_promoted=False,
                      human_fit_accepted=False, goal_complete=False, observers_started=False)
        write_json(output / "run.json", result)

        def progress(value):
            write_json(output / "progress.json", value)
            print("K3_HISTORY_OBSERVER " + json.dumps(value), flush=True)

        try:
            anchor = load_anchor(checked(reg["reference_registration"]), "3class")
            data, policy = anchor["data"], anchor["reg"]
            fold, train = data["fold"], data["train"]
            rows = matched_candidate(reg, anchor, extracted)
            require(len(train) == reg["source_0_ownTRAIN_observations"] == 8400
                    and len(rows) == reg["source_0_ownTRAIN_paths"] == 420
                    and fold["human_human_margins"] == seal["original_margins"],
                    "Original source_0 TRAIN support or margin changed")
            choice = metrics(data["target"].matrix, make_native(rows, 3).matrix, 3)
            baseline = data["models"]["candidate"]
            for name in GUARDS:
                require(abs(choice[name] - seal["choice_metrics"]["candidate"][name]) <= TOL
                        and abs(baseline[name] - seal["choice_metrics"]["reference"][name]) <= TOL
                        and choice[name] <= baseline[name] + TOL,
                        "Paired TRAIN choice guard differs: " + name)
            noimage_mapping = read(checked(reg["noimage_mapping"]))
            require(noimage_mapping == learn_noimage(train, 3), "Original noise-only control differs")
            target = held_target(train, 3, fold)
            noimage = held_report(target, predict_noimage(noimage_mapping, [noise for noise, _ in target["groups"]]),
                                  fold, 3)
            ref = frozen_arm("3class", reg["reference_endpoints"], anchor["measurement"]["candidate_calibration"],
                             anchor["calibration"])
            frozen_reference = held_report(target, prediction(data["rows"], ref, target), fold, 3)
            require(frozen_reference["status"] == "valid_complete_means"
                    and abs(frozen_reference["J"] - anchor["measurement"]["objective"]) <= TOL,
                    "Original fixed observer did not reproduce its recorded objective")
            frozen_candidate = held_report(target, prediction(rows, ref, target), fold, 3)
            result.update(observers_started=True, ownTRAIN_observations=len(train), native_paths_per_arm=len(rows),
                          original_train_signature=fold["train_signature"], reference=anchor["calibration"],
                          reference_frozen_reports=ref, candidate_with_reference_observer=frozen_candidate,
                          reference_objective=anchor["measurement"]["objective"],
                          original_margins=fold["human_human_margins"],
                          choice=dict(reference=baseline, candidate=choice), noimage=noimage,
                          noimage_mapping=noimage_mapping, native_controls_eligible=True)
            write_json(output / "run.json", result)
            fitted = calibrate_and_verify(train, rows, "3class", fold, output / "candidate", policy, progress)
            objective = fitted["objective"]["total"]
            require(math.isfinite(objective) and fitted["objective"]["status"] == "valid_complete_means"
                    and fitted["primary_confidence"] == reg["primary_confidence"],
                    "Invalid candidate observer calibration cannot produce a score")
            qualifies = objective < anchor["measurement"]["objective"]
            result.update(status="verified_ownTRAIN_matched_observer",
                          candidate=fitted, candidate_objective=objective,
                          candidate_minus_reference_J=objective - anchor["measurement"]["objective"],
                          eligible_for_conditional_held_lock=qualifies)
        except Exception as error:
            result.update(status="invalid_attempt_preserved", error_type=type(error).__name__, error=str(error))
        result.update(actual_process_seconds=time.process_time()-start, wall_seconds=time.monotonic()-begin,
                      completed_at=datetime.now(timezone.utc).isoformat())
        write_json(output / "run.json", result)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    subs = cli.add_subparsers(dest="action", required=True)
    before = subs.add_parser("register")
    before.add_argument("--extraction", required=True, type=Path)
    after = subs.add_parser("fit")
    after.add_argument("--registration", required=True, type=Path)
    for parser in (before, after):
        parser.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    if args.action == "register":
        result = register(args.extraction, args.output)
    else:
        result = fit(args.registration, args.output)
    print(json.dumps({key: result.get(key) for key in ("status", "candidate_objective",
                                                      "eligible_for_conditional_held_lock")}))
    raise SystemExit(int(result["status"] == "invalid_attempt_preserved"))


if __name__ == "__main__":
    main()
