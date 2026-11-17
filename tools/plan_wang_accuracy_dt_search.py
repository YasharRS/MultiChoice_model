"""Local BoTorch planning from independently verified 500 ms Wang TRAIN banks."""
from collections import Counter
from dataclasses import replace
import math

import numpy as np

from behavioral.research.pooled_observation import PooledTarget, make_target
from tools import score_wang_accuracy_dt as scoring
from tools.final_wang_kaggle_gpu import digest
from tools.prepare_wang_accuracy_dt_study import BEHAVIOR_FIELDS
from tools.propose_final_wang_fit import INITIAL, candidates, checked, circuit, coordinates, require


STAGE_TARGET_SCHEMA = "wang_accuracy_dt_train_stage_target_v1"
MEASUREMENT_SCHEMA = "wang_accuracy_dt_train_stage_measurement_v1"
BANK_SCHEMA = "verified_wang_accuracy_dt_native_bank_v1"
FIDELITIES = (40, 100, 140)
THRESHOLDS = (20., 22.5, 25., 27.5, 30.)
REPEATS = ((0,), (0, 1, 2))


def _target_identity(row):
    return str(row["source_id"]), float(row["noise_level"]), int(row["label"])


def make_stage_target(full_target, metadata_rows, human_rows, *, dt_offset_s):
    """Aggregate only TRAIN observations for a compact stage's exact images."""
    scoring.checked_target(full_target, allow_uncalibrated=True)
    require(full_target["scope"] == scoring.SCOPE and
            (dt_offset_s is None or math.isfinite(dt_offset_s)),
            "A registered TRAIN target and finite or pending reference DT offset are required")
    metadata_rows = list(metadata_rows)
    metadata = {row["index"]: _target_identity(row) for row in metadata_rows}
    classes = full_target["classes"]
    levels = full_target["noise_levels"]
    k = len(classes)
    group_counts = Counter((noise, label) for _, noise, label in metadata.values())
    n = len(metadata) // k
    source_counts = Counter((source, label) for source, _, label in metadata.values())
    require(len(metadata) == len(metadata_rows) == n*k and n in FIDELITIES
            and set(metadata) <= set(full_target["image_ids"])
            and len(set(metadata.values())) == len(metadata)
            and group_counts == {(noise, label): n//5 for noise in levels for label in range(k)}
            and all(count == len(levels) for count in source_counts.values())
            and len({source for source, _ in source_counts}) == len(source_counts),
            "Need a balanced subset of original TRAIN sources with all five noise descendants")
    reduced = []
    participants = {}
    for row in human_rows:
        index = int(row["vision_sample_index"])
        if index not in metadata:
            continue
        require(metadata[index] == (str(row["source_id"]), float(row["noise_level"]), int(row["true_label_vision"]))
                and row["task"] == full_target["task"] and row["subject_id"],
                "TRAIN outcomes do not match registered image, task or class")
        seen = participants.setdefault(index, set())
        require(row["subject_id"] not in seen, "Duplicate participant and image")
        seen.add(row["subject_id"])
        reduced.append({key: row[key] for key in BEHAVIOR_FIELDS if key in row})
    expected_people = next(iter(participants.values()), set())
    require(set(participants) == set(metadata) and len(reduced) == 20*len(metadata)
            and len(expected_people) == 20 and all(group == expected_people for group in participants.values()),
            "Expect the same original 20 participants for every staged image")
    m = full_target["margins"]
    view = make_target(reduced, k, norms=dict(DT=m["DT"], choice_jsd=1., RT=1., C=1.))
    require(np.isfinite(view.matrix).all() and np.isfinite(view.means["DT"]).all(),
            "TRAIN stage requires complete choice and DT cells")
    cells = [dict(noise_level=float(noise), label=int(label), choice=view.matrix[i].tolist(),
                  DT=float(view.means["DT"][i]),
                  valid_observations={name: int(view.counts[name][i]) for name in ("choice", "DT")})
             for i, (noise, label) in enumerate(view.groups)]
    if n == 140:
        require(full_target["cells"] == cells, "The full TRAIN objective must match its independently prepared cells")
    return dict(schema=STAGE_TARGET_SCHEMA, scope=scoring.SCOPE, task=full_target["task"], fidelity=n,
                registration_sha256=full_target["registration_sha256"], image_ids=sorted(metadata),
                image_metadata={str(i): list(metadata[i]) for i in sorted(metadata)}, classes=classes,
                noise_levels=levels, DT_offset_s=dt_offset_s, margins=m, cells=cells,
                contains_individual_or_image_level_human_outcomes=False)


def _stage_view(target):
    require(target["schema"] == STAGE_TARGET_SCHEMA and target["scope"] == scoring.SCOPE
            and target["fidelity"] in FIDELITIES and target["contains_individual_or_image_level_human_outcomes"] is False
            and target["DT_offset_s"] is not None and math.isfinite(target["DT_offset_s"]),
            "Scoring requires a staged TRAIN target with the calibrated reference DT offset")
    k = len(target["classes"])
    cells = target["cells"]
    order = [(noise, label) for noise in target["noise_levels"] for label in range(k)]
    require([(cell["noise_level"], cell["label"]) for cell in cells] == order
            and all(set(cell) == {"noise_level", "label", "choice", "DT", "valid_observations"} for cell in cells),
            "Staged outcome cells may include only choice and DT")
    choice = np.array([cell["choice"] for cell in cells], dtype=float)
    dt = np.array([cell["DT"] for cell in cells], dtype=float)
    require(choice.shape == (len(order), k+2) and np.isfinite(choice).all()
            and np.all(choice >= 0.) and np.allclose(choice.sum(axis=1), 1., rtol=0, atol=scoring.TOLERANCE)
            and np.isfinite(dt).all() and np.all(dt > 0.) and set(target["margins"]) == {"accuracy", "DT"},
            "Invalid staged target outcomes or margins")
    return PooledTarget([], k, order, choice, {"DT": dt},
                        {name: [cell["valid_observations"][name] for cell in cells] for name in ("choice", "DT")},
                        target["margins"])


def _load_banks(pins, target):
    reviewed = {}
    statuses = {"independently_verified_native_bank", "native_controls_ineligible", "native_coverage_incomplete"}
    for pin in pins:
        bank = checked(pin)
        threshold = bank["threshold_hz"]
        repeats = tuple(bank["repeat_ids"])
        require(bank["schema"] == BANK_SCHEMA and bank["status"] in statuses
                and bank["task"] == target["task"] and bank["registration"]["sha256"] == target["registration_sha256"]
                and repeats in REPEATS and bank["image_ids"] == target["image_ids"]
                and type(bank["native_controls_eligible"]) is bool and threshold in THRESHOLDS and threshold not in reviewed,
                "Use independently verified banks from the exact staged study and registered threshold grid")
        if reviewed:
            previous = next(iter(reviewed.values()))[0]
            require(all(bank[name] == previous[name] for name in
                        ("parameters", "physical_trial_identity", "geometry_sha256", "repeat_ids")),
                    "The threshold sweep must decode one actually measured physical circuit")
        rows = [] if bank["endpoints"] is None else checked(bank["endpoints"])
        require(isinstance(rows, list) and
                (bool(rows) == (bank["status"] == "independently_verified_native_bank")),
                "Verified bank must provide the decoded endpoint rows")
        identities = {(row["repeat"], row["index"]): (row["native_seed"], row["slot"]) for row in rows}
        if rows:
            expected = {(rep, i) for rep in repeats for i in target["image_ids"]}
            require(len(rows) == len(identities) == len(expected) and set(identities) == expected
                    and all(_target_identity(row) == tuple(target["image_metadata"][str(row["index"])]) for row in rows),
                    "The verified bank does not cover the exact matched TRAIN stage")
        require(not rows or bank["native_controls_eligible"], "Native endpoint scoring requires eligible controls")
        reviewed[threshold] = bank, rows, identities, pin
    require(bool(reviewed), "Provide at least one reviewed physical bank")
    return reviewed


def _usable_arm(view, rows, target):
    arm = scoring.score_arm(view, rows, target["margins"], target["DT_offset_s"])
    return arm if arm["invalid_additive_DT_paths"] == 0 and arm["objective"] is not None else None


def measure(target, reference_banks, candidate_banks, *, reference_threshold_hz=25.):
    """Score matched actual circuits, including a sweep of the stored first-crossing readout."""
    view = _stage_view(target)
    references, candidates_by_threshold = (_load_banks(pins, target) for pins in (reference_banks, candidate_banks))
    require(reference_threshold_hz in references, "The reference must preserve its registered threshold")
    reference, ref_rows, ref_ids, ref_pin = references[reference_threshold_hz]
    require(reference["native_controls_eligible"] and ref_rows, "Reference native controls must pass")
    ref_arm = _usable_arm(view, ref_rows, target)
    require(ref_arm is not None, "Reference DT cells must be measurable with the TRAIN offset")
    no_image = scoring.score_no_image(view, target["margins"])
    results = []
    reps = reference["repeat_ids"]
    if len(reps) == 3:
        ref_repeat_cost = {
            rep: _usable_arm(view, [row for row in ref_rows if row["repeat"] == rep], target)
            for rep in reps
        }
    for threshold, (bank, rows, ids, pin) in sorted(candidates_by_threshold.items()):
        require(bank["geometry_sha256"] == reference["geometry_sha256"] and bank["repeat_ids"] == reps
                and (not rows or ids == ref_ids),
                "Trial coverage, geometry, seed and physical slots must be exactly paired")
        info = dict(threshold_hz=threshold, bank=pin, native_controls_eligible=bank["native_controls_eligible"])
        actual = _usable_arm(view, rows, target) if bank["native_controls_eligible"] and rows else None
        if actual is None:
            results.append(dict(info, status="control_or_DT_ineligible", J=None))
            continue
        verdict = scoring.compare_arms(ref_arm, actual, no_image, target["margins"])
        comparisons, per_repeat_guards = [], []
        if len(reps) == 3:
            for rep in reps:
                left = ref_repeat_cost[rep]
                right = _usable_arm(view, [row for row in rows if row["repeat"] == rep], target)
                if left is None or right is None:
                    comparisons.append(None)
                    per_repeat_guards.append(None)
                else:
                    comparisons.append(right["objective"]["J"] - left["objective"]["J"])
                    per_repeat_guards.append({name: right["metrics"][name] - left["metrics"][name]
                                              for name in scoring.CHOICE_GUARDS})
        title = dict(info, status="scored", score=verdict, metrics=actual["metrics"], J=verdict["J"],
                     per_repeat_J_delta=comparisons, per_repeat_guard_deltas=per_repeat_guards,
                     paired_improvement_repeats=sum(delta is not None and delta < -scoring.TOLERANCE
                                                    for delta in comparisons))
        results.append(title)
    available = [entry for entry in results if entry["J"] is not None]
    best = min(available, key=lambda entry: (not entry["score"]["passes_scientific_gates"],
                len(reps) == 3 and entry["paired_improvement_repeats"] < 2,
                not entry["score"]["eligible_for_promotion"],
                sum(not passed for passed in entry["score"]["matched_reference_choice_guards"].values()),
                entry["J"], abs(entry["threshold_hz"]-reference_threshold_hz), entry["threshold_hz"])) if available else None
    bank = next(iter(candidates_by_threshold.values()))[0]
    return dict(schema=MEASUREMENT_SCHEMA, scope=scoring.SCOPE, task=target["task"], stage=target["fidelity"],
                registration_sha256=target["registration_sha256"], stage_target_sha256=digest(target),
                parameters=bank["parameters"], physical_trial_identity=bank["physical_trial_identity"],
                repeat_ids=reps, reference_bank=ref_pin, reference_J=ref_arm["objective"]["J"],
                no_image_J=no_image["objective"]["J"], margins=target["margins"],
                actual_native_objective=best is not None, selected=best, threshold_results=results,
                confidence_in_objective=False)


def _reward(record):
    selected = record["selected"]
    score = selected["score"]
    error = selected["metrics"]
    acc, dt = (error[key]/record["margins"][margin] for key, margin in scoring.ERROR_KEYS.items())
    deltas = [score["guard_deltas"][key] for key in scoring.CHOICE_GUARDS]
    return [-selected["J"], *deltas, acc-1., dt-1., selected["J"]-record["no_image_J"]]


def propose(center, records, pending, *, fidelity, count=1, seed=20261117):
    """Request distinct circuits; the GP trains on actual scores at one fixed image fidelity."""
    require(fidelity in FIDELITIES and type(count) is int and count >= 1 and type(seed) is int and seed >= 0,
            "Use a registered image fidelity and positive proposal batch size")
    point = coordinates(circuit(center).to_dict(), center, INITIAL)
    require(point is not None, "The fixed reference is outside the registered parameter bounds")
    seen, actual_x, actual_y, identities = [point], [], [], set()
    for row in records:
        require(row["schema"] == MEASUREMENT_SCHEMA and row["scope"] == scoring.SCOPE
                and row["confidence_in_objective"] is False and row["stage"] in FIDELITIES
                and tuple(row["repeat_ids"]) in REPEATS, "Search may use only staged, measured TRAIN outcomes")
        unit = coordinates(circuit(row["parameters"]).to_dict(), center, INITIAL)
        require(unit is not None, "Measured circuit changed a frozen parameter")
        seen.append(unit)
        if row["stage"] != fidelity or row["repeat_ids"] != [0] or not row["actual_native_objective"]:
            continue
        require(not any(np.array_equal(unit, old) for old in actual_x), "Duplicate R1 circuit measurement")
        identities.add((row["task"], row["registration_sha256"], row["stage_target_sha256"]))
        actual_x.append(unit)
        actual_y.append(_reward(row))
    require(len(identities) <= 1, "Do not pool measurements across unrelated tasks, objectives or image sets")
    busy = [coordinates(circuit(row).to_dict(), center, INITIAL) for row in pending]
    require(all(unit is not None for unit in busy), "An in-flight circuit is outside the approved search")
    seen.extend(busy)
    axes = list(INITIAL.items())
    proposals, method, warnings = candidates(
        np.asarray(actual_x).reshape(-1, len(axes)), np.asarray(actual_y), np.vstack(seen), point, point,
        count, seed, False, pending_inputs=busy,
    )
    settings = []
    for unit in proposals:
        updates = {name: float(lo+(hi-lo)*value) for (name, (lo, hi)), value in zip(axes, unit, strict=True)}
        settings.append(replace(circuit(center), **updates).to_dict())
    return dict(method=method, stage=fidelity, params=settings, seed=seed, observations=len(actual_x),
                actual_costs_only=True, warnings=warnings)


def _rank(row):
    selected = row["selected"]
    score = selected["score"]
    return (not score["passes_scientific_gates"], not score["eligible_for_promotion"],
            sum(not passed for passed in score["matched_reference_choice_guards"].values()),
            selected["J"], digest(row["parameters"]))


def qualify_screen(records, *, shortlist=2):
    """Check whether a small pilot would misclassify the best measured full-TRAIN circuits."""
    require(type(shortlist) is int and shortlist >= 1, "Use a positive confirmation shortlist")
    by_stage = {size: {} for size in FIDELITIES}
    contexts = set()
    for row in records:
        require(row["schema"] == MEASUREMENT_SCHEMA and row["scope"] == scoring.SCOPE
                and row["repeat_ids"] == [0] and row["stage"] in FIDELITIES,
                "Qualification uses actual R1 results from all TRAIN fidelities")
        stage = by_stage[row["stage"]]
        identity = digest(row["parameters"])
        require(identity not in stage, "Duplicate pilot circuit")
        stage[identity] = row
        contexts.add((row["task"], row["registration_sha256"]))
    require(len(contexts) <= 1, "Pilot fidelities must use the same task and registered objective")
    full = by_stage[140]
    actual_full = [key for key in full if full[key]["actual_native_objective"]]
    minimum = shortlist + 2
    require(len(actual_full) >= minimum, "Pilot needs more measured full TRAIN circuits than the tentative shortlist")
    winners = set(sorted(actual_full, key=lambda key: _rank(full[key]))[:shortlist])
    diagnostics = {}
    for size in (40, 100):
        stage = by_stage[size]
        seen = [key for key in full if key in stage and stage[key]["actual_native_objective"]]
        # A missing or ineligible small-stage winner counts as a prediction failure.
        ranked = sorted(seen, key=lambda key: _rank(stage[key]))[:shortlist+1]
        ranked_leaders = winners & set(ranked)
        retained = {
            key for key in ranked_leaders
            if key in by_stage[100] and next_stage(by_stage[100][key]) == "extend_same_repeat_to_140"
            and (size == 100 or next_stage(stage[key]) == "extend_same_repeat_to_100")
        }
        diagnostics[str(size)] = dict(covered=len(seen), ranked_full_leaders=len(ranked_leaders),
                                      retained_full_leaders=len(retained),
                                      total_full_leaders=len(winners),
                                      qualified=len(seen) >= minimum and retained == winners)
    return dict(first_stage=next((s for s in (40, 100) if diagnostics[str(s)]["qualified"]), 140),
                qualification=diagnostics, full_pilot_circuits=len(actual_full))


def next_stage(record, *, noise=None):
    """Advance cheap measurements without letting uncertainty count as confirmation."""
    require(record["schema"] == MEASUREMENT_SCHEMA and record["scope"] == scoring.SCOPE,
            "Use a measured TRAIN record")
    selected = record["selected"]
    if selected is None:
        return "ineligible_native_or_DT"
    score = selected["score"]
    if record["repeat_ids"] == [0, 1, 2]:
        require(record["stage"] == 140, "Only full TRAIN is used for matched R3 confirmation")
        ready = score["passes_scientific_gates"] and selected["paired_improvement_repeats"] >= 2
        return "lock_on_TRAIN_for_R10" if ready else "not_confirmed_R3"
    require(record["repeat_ids"] == [0], "Unsupported search repeat tier")
    promising = score["eligible_for_promotion"]
    near = False
    if noise is not None:
        thresholds = ("J", *scoring.CHOICE_GUARDS)
        require(set(noise) == set(thresholds) and all(math.isfinite(v) and v >= 0. for v in noise.values()),
                "Noise bands must come from paired prior repeats of this fixed stage and objective")
        near = (selected["J"] - record["reference_J"] <= noise["J"] and selected["J"] < record["no_image_J"]
                and all(delta <= noise[key] for key, delta in score["guard_deltas"].items()))
    if not (promising or near):
        return "retain_measured_search_cost"
    return {40: "extend_same_repeat_to_100", 100: "extend_same_repeat_to_140", 140: "extend_to_paired_R3"}[record["stage"]]
