"""Rebuild final selective-Wang reports from the native results and human observations."""

import argparse
import json
from pathlib import Path

from audit_selective_wang_final_results import audit, require
from run_selective_wang_protocol import (
    FINAL_SEEDS, ROLE_MANIFEST, TASKS, digest, inputs, intrinsic, load_task, make_spec, measured, overall,
    rank_specs, report, round_one_gate, runtime,
)
from behavioral.research.selective_wang_native_jobs import _collect_bank, _read_request


def replay_bank(legacy, run, task, data, protocol, limits, bank, label):
    """Bind each native arm to the selected inputs and recompute its score."""
    specs = {digest(spec): spec for spec in bank["specs"]}
    paths = {spec["id"]: [] for spec in specs.values()}
    controls = {key: [] for key in paths}
    ids = list(range(len(data.rows)))
    labels = [row["label"] for row in data.rows]
    noise = [row["noise_level"] for row in data.rows]
    rates = {}
    for job in bank["jobs"]:
        request = _read_request(run, job)
        result = legacy.result(run, job)
        binding = request["binding"]
        repeat = binding["repeat"]
        seed = FINAL_SEEDS[repeat]
        require(request["task"] == task and binding["use"] == label and request["indices"] == ids
                and request["seeds"] == [seed] and result is not None,
                f"Incorrect final image or seed scope in {job}")
        slot_ids = request.get("slots", request.get("replica_slots", ids))
        slots = dict(zip(ids, slot_ids, strict=True))
        for name, arm in request["arms"].items():
            spec = specs[binding["designs"][int(name.removeprefix("arm"))]]
            key = spec["id"]
            historical = spec.get("historical_circuit") or spec.get("historical_input")
            circuit = legacy.circuit(task) if historical else intrinsic.circuit(spec["unit"])
            if spec.get("historical_input"):
                schedule = data.baseline
            else:
                members = tuple(map(tuple, spec["members"]))
                if members not in rates:
                    _, _, raw, normalized = inputs.normalized_inputs(data.first_bin, members, labels, noise, ids)
                    rates[members] = raw, normalized
                schedule = inputs.rate_schedule(*rates[members], spec["input"], seed, ids)
            require(arm["params"] == circuit and arm["array_sha256"] == legacy.rates_digest(schedule[ids]),
                    f"Native rates or circuit differ from selected design {job}/{name}")
            paths[key].extend(_collect_bank(legacy, result, name, job, task, slots, [seed], repeat))
            controls[key].append(intrinsic.control_eligibility(result, name, int(task[0])))
    scores = {}
    expected = {(i, repeat, seed) for repeat, seed in enumerate(FINAL_SEEDS) for i in ids}
    for key, rows in paths.items():
        require(len(rows) == len(expected) and {(r["index"], r["repeat"], r["seed"]) for r in rows} == expected,
                f"Incomplete or duplicated data in {task}/{label}/{key}")
        passed = all(controls[key])
        require(len(controls[key]) == len(FINAL_SEEDS), f"Missing native controls for {task}/{label}/{key}")
        scores[key] = (report.score_absolute(task, data.rows, data.human, rows, protocol["observer_images"], ids,
                                             limits, native_controls=passed)
                       if passed or label == "final-comparison" else None)
    require(scores == bank["scores"], f"Replayed human scores differ in {task}/{label}")
    return scores, paths


def ranked_nominees(banks):
    ranked, scores = [], {}
    for bank in banks:
        scores.update(bank["scores"])
        acceptable = rank_specs(bank["specs"], bank["scores"], distinct_members=True)
        ranked = rank_specs(ranked + acceptable, scores, distinct_members=True)
    return ranked[:2]


def confirmed_winner(legacy, run, task, data, protocol, limits, banks, stage, nominees):
    ledgers = {path.parent.name: path for path in (run / task / "intrinsic" / stage).glob("*/search.json")}
    require(set(ledgers) == {spec["id"] for spec in nominees}, f"Full fits differ from the shortlist for {task}/{stage}")
    outcomes = []
    for proposal in nominees:
        ledger = ledgers[proposal["id"]]
        state = legacy.common.read(ledger)
        require(state["complete"] and state["proposal"] == proposal, f"Unfinished or incorrect full fit in {ledger}")
        fit_label = f"fit-{stage}-{proposal['id']}"

        def spec_for(row):
            return make_spec(proposal["members"], proposal["input"], row["unit"], stage)

        point_ids = [spec_for(row)["id"] for row in state["points"]]
        observed = {}
        for bank in banks.get(fit_label, []):
            require(set(observed).isdisjoint(bank["scores"]), f"A circuit was evaluated twice in {ledger}")
            observed.update({key: measured(score) for key, score in bank["scores"].items()})
        require(len(point_ids) == len(observed) and set(point_ids) == set(observed),
                f"Ledger trials differ from full native evaluations in {ledger}")
        for row, key in zip(state["points"], point_ids, strict=True):
            require(row["key"] == intrinsic.digest(row["unit"]) and row["measurement"] == observed[key]
                    and row["status"] == ("measured" if observed[key] is not None else "infeasible"),
                    f"Trial measurement differs from certified scores in {ledger}")
        measured_points = (row for row in state["points"] if row["measurement"] is not None)
        finalists = sorted(measured_points, key=lambda row: (*intrinsic.objective_key(row["measurement"]), row["key"]))
        label = f"confirm-{stage}-{proposal['id']}"
        bank, = banks[label]
        require(bank["specs"] == [spec_for(row) for row in finalists[:3]],
                f"Final seeds did not replay the top measured settings in {ledger}")
        scores, _ = replay_bank(legacy, run, task, data, protocol, limits, bank, label)
        ranked = rank_specs(bank["specs"], scores)
        winner = dict(spec=ranked[0], score=scores[ranked[0]["id"]]) if ranked else None
        require(winner == state["winner"], f"Confirmation winner differs from {ledger}")
        outcomes.append((True, winner))
    return overall(outcomes)


def expected_final_specs(visual, guided):
    named = {}
    for name, winner in (("round_one", visual), ("round_two", guided)):
        if winner:
            spec = winner["spec"]
            strength, gain, _ = spec["input"]
            named[name] = spec
            named[f"{name}_zero_gaussian"] = make_spec(spec["members"], (strength, gain, 0.),
                                                       spec["unit"], f"{name}-zero-gaussian")
    unit = intrinsic.sobol(15112026)[0]
    named["incumbent"] = make_spec((), (1., 1., 0.), unit, "incumbent", historical_input=True)
    winner = guided or visual
    if winner:
        spec = winner["spec"]
        named["historical_same_input"] = make_spec(spec["members"], spec["input"], spec["unit"],
                                                   "historical-same-input", historical_circuit=True)
    if visual and guided:
        spec = guided["spec"]
        named["gain_sigma_control"] = make_spec(visual["spec"]["members"], spec["input"], spec["unit"],
                                                "fixed-sigma-gain-circuit")
    return named


def verify_paired_support(contrast, before, after):
    score = contrast["score"]
    prior, current = (score["arms"][name] for name in (before, after))
    complete = all(not report_data["missing_cells"] for arm in (prior, current)
                   for report_data in arm["reports"].values())
    objective_delta = current["objective"] - prior["objective"] if complete else None
    require(contrast["matched_report_support"] is True and contrast["shared_report_support_complete"] is complete
            and contrast["status"] == ("complete" if complete else "insufficient_shared_report_support")
            and contrast["objective_delta"] == objective_delta, f"Incorrect paired support for {after} versus {before}")
    for endpoint in report.OBJECTIVES:
        a, b = prior["errors"][endpoint], current["errors"][endpoint]
        observable = complete or endpoint in ("choice_jsd", "accuracy_mae")
        expected = b - a if observable and a is not None and b is not None else None
        require(contrast["raw_error_deltas"][endpoint] == expected,
                f"Incorrect pairwise {endpoint} delta for {after} versus {before}")


def verify_final(legacy, run, task, data, certified):
    folder = run / task
    comparison = legacy.common.read(folder / "comparison.json")
    protocol = legacy.common.read(folder / "protocol.json")
    limits = legacy.common.read(folder / "absolute_limits.json")
    require(data.identity == protocol["data"] and comparison["source"] == protocol
            and comparison["roles"] == protocol["roles"] == ROLE_MANIFEST
            and comparison["final_comparison_native_seeds"] == protocol["full_seeds"] == list(FINAL_SEEDS)
            and comparison["schema"] == "selective_conv3_wang_final_task_v1"
            and comparison["task"] == task and comparison["evaluation"] == "descriptive"
            and comparison["independent_generalization"] is False, f"Invalid final provenance for {task}")
    ids = list(range(len(data.rows)))
    require(limits == report.train_guard_limits(task, data.rows, data.human, ids),
            f"Human normalization or behavioral guard limits differ for {task}")
    banks = {}
    for entry in certified:
        if entry["task"] == task:
            banks.setdefault(entry["label"], []).append(legacy.common.read(folder / "banks" / f"{entry['bank']}.json"))
    visual_smokes = [bank for label in ("visual-initial", "visual-refinement") for bank in banks[label]]
    require(len(visual_smokes) == 2, f"Unexpected visual smoke sequence for {task}")
    visual_nominees = ranked_nominees(visual_smokes)
    visual = confirmed_winner(legacy, run, task, data, protocol, limits, banks, "round-one", visual_nominees)
    gate = round_one_gate(visual)
    require(gate == legacy.common.read(folder / "round_one_gate.json"), f"Invalid round-one route for {task}")
    guided_banks = {label for label in banks if label.startswith("guided-size-")}
    guided = None
    if gate["sufficient"]:
        require(not guided_banks and not (folder / "intrinsic" / "round-two").exists(),
                f"Unexpected guided fitting after passing round one for {task}")
    else:
        largest = max(protocol["visual_train"]["eligible"])
        sizes = [1 << power for power in range(4, max(4, (largest - 1).bit_length()) + 1)]
        guided_labels = [f"guided-size-{size}" for size in sizes]
        require(guided_banks == set(guided_labels) and all(len(banks[label]) == 1 for label in guided_labels),
                f"Guided banks do not cover all eligible power-of-two expansions for {task}")
        guided = confirmed_winner(legacy, run, task, data, protocol, limits, banks, "round-two",
                                  ranked_nominees([banks[label][0] for label in guided_labels]))
    require(comparison["selection"] == {"round_one": visual, "round_two": guided},
            f"Final selection differs from the confirmed fits for {task}")
    bank, = banks["final-comparison"]
    specs = expected_final_specs(visual, guided)
    require(list(specs.values()) == bank["specs"], f"Final native bank has unexpected design arms for {task}")
    scores, paths = replay_bank(legacy, run, task, data, protocol, limits, bank, "final-comparison")
    named_scores = {name: scores[spec["id"]] for name, spec in specs.items()}
    require(named_scores == comparison["results"], f"Final report differs from native scores for {task}")
    replay = named_scores["round_one"]["round_one_sufficient"] if visual else None
    require(comparison["round_one_sufficient"] is gate["sufficient"]
            and comparison["round_one_gate"] == dict(gate, replay_sufficient=replay),
            f"Final report confuses the routing gate and final replay for {task}")
    historical = "t11" if task == "3class" else "W0"
    require(set(comparison["settings"]) == set(specs), f"Final settings do not cover the native arms for {task}")
    for name, spec in specs.items():
        strength, gain, sigma = spec["input"]
        fixed = spec.get("historical_circuit") or spec.get("historical_input")
        setting = comparison["settings"][name]
        require(setting["normalization"] == strength and setting["gain"] == gain and setting["sigma_hz"] == sigma
                and setting["sizes"] == list(map(len, spec["members"]))
                and setting["circuit"] == (None if fixed else intrinsic.parameters(spec["unit"]))
                and setting.get("circuit_source") == (historical if fixed else None),
                f"Misreported final settings in {task}/{name}")
    focus = "round_two" if guided else "round_one"
    paired = {
        "round_two_vs_round_one": ("round_one", "round_two"),
        "round_two_vs_gain_sigma_control": ("gain_sigma_control", "round_two"),
        "round_one_vs_incumbent": ("incumbent", "round_one"),
        "round_two_vs_incumbent": ("incumbent", "round_two"),
        "new_circuit_vs_historical_same_input": ("historical_same_input", focus),
        "round_one_gaussian_effect": ("round_one_zero_gaussian", "round_one"),
        "round_two_gaussian_effect": ("round_two_zero_gaussian", "round_two"),
    }
    named_paths = {name: paths[spec["id"]] for name, spec in specs.items()}
    actual = {}
    for name, (before, after) in paired.items():
        if before in named_paths and after in named_paths:
            actual[name] = report.compare_paired(task, data.rows, data.human, named_paths, before, after,
                                                 protocol["observer_images"], ids, limits)
            verify_paired_support(actual[name], before, after)
    require(actual == comparison["comparisons"], f"Final paired contrasts differ from native replay for {task}")
    return dict(task=task, verified_arms=len(scores), verified_paired_contrasts=len(actual), round_one_gate=gate,
                evaluation="descriptive", comparison_sha256=legacy.common.digest(folder / "comparison.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("workspace", "data-project", "run", "source-run", "pool-file"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    workspace, project, run, source, pools = (path.resolve(strict=True) for path in
                                               (args.workspace, args.data_project, args.run,
                                                args.source_run, args.pool_file))
    legacy = runtime(workspace, project)
    native = audit(legacy, run)
    rows, pending = [], []
    for task in TASKS:
        if not (run / task / "comparison.json").is_file():
            pending.append(task)
            continue
        data = load_task(legacy, project, source, pools, task)
        rows.append(verify_final(legacy, run, task, data, native["verified_scored_banks"]))
    print(json.dumps(dict(verified_comparisons=rows, pending=pending), indent=2))
    return int(bool(pending))


if __name__ == "__main__":
    raise SystemExit(main())
