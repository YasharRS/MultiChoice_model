"""Compare early sensory support, Wang activity, and R10 choices on the same images."""

from pathlib import Path
from time import monotonic, process_time

import numpy as np

from behavioral.research import final_wang_native as native
from decision.readout import causal_rates
from tools import build_final_wang_candidates as builder
from tools import collect_final_wang_candidates as candidate_collector
from tools import collect_final_wang_repeats as repeats
from tools import score_final_wang_additive_dt as additive
from tools.compare_goal38_sensory_reporting import save_new
from tools.plot_final_wang_error_bars import paired_banks
from tools.prepare_goal47_regional_rates import bind, checked, read, require


SCHEMA = "final_wang_same_image_rival_diagnostic_v1"
ONSET, END, DT = 500, 3000, .1
POOL_SIZE, CAUSAL_MS = 240, 50.
TOL = 1e-9


def early_input(evidence, gain_hz):
    """Average delivered Poisson rates using the exact duration of each sensory bin."""
    duration = np.clip(np.minimum(native.STEPS[1:], END) - np.maximum(native.STEPS[:-1], ONSET), 0, None)
    require(duration.sum() == END - ONSET and np.isfinite(evidence).all() and np.all(evidence >= 0)
            and np.isfinite(gain_hz) and gain_hz > 0, "Full frozen early sensory support required")
    return np.einsum("b,ibk->ik", duration / duration.sum(), evidence) * gain_hz


def early_activity(raw, k):
    """Keep the physical pre-stimulus history when forming causal population rates."""
    counts, time = raw["pool_counts"], raw["time_ms"]
    require(counts.shape == (20, k, 30000) and time.shape == (30000,)
            and np.allclose(time[:END], DT * np.arange(END), rtol=0, atol=TOL),
            "Native spike counts or early simulation clock differ")
    rates = causal_rates(counts[..., :END], dt_ms=DT, pool_size=POOL_SIZE, window_ms=CAUSAL_MS)
    return rates[..., ONSET:].mean(axis=-1), rates[..., ONSET:].max(axis=-1)


def activity_groups(groups, frozen, endpoints, *, gain_hz, k):
    n = len(frozen)
    mean, peak = (np.empty((n, k), dtype=np.float64) for _ in range(2))
    used, provenance = set(), []
    for ref, version, batch, items, artifact in groups:
        raw = native.load_archive(checked(artifact))
        require(raw["input_evidence"].shape == (20, 30, k) and raw["gain_hz"].shape == ()
                and float(raw["gain_hz"]) == gain_hz, "R0 inputs do not match the frozen schedule")
        batch_mean, batch_peak = early_activity(raw, k)
        for item in items:
            index, slot = item["index"], item["expected_slot"]
            row = endpoints[index, 0]
            physical = dict(ref=ref, version=version, batch=batch, slot=slot, seed=native.SEED)
            require(index not in used and row["physical_native_path"] == physical
                    and all(row[key] == item[key] for key in ("source_id", "noise_level", "label", "repeat"))
                    and np.array_equal(raw["input_evidence"][slot], frozen[index]),
                    "Exact same-image R0 spike count, seed, slot, or input binding differs")
            mean[index], peak[index] = batch_mean[slot], batch_peak[slot]
            used.add(index)
        provenance.append(artifact)
    require(used == set(range(n)), "Every original image needs exactly one bound early activity trace")
    return dict(mean_hz=mean, peak_hz=peak), provenance


def reference_groups(plan, review):
    sources = {(r["protected_ref"], r["protected_batch"]): r for r in review["actual_old_raw_groups"]}
    for batch in plan["batches"][4:]:
        ref, index = batch["protected_ref"], batch["protected_batch"]
        source = sources[ref, index]
        yield ref, source["protected_version"], index, batch["items"], source["activity"]


def candidate_groups(bank, task):
    # The R10 merged bank retains the R1 bank, directly or through its R3 bank.
    starter = bank
    while starter["schema"] == repeats.MERGED:
        previous = read(checked(starter["starter_bank"]))
        require(previous["task"] == task and previous["status"] == "verified"
                and previous["repeats_per_image"] < starter["repeats_per_image"],
                "Unexpected candidate repeat ancestry")
        starter = previous
    if starter["schema"] == "verified_historical_final_wang_candidate_v1":
        return None
    require(starter["schema"] == candidate_collector.BANK_SCHEMA and starter["repeats_per_image"] == 1
            and starter["native_controls_eligible"] is True, "Exact selected candidate R0 source required")
    checked(starter["preparation"])
    checked(starter["terminal"])
    checked(starter["official_submission"])
    preparation = Path(starter["preparation"]["path"])
    prep, job, _, manifest, fingerprint = candidate_collector.prepare_proof(preparation)
    _, saved, _, inventory, _ = candidate_collector.terminal_auth(
        preparation, prep, job, manifest, fingerprint,
        Path(starter["terminal"]["path"]), Path(starter["official_submission"]["path"]))
    require(starter["inventory"] == bind(inventory.path) and job["task"] == task
            and saved["status"] == "COMPLETE", "Selected candidate R0 terminal backup differs")
    return (
        (starter["ref"], starter["version"], batch["index"], batch["items"],
         bind(inventory.get(candidate_collector.OUTPUT + f"batches/batch_{batch['index']:04d}/activity.npz")))
        for batch in job["native_plan"]["batches"] if batch["phase"] == native.DATA
    )


def native_responses(endpoints, n, k):
    choices = np.zeros((n, k + 2), dtype=float)
    for (index, _), row in endpoints.items():
        response = k if row["tie"] else k + 1 if row["timeout"] else row["choice"]
        choices[index, response] += 1.
    require(np.array_equal(choices.sum(axis=1), np.full(n, 10.)), "Exactly ten responses per image required")
    return choices / 10.


def rival_support(weights, opponent, input_hz, activity, threshold_hz):
    """Summarize inputs and activity, weighting images by their positive response deficit."""
    if not np.any(weights > 0):
        return None
    rivals = np.arange(input_hz.shape[1]) != opponent
    sensory = input_hz[:, opponent]
    input_margin = sensory - input_hz[:, rivals].max(axis=1)
    leads = input_margin > TOL

    def weighted(values):
        return float(np.average(values, weights=weights))

    stats = dict(
        input_opponent_hz=weighted(sensory), input_margin_hz=weighted(input_margin),
        input_opponent_silent_fraction=weighted(sensory <= TOL),
        input_opponent_leads_fraction=weighted(leads),
        input_positive_but_not_leading_fraction=weighted((sensory > TOL) & ~leads),
        circuit=None,
    )
    if activity is not None:
        mean, peak = activity["mean_hz"], activity["peak_hz"]
        circuit_margin = mean[:, opponent] - mean[:, rivals].max(axis=1)
        circuit_leads = circuit_margin > TOL
        stats["circuit"] = dict(
            opponent_mean_population_rate_hz=weighted(mean[:, opponent]),
            opponent_population_rate_margin_hz=weighted(circuit_margin),
            opponent_leads_fraction=weighted(circuit_leads),
            opponent_reaches_readout_rate_fraction=weighted(peak[:, opponent] >= threshold_hz - TOL),
            input_leads_without_population_lead_fraction=weighted(leads & ~circuit_leads),
        )
    return stats


def compare(identities, classes, expected, human, model, sensory, activity, threshold_hz):
    rows = []
    for condition in expected:
        noise, true = condition["noise_level"], condition["label"]
        idx = [i for i, (_, level, label) in identities.items() if (level, label) == (noise, true)]
        humans, natives = human[idx], model[idx]
        human_mean, native_mean = humans.mean(axis=0), natives.mean(axis=0)
        require(np.allclose(human_mean, condition["human_response"], rtol=0, atol=TOL)
                and np.allclose(native_mean, condition["model_response"], rtol=0, atol=TOL),
                "Condition response frequencies must reproduce the sealed R10 score")
        traces = {key: values[idx] for key, values in activity.items()} if activity is not None else None
        for opponent, name in enumerate(classes):
            if opponent == true:
                continue
            missing = humans[:, opponent] - natives[:, opponent]
            positive = np.maximum(missing, 0.)
            rows.append(dict(
                stimulus_class=classes[true], noise=noise, response_class=name, images=len(idx),
                images_with_opponent_shortfall=int(np.count_nonzero(positive)),
                human_probability=float(human_mean[opponent]), native_R10_probability=float(native_mean[opponent]),
                net_shortfall=float(missing.mean()), mean_positive_same_image_shortfall=float(positive.mean()),
                early_support=rival_support(positive, opponent, sensory[idx], traces, threshold_hz),
            ))
    return sorted(rows, key=lambda row: (-row["net_shortfall"], row["stimulus_class"], row["noise"],
                                         row["response_class"]))


def run(config, output, *, score, bank=None):
    start, cpu = monotonic(), process_time()
    output = Path(output).resolve()
    require(not output.exists(), "Use a fresh diagnostic directory")
    task, objective = config["task"], config["objective"]
    record = read(checked(score))
    checked(objective)
    registered, _, _, pooled = additive.open_lock(Path(objective["path"]))
    require(record["task"] == task and record["registration"] == registered == objective
            and record["repeats"] == 10 and record["complete_coverage"] is True
            and record.get("bank") == bank, "Diagnostic requires the matching sealed actual R10 score")
    trials = additive.fixed.old.trials(pooled["trials"])
    spec, identities, target, _ = additive.fixed.pooled_spec(pooled, task, trials)
    require(record["original_observations"] == len(target.rows), "Original cohort coverage differs")
    certificate = config.get("t11_reference") if bank is None else None
    bank_path = checked(bank) if bank else None
    arms, reference_endpoints = paired_banks(
        bank_path, checked(certificate) if certificate else None, spec, identities, task, 10)

    old, plan, portable, input_review = builder.archive(task)
    evidence, gain_hz = portable["input_evidence"], float(portable["gain_hz"])
    sensory = early_input(evidence, gain_hz)
    n, k = len(identities), target.k
    human = np.zeros((n, k + 2), dtype=float)
    for row in trials[task]:
        require(row["valid_choice"] is True and 0 <= row["choice_vision"] < k,
                "Complete original human choice observations required for the descriptive frequencies")
        human[int(row["vision_sample_index"]), row["choice_vision"]] += 1.
    require(np.array_equal(human.sum(axis=1), np.full(n, 20.)), "Expected the original twenty choices per image")
    human /= 20.
    threshold = spec["matched_conditions"]["threshold_hz"]
    source = {"reference": reference_groups(plan, input_review)}
    if bank:
        source["candidate"] = candidate_groups(read(bank_path), task)
    comparisons = {}
    for arm, endpoints in arms.items():
        if source[arm] is None:
            activity = None
            raw_bindings = []
        else:
            activity, raw_bindings = activity_groups(source[arm], evidence, endpoints, gain_hz=gain_hz, k=k)
        model = native_responses(endpoints, n, k)
        rows = compare(identities, spec["classes"], record["arms"][arm]["conditions"], human, model,
                       sensory, activity, threshold)
        comparisons[arm] = dict(
            actual_choice_repeats_per_image=10, activity_repeat=0 if activity is not None else None,
            early_activity_available=activity is not None, raw_activity_artifacts=raw_bindings,
            unavailable_reason=None if activity is not None else "Historical R1 receipt does not bind population traces",
            rival_shortfalls=rows,
        )
    return save_new(output / "report.json", dict(
        schema=SCHEMA, status="verified_descriptive_rival_comparison", task=task, objective=objective,
        score=score, candidate_bank=bank, reference_endpoints=reference_endpoints, reference_certificate=certificate,
        scope=additive.fixed.old.SCOPE, images=n, human_observations=len(target.rows),
        original_human_trials_binding=pooled["trials"], raw_human_rows_in_output=False,
        input_review=old["input_review"], native_input_plan=old["plan"], input_gain_hz=gain_hz,
        early_window_ms=[ONSET * DT, END * DT], causal_rate_window_ms=CAUSAL_MS,
        selective_population_size=POOL_SIZE, registered_readout_rate_hz=threshold,
        presentations="The fixed physical window can include activity after an early decision.",
        interpretation=(
            "Compare the same stimuli, with each image weighted by its positive human minus model rival frequency. "
            "Sensory Hz is the delivered Poisson rate. Population Hz is measured from R0 spike counts. "
            "A readout-rate crossing alone does not establish a decision. Low input rank is consistent with "
            "weak delivered support. Loss of a leading input rank in population rates flags a transfer discrepancy "
            "in R0. This fixed-window descriptive comparison estimates neither a causal effect nor R10 activity."
        ),
        fitter_or_selection_changed=False, new_neural_paths=0,
        source=bind(__file__), comparisons=comparisons,
        wall_seconds=monotonic() - start, process_seconds=process_time() - cpu,
    ))
