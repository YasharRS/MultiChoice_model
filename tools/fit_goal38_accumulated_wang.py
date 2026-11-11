"""Fit a causal accumulated-spike decision rule on the verified original Wang R10 bank."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import time

from tools.compare_goal38_sensory_reporting import save_new
from tools.validate_goal38_reporting_folds import CONTEXTS, TASKS, WORK, checked, inputs, load_registration, new_path, partition, require
import numpy as np

from behavioral.pilot.observation import balanced_weights, choice_matrix, make_native
from behavioral.research.accumulated_readout import DWELL_MS, ONSET_MS, STEP_MS, WINDOW_MS, accumulate, background_boundary, decide
from behavioral.research.control_eligibility import preferred_response
from behavioral.research.pooled_confidence_support import fit_parametric
from behavioral.research.pooled_observation import fit_staged, make_target, score
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read, sha
from tools.replay_goal38_fixed_reporting_repeats import Archive
from tools.score_goal38_descriptive_native import NORM_KEYS, choice_only, joint, no_image


SCHEMA = "goal38_accumulated_actual_wang_readout_v1"
GATES = (250, 500, 750)
MULTIPLIERS = (1., 1.25, 1.5)
WATCHDOG = 30
TOL = 1e-12
CHOICE_GUARDS = ("choice_jsd", "accuracy_mae", "max_response_bias", "tie_fraction", "timeout_fraction")


def register(state_path, output):
    state = read(state_path)
    review = read(checked(state["clock_attribution_review"]))
    prior = state["original_fold_registration"]
    plan = load_registration(checked(prior), prior["sha256"])
    require(review["status"] == "independently_verified_clock_attribution" and review["new_simulation_paths"] == 0
            and review["choice_metrics_replayed"] == 160, "Verified matched-clock evidence required")
    tasks = {}
    for task in TASKS:
        ref = state["original_fold_TRAIN_locks"][task]
        a = read(checked(ref))
        require(a["registration"] == prior and a["task"] == task and not a["held_outcomes_used"],
                "Mismatched original native archive proof")
        fixed = state["clock_attribution_runs"]["fixed_clock_wang"]["tasks"][task]["TRAIN_lock"]
        fixed_source = read(checked(fixed))
        require(fixed_source["task"] == task and fixed_source["status"] == "locked_fixed_clock_TRAIN",
                "Expected independently scored full-window Wang control")
        tasks[task] = dict(original_archive_proof=ref, fixed_clock_cache=fixed_source["fixed_clock_cache"],
                           original_observer=plan["tasks"][task]["observer"])
    sources = [bind(p) for p in (Path(__file__), Path(accumulate.__code__.co_filename), Path(fit_staged.__code__.co_filename),
                                 Path(fit_parametric.__code__.co_filename), Path(partition.__code__.co_filename))]
    return save_new(new_path(output), dict(schema=SCHEMA, status="locked_before_native_screen", sources=sources,
        clock_attribution=state["clock_attribution_review"], original_plan=prior, tasks=tasks, recorded_at=now(),
        exposures_ms=GATES, boundary_multipliers=MULTIPLIERS, elapsed_cutoff_ms=WINDOW_MS, readout_step_ms=STEP_MS,
        dwell_ms=DWELL_MS, circuit_dt_ms=.1, label_free_boundary="Second-highest background sustained separation, floored at one. "
            "Strict > and one canonical bank of 20 unique background streams. Each task uses its own native controls.",
        decision="Accumulate selective population spikes causally from sensory onset. Require the same unique leading pool and "
                 "count gap divided by sqrt(top two total) above a fixed bound throughout the dwell. At cutoff unresolved equal "
                 "positive leaders are ties and other unresolved paths time out. No simulated responses are added.",
        confidence_signal="Cumulative winner-minus-runner-up mean population rate in Hz at the observed crossing.",
        controls="Background <=1/20 unique and original preferred-control minimum. Use all ten real paths per stimulus. "
                 "Reference is the original actual locked native choice and original ownTRAIN parametric observer.",
        training="Five existing native choice guards against the paired reference, improved normalized choice loss against reference "
                 "and no-image. Up to two qualified rules per context receive matched ownTRAIN observation calibration; select minimum "
                 "five-endpoint joint loss with lower-than-reference TRAIN score. No optimization uses held outcomes.",
        release="Require >=3 of five source TRAIN contexts per task. Use the selected setting in qualifying contexts and the "
                "protected matching reference elsewhere. Individual contexts are not a final single identity.",
        local_attempt_watchdog_seconds=WATCHDOG, max_evaluations_per_attempt=2000,
        new_simulations=0, synthetic_neural_paths=0))


def registered(path, digest):
    d = read(path)
    require(sha(path) == digest and d["schema"] == SCHEMA and d["status"] == "locked_before_native_screen"
            and d["sources"][0] == bind(__file__) and tuple(d["exposures_ms"]) == GATES
            and tuple(d["boundary_multipliers"]) == MULTIPLIERS, "Exact preregistered native readout required")
    for s in d["sources"]:
        checked(s)
    ref = d["original_plan"]
    return d, load_registration(checked(ref), ref["sha256"])


def archive_controls(plan, task, jobs):
    proof = read(checked(plan["native_bank"]))
    task_info, = [x for x in proof["jobs"] if x["task"] == task]
    require(task_info["control_paths_reused_across_shards"] and task_info["independent_background_control_paths"] == 20,
            "Expected one exact set of background streams")
    shard = [x for x in proof["shards"] if x["task"] == task]
    signatures = shard[0]["control_stream_signatures"]
    require({s["ref"] for s in shard} == set(jobs) and all(s["control_stream_signatures"] == signatures for s in shard),
            "Repeated control paths differ")
    ref = sorted(jobs)[0]
    archive = Archive(plan["tasks"][task]["inventories"], jobs, task)
    controls = []
    for number, phase in enumerate(("background_control", "rotating_control")):
        prefix = f"human_outputs/batches/batch_{number:04d}/"
        meta = read(archive.get(ref, prefix + "batch.json"))
        expected = jobs[ref]["native_plan"]["batches"][number]
        require(meta["phase"] == expected["phase"] == phase and meta["items"] == expected["items"]
                and meta["input_window_ms"] == [ONSET_MS, ONSET_MS + WINDOW_MS]
                and meta["valid_slots"] == list(range(20)), "Original control program differs")
        with np.load(archive.get(ref, prefix + "activity.npz"), allow_pickle=False) as z:
            counts, clock = z["pool_counts"], z["time_ms"]
        require(sha256(counts.tobytes()).hexdigest() == signatures[phase], "Original unique control counts differ")
        controls.append((accumulate(counts, clock), meta["items"]))
    background, preferred = controls[0][0], controls[1]
    configs = []
    for gate in GATES:
        low = background_boundary(background, gate)
        for multiplier in MULTIPLIERS:
            boundary = low * multiplier
            n = int(np.count_nonzero(decide(background, gate, boundary)[:, 0] >= 0))
            pref = preferred_response(preferred[1], decide(preferred[0], gate, boundary)[:, 0], int(task[0]))
            configs.append(dict(exposure_ms=gate, boundary_multiplier=multiplier, boundary=boundary,
                                background_unique=n, preferred=pref, control_pass=n <= 1 and pref["eligible"]))
    return configs, archive.used


def collect_paths(native, lock, fixed, configs, task):
    groups = defaultdict(list)
    proof = lock["rehashed_native_files"]
    for i, r in enumerate(native):
        p = r["physical_native_path"]
        require(p["version"] == 1 and p["slot"] == r["slot"] and p["batch"] == r["batch"]
                and p["seed"] == r["native_seed"], "Native path provenance changed")
        groups[p["ref"], p["batch"]].append((i, r))
    output = np.full((len(configs), len(native), 5), np.nan)
    used = {}
    for n, ((ref, batch), members) in enumerate(sorted(groups.items()), 1):
        prefix = f"{ref}/1/human_outputs/batches/batch_{batch:04d}/"
        refs = [proof[prefix + a] for a in ("batch.json", "activity.npz")]
        used.update({prefix + a: b for a, b in zip(("batch.json", "activity.npz"), refs, strict=True)})
        meta = read(checked(refs[0]))
        require(meta["index"] == batch and meta["input_window_ms"] == [ONSET_MS, ONSET_MS + WINDOW_MS],
                "Archived physical window differs")
        with np.load(checked(refs[1]), allow_pickle=False) as z:
            data = accumulate(z["pool_counts"], z["time_ms"])
        idx, slots = [], []
        for i, r in members:
            slot = r["slot"]
            item = meta["items"][slot]
            require(slot in meta["valid_slots"] and meta["native_seed"] == r["native_seed"] and meta["setting"] == r["setting"]
                    and all(item[k] == r[k] for k in ("index", "source_id", "label", "repeat", "noise_level", "expected_slot")),
                    "Native image, repeat or slot changed")
            idx.append(i)
            slots.append(slot)
        terminal = np.column_stack((data.terminal_leader, data.terminal_tie, data.terminal_silent))
        require(np.array_equal(terminal[slots], fixed[idx]), "Independently measured terminal accumulated choice differs")
        for j, c in enumerate(configs):
            output[j, idx] = decide(data, c["exposure_ms"], c["boundary"])[slots]
        if n % 100 == 0 or n == len(groups):
            print(f"{task} accumulated native spikes {n}/{len(groups)} batches", flush=True)
    unique = output[:, :, 0] >= 0
    require(np.isfinite(output[:, :, :3]).all()
            and np.array_equal(np.isfinite(output[:, :, 3:]).all(axis=-1), unique) and np.isnan(output[~unique, 3:]).all()
            and np.array_equal(unique, ~(output[:, :, 1].astype(bool) | output[:, :, 2].astype(bool))),
            "Complete physical decision/rejection data required")
    return output, used


def endpoints(native, values):
    return [dict(row, choice=int(c), tie=bool(t), timeout=bool(o),
                 L_s=None if np.isnan(latency) else float(latency), gap_hz=None if np.isnan(gap) else float(gap))
            for row, (c, t, o, latency, gap) in zip(native, values, strict=True)]


def choice_metrics(target, rows):
    groups, matrix = choice_matrix(rows, target.k, False, balanced_weights(rows, False))
    require(groups == target.groups, "Different native/human condition coverage")
    return choice_only(target, matrix)


def choice_loss(metrics, norms):
    return .5 * (metrics["choice_jsd"] / norms["choice_jsd"] + metrics["accuracy_mae"] / norms["accuracy"])


def old_calibrations(ref):
    previous = read(checked(ref))
    folds = {}
    for row in previous["outer_folds"]:
        a, = [c for c in row["calibrations"] if c["confidence"] == "parametric"]
        require(a["status"] == "converged", "Original matched observer invalid")
        folds[f"{row['grouping']}_{row['fold']}"] = dict(signature=row["train_signature"], calibration=a["calibration"])
    require(len(folds) == 10, "Expected ten original observers")
    return folds


def fit_observer(target, native):
    if not len(native.valid_indices):
        return dict(status="invalid_no_decisions")
    try:
        hist = fit_staged(target, native, "histogram", deadline=time.monotonic()+WATCHDOG, max_nfev=2000)
        if hist["status"] != "converged":
            return dict(status="invalid_histogram", histogram=hist)
        return fit_parametric(target, native, hist, deadline=time.monotonic()+WATCHDOG, max_nfev=2000)
    except (TimeoutError, ValueError) as exc:
        return dict(status="invalid", error=str(exc))


def fit_context(target, norms, base, bank, use, configs, calibration):
    baseline = choice_metrics(target, base)
    reference = score(target, make_native(base, target.k), calibration)
    reference_joint = joint(dict(reference, **baseline), norms)
    null = no_image(target, target)["metrics"]
    controls = []
    for idx, config in enumerate(configs):
        values = bank[idx][use]
        rows = endpoints(base, values)
        m = choice_metrics(target, rows)
        guards = {k: m[k] <= baseline[k] + TOL for k in CHOICE_GUARDS}
        loss = choice_loss(m, norms)
        better = loss + TOL < min(choice_loss(baseline, norms), choice_loss(null, norms))
        controls.append(dict(index=idx, metrics=m, choice_loss=loss, guards=guards,
            label_free_eligible=config["control_pass"], qualified=config["control_pass"] and all(guards.values()) and better,
            mean_neural_latency_s=float(np.nanmean(values[:, 3])) if np.any(values[:, 0] >= 0) else None))
    shortlist = sorted((r for r in controls if r["qualified"]), key=lambda r: (r["choice_loss"], r["index"]))[:2]
    attempts = []
    for choice in shortlist:
        start = time.thread_time()
        idx = choice["index"]
        native = make_native(endpoints(base, bank[idx][use]), target.k)
        fitted = fit_observer(target, native)
        record = dict(index=idx, fit=fitted, process_seconds=time.thread_time()-start, eligible=False)
        if fitted["status"] == "converged":
            m = score(target, native, fitted)
            measured = joint(dict(m, **choice["metrics"]), norms)
            record.update(metrics={k:m[k] for k in NORM_KEYS}, J=measured,
                eligible=measured is not None and measured + TOL < reference_joint
                and not any(r["missing_model_groups"] for r in m["endpoint_errors"].values()))
        attempts.append(record)
    winner = min((x for x in attempts if x["eligible"]), key=lambda x: (x["J"], x["index"]), default=None)
    return dict(reference_choice=baseline, reference={k:reference[k] for k in NORM_KEYS}, reference_J=reference_joint,
        noise_only=null, policies=controls, observer_attempts=attempts,
        selected=None if winner is None else winner["index"])


def screen(registration, digest, task, output):
    lock, plan = registered(registration, digest)
    output = new_path(output)
    output.mkdir()
    started = time.perf_counter()
    with reserve(WORK / "cpu_fit_slots", timeout=30):
        protocol, human, native = inputs(plan, task)
        refs = set(plan["tasks"][task]["refs"])
        jobs = {j["kernel_slug"]: j for j in read(checked(plan["jobs"]))["jobs"] if j["kernel_slug"] in refs}
        native_lock = read(checked(lock["tasks"][task]["original_archive_proof"]))
        with np.load(checked(lock["tasks"][task]["fixed_clock_cache"]), allow_pickle=False) as z:
            fixed = z["outcomes"]
        configs, controls = archive_controls(plan, task, jobs)
        bank, used = collect_paths(native, native_lock, fixed, configs, task)
        cache = output / "decisions.npz"
        np.savez_compressed(cache, decisions=bank)
        observers = old_calibrations(lock["tasks"][task]["original_observer"])
        folds = {}
        selected = {}
        for grouping, number in sorted(CONTEXTS):
            name = f"{grouping}_{number}"
            spec, train, (use, _) = partition(protocol, human, native, grouping, number)
            require(spec["train_signature"] == observers[name]["signature"], "Original observation fold differs")
            norms = dict(spec["norms"], accuracy=spec["accuracy_margin"])
            target = make_target(train, int(task[0]), norms=norms)
            base = [r for r, take in zip(native, use, strict=True) if take]
            result = fit_context(target, norms, base, bank, use, configs, observers[name]["calibration"])
            selected[name] = result["selected"]
            folds[name] = save_new(output / f"{name}.json", dict(result, context=name, train_signature=spec["train_signature"],
                train_native_paths=len(base), train_human_rows=len(train)))
            print(task, name, "qualified", sum(p["qualified"] for p in result["policies"]), "selected", selected[name], flush=True)
    source_selected = sum(v is not None for k, v in selected.items() if k.startswith("source"))
    return save_new(output / "TRAIN_lock.json", dict(schema=SCHEMA, status="sealed_accumulated_TRAIN", task=task,
        registration=bind(registration), folds=folds, decisions=bind(cache), configs=configs,
        control_artifacts=controls, native_artifacts=used, selected=selected, qualified_source_folds=source_selected,
        held_release=source_selected >= 3, held_outcomes_used=False, new_native_simulations=0, wall_seconds=time.perf_counter()-started))


def evaluate(registration, digest, train_path, train_digest, output):
    lock, plan = registered(registration, digest)
    train = read(train_path)
    require(sha(train_path) == train_digest and train["status"] == "sealed_accumulated_TRAIN"
            and train["registration"] == bind(registration) and not train["held_outcomes_used"], "Exact TRAIN selection required")
    task = train["task"]
    result = dict(schema=SCHEMA, task=task, TRAIN_lock=bind(train_path), registration=bind(registration),
                  final_identity_locked=False, goal_complete=False, new_native_simulations=0, recorded_at=now())
    if not train["held_release"]:
        return save_new(new_path(output), dict(result, status="TRAIN_gate_not_met", held_outcomes_scored=False))
    protocol, human, native = inputs(plan, task)
    observers = old_calibrations(lock["tasks"][task]["original_observer"])
    with np.load(checked(train["decisions"]), allow_pickle=False) as z:
        decisions = z["decisions"]
    folds = {}
    for grouping, number in sorted(CONTEXTS):
        key = f"{grouping}_{number}"
        spec, training, (_, use) = partition(protocol, human, native, grouping, number)
        fitted = read(checked(train["folds"][key]))
        require(fitted["train_signature"] == spec["train_signature"] == observers[key]["signature"],
                "Original held evaluation membership differs")
        ids = set(spec["validation_ids"])
        rows = [r for r in human if r[grouping + "_id"] in ids]
        require(len(rows) == spec["validation_rows"], "Original held rows differ")
        norms = dict(spec["norms"], accuracy=spec["accuracy_margin"])
        target = make_target(rows, int(task[0]), norms=norms)
        base = [r for r, take in zip(native, use, strict=True) if take]
        baseline = score(target, make_native(base, target.k), observers[key]["calibration"])
        baseline.update(choice_metrics(target, base))
        selected = fitted["selected"]
        require(selected == train["selected"][key], "The candidate changed after TRAIN")
        if selected is None:
            candidate = baseline
        else:
            opt, = [o for o in fitted["observer_attempts"] if o["index"] == selected and o["eligible"]]
            active = endpoints(base, decisions[selected][use])
            candidate = score(target, make_native(active, target.k), opt["fit"])
            candidate.update(choice_metrics(target, active))
        null = no_image(target, make_target(training, target.k, norms=norms))["metrics"]
        inside = {k: candidate[k] is not None and candidate[k] <= norms[n] for k, n in NORM_KEYS.items()}
        vs_noise = {k: candidate[k] is not None and candidate[k] < null[k] for k in NORM_KEYS}
        guards = {k: candidate[k] <= baseline[k] + TOL for k in CHOICE_GUARDS}
        folds[key] = dict(setting=None if selected is None else train["configs"][selected], reference_fallback=selected is None,
            reference=baseline, candidate=candidate, noise_only=null, inside_limits=inside, better_than_noise=vs_noise,
            held_choice_guards=guards, human_observations=len(rows), actual_neural_paths=len(base))
    return save_new(new_path(output), dict(result, status="paired_held_readout_evaluation", held_outcomes_scored=True, folds=folds))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    reg = stages.add_parser("register")
    reg.add_argument("--state", type=Path, required=True)
    train = stages.add_parser("screen")
    train.add_argument("--task", choices=TASKS, required=True)
    test = stages.add_parser("evaluate")
    test.add_argument("--TRAIN-lock", type=Path, required=True)
    test.add_argument("--TRAIN-sha256", required=True)
    for subparser in (reg, train, test):
        subparser.add_argument("--output", type=Path, required=True)
    for subparser in (train, test):
        subparser.add_argument("--registration", type=Path, required=True)
        subparser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    if args.stage == "register":
        result = register(args.state, args.output)
    elif args.stage == "screen":
        result = screen(args.registration, args.sha256, args.task, args.output)
    else:
        result = evaluate(args.registration, args.sha256, args.TRAIN_lock, args.TRAIN_sha256, args.output)
    print(json.dumps(result))
