"""Prepare and advance the object-held selective Conv3 to Wang experiment."""

import argparse
import json
import os
from pathlib import Path
import sys
import time

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

BRANCH = Path(__file__).resolve().parents[1]
if str(BRANCH) not in sys.path:
    sys.path.insert(0, str(BRANCH))

from behavioral.research import selective_wang_search as search
from behavioral.research.selective_conv3_pools import (
    MAX_RATE_HZ, expanded_pool_candidates, expanded_sizes, scoring_device, visual_pool_candidates,
)
from behavioral.research.selective_wang_calibration import schedule_with_gaussian
from behavioral.research.selective_wang_native_jobs import collect_evaluation, evaluation_failures
from behavioral.research.selective_wang_prepare import load_task, prepare_expansion, prepare_fold
from behavioral.research.selective_wang_report import descriptive_report, held_report


TASKS = ("3class", "4class")
FIXED = dict(gain=1., recurrence=1., inhibition=1., sigma_hz=0.)
GAUSSIAN_LEVELS = (2., 4., 8.)
SCHEMA = "selective_conv3_wang_v2"


def runtime(workspace, data_project):
    """Reuse the existing local research runner and its pinned native backend."""
    import behavioral.research

    sys.path.insert(0, str(workspace / "tools"))
    backend = data_project / "Multichoice_goal38_restart" / "behavioral" / "research"
    if not (backend / "joint_conv3_wang_native.py").is_file():
        raise FileNotFoundError(f"Existing native Wang runtime is missing: {backend}")
    if str(backend) not in behavioral.research.__path__:
        behavioral.research.__path__.append(str(backend))
    import fit_joint_conv3_wang

    return fit_joint_conv3_wang


def freeze(legacy, path, value):
    if path.is_file():
        if legacy.common.read(path) != value:
            raise ValueError(f"Saved experiment state no longer matches {path}")
    else:
        legacy.write_json(path, value)
    return value


def screen_indices(split):
    return sorted(split["train_panel"] + split["validation_panel"])


def inner_indices(split):
    return split["train"] + split["validation"]


def physical_rates(array, ids):
    chosen = array[ids]
    return bool(np.isfinite(chosen).all() and (chosen >= 0).all() and (chosen <= MAX_RATE_HZ).all())


def arm(legacy, task, rates, params, seed, ids):
    # Full shape preserves paired innovations by physical image without exposing held rates in an inner request.
    scope = np.zeros_like(rates)
    scope[ids] = rates[ids]
    return (schedule_with_gaussian(scope, params["gain"], params.get("sigma_hz", 0.), seed),
            legacy.circuit(task, params["recurrence"], params["inhibition"]))


def settings(point, sigma=0.):
    return dict(search.parameters(point["unit"]), sigma_hz=sigma)


def metric(legacy, task, data, split, margins, reference, native, name):
    if (not legacy.expanded_controls(native, name)
            or not legacy.eligible(native, name, int(task[0]), baseline=reference)):
        return None, "native_control_infeasible"
    # Use the same observer and margins as the established joint-fit's native screen.
    from joint_fit_metrics import score

    outputs = {"reference": legacy.endpoints(reference, "reference"), "joint": legacy.endpoints(native, name)}
    value = score(task, data.rows, data.human, outputs, "reference", "joint", split["train_panel"],
                  split["validation_panel"], margins=margins, focal=legacy.FOCAL[task])
    complete = value["complete"] and value["objective"] is not None and all(
        value["guards"].get(key) is not None for key in search.GUARDS)
    receipt = {key: value[key] for key in ("objective", "guards", "arms", "deltas")}
    if not complete:
        receipt["objective"] = None
    return receipt, "measured" if complete else "incomplete"


def reuse_reference(legacy, source_run, out, job):
    path = out / "jobs" / job / "result.json"
    old = source_run / "jobs" / job
    if path.exists() or not (old / "request.json").is_file():
        return
    request = legacy.common.read(path.with_name("request.json"))
    old_request = legacy.common.read(old / "request.json")
    if {k: v for k, v in request.items() if k != "rates_sha256"} != {
            k: v for k, v in old_request.items() if k != "rates_sha256"}:
        return
    if old_request["rates_sha256"] != legacy.common.digest(old / "rates.npz"):
        raise ValueError("The matching reference rate archive has changed")
    previous = legacy.result(source_run, job)
    proof = (previous or {}).get("verified_counts_receipt", {})
    receipt_path = Path(proof.get("path", ""))
    if (previous and previous.get("backend") == "brian2cuda_population_exact"
            and legacy.expanded_controls(previous, "reference") and receipt_path.is_file()
            and legacy.common.digest(receipt_path) == proof.get("sha256")):
        legacy.write_json(path, previous)


def frozen_reference(legacy, data, source_run, out, task, split):
    jobs = (None, {"reference_check": "expanded nominal bank"})
    ids = screen_indices(split)
    for binding in jobs:
        job = legacy.queue(out, task, ids, legacy.SCREEN_SEED,
                           {"reference": arm(legacy, task, data.baseline, FIXED, legacy.SCREEN_SEED[0], ids)},
                           "reference", binding=binding)
        reuse_reference(legacy, source_run, out, job)
        result = legacy.result(out, job)
        if result is None:
            status = "reference_failed" if legacy.technical_failure(out, job) else "reference_pending"
            return job, None, status
        if legacy.expanded_controls(result, "reference"):
            if legacy.eligible(result, "reference", int(task[0])):
                return job, result, None
            return job, None, "reference_controls_failed"
    return job, None, "reference_controls_failed"


def screen(legacy, data, out, task, split, margins, identity, rates, reference, folder):
    path = folder / "screen.json"
    if path.is_file():
        value = legacy.common.read(path)
        if value["binding"] != identity:
            raise ValueError("Native screen belongs to different prepared inputs")
        return value
    ids = screen_indices(split)
    arms = {}
    measurements = {}
    for key, schedules in sorted(rates.items()):
        if physical_rates(schedules["normalized"], inner_indices(split)):
            arms[key] = arm(legacy, task, schedules["normalized"], FIXED, legacy.SCREEN_SEED[0], ids)
        else:
            measurements[key] = dict(status="physical_infeasible", measurement=None)
    job = None
    if arms:
        job = legacy.queue(out, task, ids, legacy.SCREEN_SEED, arms, "search",
                           binding=dict(kind="selective_screen", preparation=identity))
        result = legacy.result(out, job)
        if result is None and not legacy.technical_failure(out, job):
            return dict(status="pending", job=job)
        for key in arms:
            value, status = (metric(legacy, task, data, split, margins, reference, result, key)
                             if result else (None, "technical_failure"))
            measurements[key] = dict(status=status, measurement=value)
    value = dict(status="complete", job=job, binding=identity, candidates=measurements)
    legacy.write_json(path, value)
    return value


def candidate_order(key, candidates, measured):
    return (*search.objective_key(measured[key]["measurement"]), sum(candidates[key]["sizes"]), key)


def enqueue_points(legacy, out, task, split, rates, binding, points):
    ids = screen_indices(split)
    inner = inner_indices(split)
    arms = {}
    for index, point in enumerate(points):
        name = f"point{index:02d}"
        point["measurement"] = None
        params = settings(point, binding["sigma_hz"])
        if physical_rates(rates * params["gain"], inner):
            arms[name] = arm(legacy, task, rates, params, legacy.SCREEN_SEED[0], ids)
            point.update(status="pending", arm=name)
        else:
            point.update(status="physical_infeasible")
    if arms:
        job = legacy.queue(out, task, ids, legacy.SCREEN_SEED, arms, "search",
                           binding=dict(trial=binding, points=[point["key"] for point in points]))
        for point in points:
            if point["status"] == "pending":
                point["job"] = job


def refit(legacy, data, out, task, split, margins, reference, rates, binding, path, measured, *, diagnostic=False):
    seed = 20261115 + int(task[0]) * 100 + split["fold"]
    if path.is_file():
        state = legacy.common.read(path)
        if state["binding"] != binding:
            raise ValueError("A saved search belongs to different rates or objects")
        if state["complete"]:
            return state
    else:
        points = [dict(unit=unit, key=search.digest(unit), method="Sobol") for unit in search.sobol(seed)]
        enqueue_points(legacy, out, task, split, rates, binding, points)
        state = dict(binding=binding, points=points, ax=None, complete=False)

    jobs = {}
    for point in state["points"]:
        if point["status"] != "pending":
            continue
        job = point["job"]
        if job not in jobs:
            jobs[job] = legacy.result(out, job)
        result = jobs[job]
        if result is not None:
            point["measurement"], point["status"] = metric(legacy, task, data, split, margins, reference,
                                                          result, point["arm"])
        elif legacy.technical_failure(out, job):
            point.update(status="technical_failure", measurement=None)
    if not any(point["status"] == "pending" for point in state["points"]):
        proposals, snapshot = search.ask(state["points"], seed, 2, state["ax"])
        state["ax"] = snapshot
        if proposals:
            enqueue_points(legacy, out, task, split, rates, binding, proposals)
            state["points"].extend(proposals)
        else:
            valid = [p for p in state["points"] if p["status"] == "measured"]
            if not diagnostic:
                valid = [p for p in valid if not search.objective_key(p["measurement"])[0]]
            if measured is not None and measured["objective"] is not None:
                if diagnostic or not search.objective_key(measured)[0]:
                    valid.append(dict(key="fixed", unit=[.5] * 3, measurement=measured, status="measured"))
            winner = min(valid, key=lambda p: (*search.objective_key(p["measurement"]),
                                               p["key"] != "fixed", p["key"]), default=None)
            state.update(complete=True, winner=winner)
    legacy.write_json(path, state)
    return state


def improvement(measurement):
    return (not search.objective_key(measurement)[0]
            and measurement["objective"] < measurement["arms"]["reference"]["objective"])


def model_order(model, candidates):
    return (*search.objective_key(model["fit"]["measurement"]), sum(candidates[model["candidate"]]["sizes"]),
            model["candidate"], model["sigma_hz"])


def best_model(models, candidates):
    return min((model for model in models if model is not None),
               key=lambda model: model_order(model, candidates), default=None)


def fit_model(legacy, data, out, task, split, margins, reference, rates, identity, folder, key, sigma,
              measurement=None, mode="normalized"):
    binding = dict(preparation=identity, candidate=key, normalization=mode, sigma_hz=sigma)
    path = folder / key / f"{mode}-{int(sigma)}hz" / "search.json"
    state = refit(legacy, data, out, task, split, margins, reference, rates[key][mode], binding,
                  path, measurement, diagnostic=True)
    winner = state.get("winner")
    model = None if winner is None else dict(candidate=key, sigma_hz=sigma, fit=winner)
    return state["complete"], model


def score_bank(legacy, data, out, task, split, margins, reference, rates, specs, identity, kind):
    """Score normalized or matched-raw schedules on the specified inner panel only."""
    values = {}
    pending = False
    ids = screen_indices(split)
    for offset in range(0, len(specs), 12):
        batch = specs[offset:offset + 12]
        arms = {}
        for i, (key, params, mode) in enumerate(batch):
            name = f"arm{i:02d}"
            if physical_rates(rates[key][mode] * params["gain"], inner_indices(split)):
                arms[name] = arm(legacy, task, rates[key][mode], params, legacy.SCREEN_SEED[0], ids)
        result = None
        if arms:
            binding = dict(kind=kind, preparation=identity, variants=batch)
            job = legacy.queue(out, task, ids, legacy.SCREEN_SEED, arms, "search",
                               binding=json.loads(json.dumps(binding)))
            result = legacy.result(out, job)
            if result is None and not legacy.technical_failure(out, job):
                pending = True
                continue
        for i, (key, params, _) in enumerate(batch):
            name = f"arm{i:02d}"
            outcome = metric(legacy, task, data, split, margins, reference, result, name)[0] if (
                result and name in arms) else None
            values[key, params["sigma_hz"]] = outcome
    return None if pending else values


def visual_fit(legacy, data, out, task, split, margins, candidates, rates, identity, reference, folder, screened):
    measured = screened["candidates"]
    ordered = sorted((key for key in candidates if measured[key]["status"] == "measured"),
                     key=lambda key: candidate_order(key, candidates, measured))[:2]
    results = [fit_model(legacy, data, out, task, split, margins, reference, rates, identity, folder, key, 0.,
                         measured[key]["measurement"]) for key in ordered]
    if any(not complete for complete, _ in results):
        return False, None
    best = best_model((model for _, model in results), candidates)
    if best is None:
        return True, None
    key, center = best["candidate"], settings(best["fit"])
    knobs = [(key, dict(center, sigma_hz=sigma), "normalized") for sigma in GAUSSIAN_LEVELS]
    values = score_bank(legacy, data, out, task, split, margins, reference, rates, knobs, identity, "visual_gaussian")
    if values is None:
        return False, None
    better = [(sigma, value) for (_, sigma), value in values.items() if improvement(value)
              and search.objective_key(value) < search.objective_key(best["fit"]["measurement"])]
    if not better:
        return True, best
    sigma, value = min(better, key=lambda pair: (pair[1]["objective"], pair[0]))
    # The fixed fallback is only valid at the actual settings where it was measured.
    complete, noisy = fit_model(legacy, data, out, task, split, margins, reference, rates, identity, folder, key, sigma)
    if not complete:
        return False, None
    fallback = dict(candidate=key, sigma_hz=sigma, fit=dict(best["fit"], measurement=value))
    return True, best_model((best, noisy, fallback), candidates)


def smoke_split(legacy, rows, task, split):
    used = {rows[i]["source_id"].rsplit("-", 2)[0] for i in split["train_panel"]}
    available = [i for i in split["train"] if rows[i]["source_id"].rsplit("-", 2)[0] not in used]
    probe = legacy.panel(rows, available, int(task[0]), (split["fold"], "selective-expansion"))
    return dict(split, validation_panel=probe, validation=[])


def expanded_fit(legacy, data, source_run, out, task, split, margins, candidates, rates, identity, reference,
                 folder, visual, device):
    smoke = smoke_split(legacy, data.rows, task, split)
    _, smoke_reference, blocked = frozen_reference(legacy, data, source_run, out, task, smoke)
    if smoke_reference is None:
        return blocked, None
    labels = [r["label"] for r in data.rows]
    noise = [r["noise_level"] for r in data.rows]
    train = split["train"]
    target = np.full((len(data.rows), int(task[0])), np.nan)
    target[train] = data.human[train, :, :int(task[0])].mean(axis=1)
    incumbent = tuple(map(tuple, candidates[visual["candidate"]]["pools"])) if visual else None
    center = settings(visual["fit"]) if visual else FIXED
    seen = {tuple(map(tuple, meta["pools"])) for meta in candidates.values()}
    tested = []
    previous_best = None
    stale = 0
    for size in expanded_sizes(data.first_bin, labels, noise, train, data.prior):
        preparation = dict(preparation=identity, target_size=size,
                           incumbent_sha256=search.digest(incumbent), seen_sha256=search.digest(sorted(seen)))
        variants, inputs = prepare_expansion(legacy, data, folder / "expansion" / str(size), train, preparation,
            lambda: expanded_pool_candidates(data.first_bin, labels, noise, train, data.prior, target,
                                               incumbent=incumbent, size=size, device=device, seen=seen))
        if not variants:
            continue
        candidates.update(variants)
        rates.update(inputs)
        seen.update(tuple(map(tuple, meta["pools"])) for meta in variants.values())
        knobs = [(key, dict(center, sigma_hz=sigma), "normalized") for key in variants for sigma in GAUSSIAN_LEVELS]
        values = score_bank(legacy, data, out, task, smoke, margins, smoke_reference, rates, knobs, preparation,
                            "expanded_train")
        if values is None:
            return "expanded_smoke_pending", None
        measured = [dict(candidate=key, sigma_hz=sigma, measurement=value) for (key, sigma), value in values.items()
                    if value is not None and value["objective"] is not None]
        freeze(legacy, folder / "expansion" / str(size) / "measurements.json", measured)
        tested.extend(measured)
        winner = min((item for item in measured if improvement(item["measurement"])),
                     key=lambda item: (item["measurement"]["objective"], item["candidate"], item["sigma_hz"]), default=None)
        if winner and (previous_best is None or winner["measurement"]["objective"] < previous_best):
            previous_best = winner["measurement"]["objective"]
            incumbent = tuple(map(tuple, candidates[winner["candidate"]]["pools"]))
            stale = 0
        else:
            stale += 1
        if stale >= 2 and size >= 256:
            break
    ordered = sorted(tested, key=lambda item: (*search.objective_key(item["measurement"]),
                                               sum(candidates[item["candidate"]]["sizes"]),
                                               item["candidate"], item["sigma_hz"]))
    distinct = {}
    for item in ordered:
        distinct.setdefault(item["candidate"], item)
    top = list(distinct.values())[:2]
    fits = [fit_model(legacy, data, out, task, split, margins, reference, rates, identity, folder,
                      item["candidate"], item["sigma_hz"]) for item in top]
    if any(not complete for complete, _ in fits):
        return "expanded_refit_pending", None
    return None, best_model((model for _, model in fits), candidates)


def selected_arms(legacy, data, source_run, out, task, split, margins, candidates, rates, identity, reference,
                  folder, screened, device):
    complete, visual = visual_fit(legacy, data, out, task, split, margins, candidates, rates, identity,
                                  reference, folder, screened)
    if not complete:
        return None, "visual_refit_pending"
    expanded = None
    if split.get("descriptive") or visual is None or not improvement(visual["fit"]["measurement"]):
        status, expanded = expanded_fit(legacy, data, source_run, out, task, split, margins, candidates, rates,
                                        identity, reference, folder, visual, device)
        if status:
            return None, status
    final = best_model((visual, expanded), candidates)
    raw_fit = None
    if final:
        key, sigma = final["candidate"], final["sigma_hz"]
        complete, raw = fit_model(legacy, data, out, task, split, margins, reference, rates, identity, folder,
                                  key, sigma, mode="raw")
        if not complete:
            return None, "raw_refit_pending"
        raw_fit = raw
    return dict(visual=visual, expanded=expanded, final=final, raw_fit=raw_fit,
                qualified_inner=bool(final and improvement(final["fit"]["measurement"]))), None


def evaluation(legacy, data, out, task, split, rates, selection, folder):
    inputs = {"reference": data.baseline}
    configured = {"reference": dict(candidate=None, normalization=None, parameters=FIXED)}

    def add(name, key, mode, parameters):
        configured[name] = dict(candidate=key, normalization=mode, parameters=parameters)
        inputs[name] = rates[key][mode]

    for family, prefix in (("visual", "visual"), ("expanded", "expanded_normalized"),
                           ("final", "final_normalized")):
        model = selection[family]
        if model is None:
            continue
        key, sigma = model["candidate"], model["sigma_hz"]
        add(f"{prefix}_fixed", key, "normalized", dict(FIXED, sigma_hz=sigma))
        add(f"{prefix}_refit", key, "normalized", settings(model["fit"], sigma))
    final = selection["final"]
    if final:
        key, sigma = final["candidate"], final["sigma_hz"]
        add("final_raw_fixed", key, "raw", dict(FIXED, sigma_hz=sigma))
        if selection["raw_fit"]:
            add("final_raw_refit", key, "raw", settings(selection["raw_fit"]["fit"], sigma))
        add("final_without_gaussian", key, "normalized", settings(final["fit"]))
    frozen = freeze(legacy, folder / "selection.json", dict(configured=configured, **selection))

    # Physical eligibility at outer evaluation is checked only after selection is frozen.
    unavailable = {name: "held_physical_rate_bound" for name, schedule in inputs.items()
                   if not physical_rates(schedule * configured[name]["parameters"]["gain"], split["held"])}
    if "reference" in unavailable:
        raise ValueError("Reference violates the physical input domain on held images")
    aliases, keys = {}, {}
    for logical, schedule in inputs.items():
        if logical in unavailable:
            continue
        digest = search.digest(dict(rate=legacy.rates_digest(schedule), parameters=configured[logical]["parameters"]))
        aliases[logical] = keys.setdefault(digest, logical)
    binding = dict(contract=SCHEMA, fold=split["fold"], selection_sha256=search.digest(frozen))
    if split.get("descriptive"):
        binding["mode"] = "descriptive"

    def queue(seed, indices, phase):
        native = {name: arm(legacy, task, inputs[name], configured[name]["parameters"], seed, indices)
                  for name in sorted(set(aliases.values()))}
        return legacy.queue(out, task, indices, [seed], native, phase, binding=binding)

    calibration_seed = legacy.FEEDBACK_SEEDS[0]
    calibration = queue(calibration_seed, split["train_panel"], "calibration")
    held = [queue(seed, split["held"], "held") for seed in legacy.SEEDS]
    return freeze(legacy, folder / "evaluation.json", dict(calibration_job=calibration, held_jobs=held,
                  aliases=aliases, binding=binding, calibration_seeds=[calibration_seed], unavailable=unavailable))


def preview_rates(rates, split):
    result = {}
    for key, variants in rates.items():
        result[key] = {}
        for mode, schedule in variants.items():
            selected = schedule[split["train"]]
            result[key][mode] = dict(percentiles_hz=np.percentile(selected, [0, 50, 95, 99, 100], axis=(0, 1)).T.tolist(),
                                     percentiles=[0, 50, 95, 99, 100], max_native_hz=MAX_RATE_HZ,
                                     inner_max_hz=float(schedule[inner_indices(split)].max()))
    return result


def run_fold(legacy, data, source_run, out, task, fold, prepare_only, device):
    split, margins, candidates, rates, identity = prepare_fold(legacy, data, source_run, out, task, fold, device=device)
    folder = out / task / f"fold-{fold}"
    return run_prepared(legacy, data, source_run, out, task, split, margins, candidates, rates, identity, folder,
                        prepare_only, device)


def run_prepared(legacy, data, source_run, out, task, split, margins, candidates, rates, identity, folder,
                 prepare_only, device):
    fold = split["fold"]
    freeze(legacy, folder / "rate_preview.json", dict(task=task, fold=fold, candidates=candidates,
           rates=preview_rates(rates, split), partition="full archive" if split.get("descriptive") else "inner training",
           provenance=identity))
    if prepare_only:
        return dict(status="prepared"), None
    job, reference, status = frozen_reference(legacy, data, source_run, out, task, split)
    if status:
        return dict(status=status, job=job), None
    screened = screen(legacy, data, out, task, split, margins, identity, rates, reference, folder)
    if screened["status"] != "complete":
        return dict(status="screen_pending", job=screened["job"]), None
    selection, status = selected_arms(legacy, data, source_run, out, task, split, margins, candidates, rates,
                                     identity, reference, folder, screened, device)
    if status:
        return dict(status=status), None
    receipt = evaluation(legacy, data, out, task, split, rates, selection, folder)
    paths = collect_evaluation(legacy, out, receipt, split, legacy.SEEDS, task=task)
    if paths is None:
        failures = evaluation_failures(legacy, out, receipt)
        return dict(status="evaluation_failed" if failures else "evaluation_pending", failures=failures), None
    selection = legacy.common.read(folder / "selection.json")
    selected = {name: candidates[config["candidate"]] for name, config in selection["configured"].items()
                if config["candidate"] is not None}
    return dict(status="complete"), dict(fold=fold, split=split, margins=margins, paths=paths,
                  selection=dict(models=selection, memberships=selected, evaluation_unavailable=receipt["unavailable"]))


def run_descriptive(legacy, data, project, source_run, out, task, prepare_only, device):
    folder = out / task / "full-archive"
    rows, k = data.rows, int(task[0])
    all_rows = list(range(len(rows)))
    calibration = legacy.panel(rows, all_rows, k, (task, "descriptive-calibration"))
    objects = {rows[i]["source_id"].rsplit("-", 2)[0] for i in calibration}
    available = [i for i in all_rows if rows[i]["source_id"].rsplit("-", 2)[0] not in objects]
    score_panel = legacy.panel(rows, available, k, (task, "descriptive-selection"))
    split = dict(fold=0, descriptive=True, train=all_rows, validation=[], train_panel=calibration,
                 validation_panel=score_panel, held=all_rows, score=all_rows)
    protocol = folder / "split.json"
    if protocol.is_file():
        saved = legacy.common.read(protocol)
        if saved["split"] != split or saved["source"] != data.identity:
            raise ValueError("Descriptive experiment belongs to a different archive")
        margins = saved["margins"]
    else:
        margins = legacy.training_margins(project, task, rows, all_rows)
        freeze(legacy, protocol, dict(split=split, source=data.identity, margins=margins))
    identity = dict(data.identity, contract=SCHEMA, mode="descriptive", split_sha256=search.digest(split),
                    runner_sha256=legacy.common.digest(Path(__file__)))
    candidates, rates = prepare_expansion(legacy, data, folder / "preparation", all_rows, identity,
        lambda: visual_pool_candidates(data.first_bin, [r["label"] for r in rows],
                                       [r["noise_level"] for r in rows], all_rows, data.prior))
    return run_prepared(legacy, data, source_run, out, task, split, margins, candidates, rates, identity, folder,
                        prepare_only, device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--data-project", type=Path, required=True)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--pool-file", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--task", choices=TASKS, nargs="+", default=TASKS)
    parser.add_argument("--fold", type=int, choices=range(5), nargs="+", default=range(5))
    parser.add_argument("--prepare-only", action="store_true", help="Stop after saving pool and rate previews")
    parser.add_argument("--selection-device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--descriptive", action="store_true", help="Separate in-sample fit on the full original archive")
    parser.add_argument("--watch", action="store_true", help="Advance as verified Wang results arrive")
    args = parser.parse_args()
    workspace, project, source_run, pool_file, out = (getattr(args, key).resolve() for key in
                  ("workspace", "data_project", "source_run", "pool_file", "out"))
    if out == source_run or out.is_relative_to(source_run) or source_run.is_relative_to(out):
        parser.error("Use a separate output directory outside the pinned source run")
    if args.descriptive:
        out /= "descriptive"
    legacy = runtime(workspace, project)
    device = scoring_device(args.selection_device)
    inputs = {task: load_task(legacy, project, source_run, pool_file, task) for task in dict.fromkeys(args.task)}
    folds = sorted(set(args.fold))
    while True:
        status = {}
        for task, data in inputs.items():
            completed = []
            status[task] = {}
            if args.descriptive:
                progress, result = run_descriptive(legacy, data, project, source_run, out, task, args.prepare_only,
                                                   device)
                status[task]["full_archive"] = progress
                report_path = out / task / "descriptive_comparison.json"
                if result and not report_path.is_file():
                    paths = {name: [row for row in values if row["seed"] in legacy.SEEDS]
                             for name, values in result["paths"].items()}
                    report = descriptive_report(task, data.rows, data.human, paths, result["split"], result["margins"],
                                                seeds=legacy.SEEDS, selection=result["selection"])
                    legacy.write_json(report_path, report)
                continue
            for fold in folds:
                progress, result = run_fold(legacy, data, source_run, out, task, fold, args.prepare_only, device)
                status[task][str(fold)] = progress
                if result:
                    completed.append(result)
            if len(completed) == 5:
                report_path = out / task / "held_comparison.json"
                if not report_path.is_file():
                    report = held_report(task, data.rows, data.human, completed, seeds=legacy.SEEDS,
                                         primary="final_normalized_refit")
                    report["all_folds_qualified_on_inner"] = all(
                        fold["selection"]["models"]["qualified_inner"] for fold in completed)
                    report["improved"] &= report["all_folds_qualified_on_inner"]
                    report["reference_circuit"] = ("Historical human-tuned t11 (shared starting circuit)"
                                                   if task == "3class" else "Frozen W0")
                    report["reference_scope"] = ("The K3 t11 dynamics were previously tuned on part of this archive. "
                                                 "The new selective pools, rate scaling and report observers are fold-local.")
                    legacy.write_json(report_path, report)
        legacy.write_json(out / "status.json", status)
        print(json.dumps(dict(selection_device=device, folds=status), allow_nan=False), flush=True)
        pending = any(row["status"].endswith("_pending") for task in status.values() for row in task.values())
        if args.prepare_only or not args.watch or not pending:
            return
        time.sleep(10)


if __name__ == "__main__":
    main()
