"""Register, evaluate and confirm full four-choice Conv3/Wang fit candidates."""

from argparse import ArgumentParser
from collections import defaultdict
from dataclasses import fields, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import ndtr
from scipy.stats import qmc

from behavioral.research import joint_conv3_wang_native as contract
from decision.synaptic_precision import SynapticCircuit
from tools.build_joint_conv3_wang_native import build
from tools.fit_k4_joint_connector import DEFAULT_OUTPUT
from tools.kaggle_parallel_vision import now, state_lock, write_json
from tools.propose_joint_conv3_wang_wave import METRICS
from tools.run_joint_conv3_wang_wave import PANEL, RECORD, ROOT, bound
from tools.review_joint_conv3_wang_goal import review, screen_identity
from tools.protected_kinetic_api import bind, read


TASK = "4class"
W0 = contract.reference_parameters(TASK)
FIELDS = tuple(field.name for field in fields(SynapticCircuit))
CENTER = np.array([getattr(W0, name) for name in FIELDS])
HALF_RANGES = np.array([.06, .018, 9., .003, .025, .55, .06, .30, .15, .33, .10])
TOL = 1e-12
POINTS = (
    dict(w_plus=1.6018430709838867, inhibition_scale=1.003597936630249,
         nmda_conductance_scale=1.0058903527259826),
    dict(tau_nmda_ms=110.00000000000001, nmda_conductance_scale=1/1.1, gaba_decay_ms=4.699999999999999),
    dict(w_plus=1.621, inhibition_scale=.999, tau_nmda_ms=96., background_scale=1.0002,
         selective_recurrence_scale=.998, excitatory_tau_ms=19.96, nmda_conductance_scale=1.024,
         inhibitory_tau_ms=9.98, ampa_decay_ms=2.015, gaba_decay_ms=4.97, sensory_event_scale=1.025),
    dict(w_plus=1.609, inhibition_scale=1.007, tau_nmda_ms=104., background_scale=.9998,
         selective_recurrence_scale=1.005, excitatory_tau_ms=20.07, nmda_conductance_scale=.982,
         inhibitory_tau_ms=10.04, ampa_decay_ms=1.977, gaba_decay_ms=5.08, sensory_event_scale=1.045),
)


def local_circuit(coordinates):
    values = CENTER + HALF_RANGES * coordinates
    return SynapticCircuit(**dict(zip(FIELDS, map(float, values), strict=True))).to_dict()


def settings(registration, points, accounts, phase, execution_name):
    start = datetime.now(timezone.utc)
    accounts = tuple(accounts)
    require = contract.require
    require(len(points) == len(accounts) and len(set(accounts)) == len(accounts), "One setting per distinct account")
    require(len(accounts) > 0, "Select at least one account")
    execution = RECORD.with_name(execution_name)
    manifest = DEFAULT_OUTPUT / execution.with_suffix(".json").name
    with state_lock(manifest):
        if manifest.exists():
            raise FileExistsError(manifest)
        rows = []
        for i, (point, account) in enumerate(zip(points, accounts, strict=True)):
            connector_ref, circuit = point["connector"], point["circuit"]
            stamp = (start + timedelta(seconds=i)).strftime("%Y%m%dt%H%M%Sz")
            prep = build(PANEL, bound(connector_ref), TASK, account, stamp, None, point.get("native_mix", 1.),
                         fitted_circuit=circuit)
            rows.append(dict(point, account=account, preparation=prep))
        write_json(manifest, dict(
            schema="k4_joint_conv3_wang_fit_wave_v1", phase=phase, registration=registration, source=bind(__file__),
            selection_scope="same 120-image native screening panel and fixed discovery-calibrated scoring",
            native_neuron_count=2000, modeled_circuit_fields=FIELDS,
            adaptive_bounds={name: [float(x-d), float(x+d)] for name, x, d in zip(FIELDS,CENTER,HALF_RANGES,strict=True)},
            native_run_capacity=len(rows), points=rows, planned_execution=str(execution), recorded_at=now(),
        ))
    return dict(registration=bind(manifest), execution=str(execution), points=rows)


def first_wave(accounts):
    path = DEFAULT_OUTPUT / "connectors.json"
    source = read(path)
    primary, secondary = source["connectors"][::-1]
    points = [dict(connector=connector, circuit=replace(W0, **updates).to_dict())
              for connector, updates in zip((primary, primary, secondary, primary), POINTS, strict=True)]
    return settings(bind(path), points, accounts, "initial", "execution_k4_joint_full_wave1.json")


def observations(executions):
    measured, waiting, technical = review(executions)
    attempts = defaultdict(list)
    for result in measured:
        prep = read(bound(result["preparation"]))
        if prep["task"] != TASK or "fitted_circuit" not in prep:
            continue
        score = read(bound(result["score"]))
        info = dict(result, circuit=prep["fitted_circuit"], improvements=0)
        if score["status"] == "measured_joint_objectives":
            choice = score["native_choice"]
            gains = score["normalized_gain"]
            easy = {name: [] for name in ("reference", "candidate")}
            for noise in (.68, .74):
                groups = [r["accuracy"] for r in choice["group_responses"] if r["noise"] == noise]
                for name in easy:
                    easy[name].append(float(np.mean([r[name] for r in groups])))
            easy_held = all(c + TOL >= r for r, c in zip(easy["reference"], easy["candidate"], strict=True))
            focal = choice["focal"]
            guarded = easy_held and score["guards"]["easy_accuracy_error"] and score["guards"]["focal_directions"]
            info.update(normalized_gains=gains, improvements=sum(x > TOL for x in gains.values()),
                        easy_accuracy_held=easy_held, easy_accuracy=easy, focal=focal, user_guards_satisfied=guarded,
                        qualified=result["all_five_improved"],
                        timeout_change=choice["metrics"]["candidate"]["timeout_fraction"]
                                       - choice["metrics"]["reference"]["timeout_fraction"])
        attempts[result["phase"], result["variant"]].append(info)
    selected = {}
    for key, group in attempts.items():
        if len(group) > 1:
            contract.require(len({screen_identity(row["preparation"]) for row in group}) == 1,
                             "Conflicting scientific settings under the same fitted variant")
        selected[key] = min(group, key=lambda row: read(bound(row["score"]))["recorded_at"])
    rows = list(selected.values())
    complete = [row for row in rows if row["phase"] == "screen" and "normalized_gains" in row]
    ranked = sorted(complete, key=rank)
    remaining, different, duplicate = [], [], []
    for group, dest in ((waiting, remaining), (technical, different)):
        for row in group:
            prep = read(bound(row["preparation"]))
            selected_run = selected.get((row["phase"], prep["variant"]))
            if selected_run is None:
                dest.append(row)
            else:
                contract.require(row["phase"] == "screen" and screen_identity(row["preparation"])
                                 == screen_identity(selected_run["preparation"]), "Competing run identity changed")
                duplicate.append(dict(row, equivalent_to=selected_run["preparation"]))
    return dict(candidates=rows, ranking=[r["preparation"]["sha256"] for r in ranked], waiting=remaining,
                technical=different, equivalent_attempts=duplicate)


def rank(point):
    return (not point["qualified"], not point["user_guards_satisfied"],
            -point["min_normalized_gain"], -point["improvements"], point["preparation"]["sha256"])


def encode(circuit, connector_index, native_mix):
    core = (np.array([circuit[name] for name in FIELDS]) - CENTER) / HALF_RANGES
    return np.r_[core, .8 * connector_index, (native_mix-1.)/.45]


def adaptive_points(report, count):
    source = read(DEFAULT_OUTPUT / "connectors.json")
    connector_index = {ref["sha256"]: i for i, ref in enumerate(source["connectors"])}
    rows = [row for row in report["candidates"] if row["phase"] == "screen"]
    observed = [r for r in rows if "normalized_gains" in r]
    if observed:
        reference = observed[0]["errors"]["reference"]
        contract.require(all(row["errors"]["reference"] == reference for row in observed),
                         "Fit observations require the same paired reference and calibration")
    require = contract.require
    require(observed, "At least one measured candidate is required to update the circuit search")
    leader = min(observed, key=rank)
    def coordinates(row):
        return encode(row["circuit"], connector_index[row["connector"]["sha256"]], row["direct_fraction"])

    x = np.array([coordinates(row) for row in observed])
    y = np.array([[row["normalized_gains"][key] for key in METRICS] + [
        min(value["reference_error"] - value["candidate_error"] for value in row["focal"]) / .10,
        min(c-r for r, c in zip(row["easy_accuracy"]["reference"], row["easy_accuracy"]["candidate"], strict=True)) / .08,
        -row["timeout_change"] / .05,
    ] for row in observed])
    # Strong regularization is important with a small number of full simulations.
    # The posterior is a proposal heuristic and never enters the qualification step.
    center = np.clip(coordinates(leader)[:len(FIELDS)], -.8, .8)
    samples = qmc.Sobol(d=len(FIELDS), scramble=True, seed=47).random_base2(8) * 2. - 1.
    local = np.clip(center + .43 * samples, -.9, .9)
    pool = np.concatenate([local, .55 * samples])
    proposed = np.concatenate([np.column_stack((pool, np.full(len(pool), .8*i), np.full(len(pool), shade)))
                               for i in range(len(connector_index)) for shade in (0., -.4, -.8)])
    known = np.array([coordinates(row) for row in rows])
    allowed = cdist(proposed, known).min(axis=1) > .15
    proposed = proposed[allowed]
    anchor_kernel = np.exp(-cdist(x, x, "sqeuclidean") / 2.0)
    system = anchor_kernel + .20 * np.eye(len(x))
    solve = np.linalg.solve(system, y)
    kernel = np.exp(-cdist(proposed, x, "sqeuclidean") / 2.0)
    typical = np.maximum(.12, np.std(y, axis=0))
    means = kernel @ solve
    variance = np.maximum(.10, 1. - np.sum(kernel.T * np.linalg.solve(system, kernel.T), axis=0))
    std = np.sqrt(variance)[:, None] * typical
    objective_means = means[:, :len(METRICS)]
    candidate_prob = ndtr(objective_means / std[:, :len(METRICS)])
    gain = np.log(np.maximum(1e-12, candidate_prob)).sum(axis=1) + .55 * objective_means.min(axis=1)
    gain += .4 * np.clip(means[:, len(METRICS):], -2., 2.).sum(axis=1)
    omitted = np.array([coordinates(row) for row in rows if row["status"] == "nominal_control_ineligible"])
    if omitted.size:
        gain -= .9 * np.exp(-cdist(proposed, omitted, "sqeuclidean") / .4).max(axis=1)
    selected = []
    for _ in range(count):
        i = int(np.argmax(gain))
        choice = proposed[i]
        selected.append(dict(connector=source["connectors"][round(choice[-2]/.8)],
                             circuit=local_circuit(choice[:len(FIELDS)]), native_mix=float(1.+.45*choice[-1]),
                             predicted_min_gain=float(objective_means[i].min()), acquisition=float(gain[i])))
        gain -= .8 * np.exp(-np.linalg.norm(proposed-choice, axis=1)**2 / .4)
        gain[i] = -np.inf
    return selected


def retry_row(execution, variant, account):
    require = contract.require
    wave = read(execution)["waves"]
    original, = [row for item in wave for row in item["jobs"] if read(bound(row["preparation"]))["variant"] == variant]
    saved = read(original["state"])["jobs"][original["job"]]
    error = saved.get("last_error", {})
    refused = (saved["status"] == "PREPARED_NOT_SUBMITTED" and saved.get("version_number") is None
               and error.get("action") == "submit"
               and re.fullmatch(r"Maximum batch GPU session count of [0-9]+ reached\.", error.get("message", "")))
    require(refused or saved["status"] in {"QUEUED", "ERROR", "CANCEL_ACKNOWLEDGED"},
            "Retry requires a queued, failed or explicitly capacity-refused attempt")
    prep = read(bound(original["preparation"]))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dt%H%M%Sz")
    replacement = build(PANEL, bound(prep["rate_package"]), TASK, account, stamp, variant,
                        prep["direct_fraction"], prep["direct_gain"], fitted_circuit=prep["fitted_circuit"])
    require(screen_identity(original["preparation"]) == screen_identity(replacement),
            "Retry must keep the same source manifest, exact rates and native plan")
    return replacement, RECORD.with_name(f"execution_k4_joint_full_retry_{variant}.json")


def summarize(paths, output):
    data = observations(paths)
    screen = [row for row in data["candidates"] if row["phase"] == "screen"]
    confirmations = [row for row in data["candidates"] if row["phase"] == "confirm"]
    nominations = [row for row in screen if row.get("qualified")]
    data.update(schema="k4_joint_conv3_wang_fit_review_v1", recorded_at=now(),
                chosen_screen_count=len(screen), measured_all_five_screen_count=len(nominations),
                confirmations_completed=len(confirmations),
                eligible_screens=[row["preparation"] for row in nominations],
                jointly_improved_confirmations=[row["score"] for row in confirmations
                                                if row.get("qualified") and row.get("user_guards_satisfied")])
    with state_lock(output):
        write_json(output, data)
    return data


def launch(paths, execution):
    # The registered Windows Kaggle credentials and SDK are on host Python; the
    # local numeric environment intentionally provides the fitting dependencies.
    candidates = [Path.home() / "AppData/Local/Programs/Python/Python313/python.exe", shutil.which("python")]
    for candidate in candidates:
        if candidate and Path(candidate).is_file() and subprocess.run(
            [str(candidate), "-B", "-c", "import kagglesdk"], cwd=ROOT, capture_output=True,
        ).returncode == 0:
            break
    else:
        raise RuntimeError("No host Python with the Kaggle SDK was found")
    run = subprocess.run(
        [str(candidate), "-B", "-X", "utf8", "-m", "tools.run_joint_conv3_wang_wave",
         "--record", str(execution), *map(str, paths)], cwd=ROOT,
    )
    return run.returncode


def main():
    parser = ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for action in ("start", "adapt", "confirm"):
        sub = actions.add_parser(action)
        sub.add_argument("--account", action="append", required=True)
        if action != "start":
            sub.add_argument("executions", nargs="+", type=Path)
        if action == "adapt":
            sub.add_argument("--wave", type=int, choices=(2, 3), default=2)
        if action == "confirm":
            sub.add_argument("--variant", help="Confirm this specific measured five-endpoint candidate")
    inspect = actions.add_parser("review")
    inspect.add_argument("executions", nargs="+", type=Path)
    retry = actions.add_parser("retry")
    retry.add_argument("execution", type=Path)
    retry.add_argument("variant")
    retry.add_argument("account")
    args = parser.parse_args()
    if args.action == "retry":
        prepared, execution = retry_row(args.execution.resolve(strict=True), args.variant, args.account)
        print(f"Identical setting registered in {execution}", flush=True)
        return launch([bound(prepared)], execution)
    if args.action == "start":
        result = first_wave(args.account)
    else:
        path = DEFAULT_OUTPUT / "native_review.json"
        data = summarize(args.executions, path)
        if args.action == "review":
            print(path, flush=True)
            return 0
        if args.action == "confirm":
            if len(args.account) != 1:
                parser.error("Assign one account to the disjoint confirmation")
            choices = [row for row in data["candidates"] if row["phase"] == "screen" and row.get("qualified")
                       and (args.variant is None or row["variant"] == args.variant)]
            if not choices:
                parser.error("The requested screen must improve all five endpoints before confirmation")
            selected = min(choices, key=rank)
            execution = RECORD.with_name(f"execution_confirm_k4_joint_full_{selected['variant']}.json")
            if execution.exists():
                row, = read(execution)["waves"][0]["jobs"]
                path = bound(row["preparation"])
                if read(path)["selected_screen_preparation"] != selected["preparation"]:
                    raise ValueError("The existing confirmation belongs to a different measured screen")
                print(f"Resuming independent R3 {path}", flush=True)
                return launch([path], execution)
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dt%H%M%Sz")
            prepared = build(PANEL, bound(selected["connector"]), TASK, args.account[0], stamp, None,
                             phase="confirm", selected_preparation=bound(selected["preparation"]),
                             qualification=bound(selected["score"]))
            print(f"Registered independent R3 {prepared['path']}", flush=True)
            return launch([bound(prepared)], execution)
        points = adaptive_points(data, len(args.account))
        evidence = path.with_name(f"adaptive_wave{args.wave}_observations.json")
        with state_lock(evidence):
            if evidence.exists():
                raise FileExistsError(evidence)
            write_json(evidence, data)
        result = settings(bind(evidence), points, args.account, "adaptive",
                          f"execution_k4_joint_full_wave{args.wave}.json")
    print(f"Registered {len(result['points'])} full-Wang candidates in {result['registration']['path']}", flush=True)
    return launch([bound(row["preparation"]) for row in result["points"]], Path(result["execution"]))


if __name__ == "__main__":
    raise SystemExit(main())
