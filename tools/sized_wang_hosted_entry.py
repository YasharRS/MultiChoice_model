"""Fit a sized Wang circuit using the frozen sensory and behavioral target."""

from itertools import combinations
import json
import math
from pathlib import Path
from shutil import disk_usage
import time

import numpy as np

from behavioral.pilot.common import read, sha
from behavioral.research.final_wang_native import require
from tools import continuous_wang_hosted_loop as search
from tools import final_wang_kaggle_objective as objective
from tools.final_wang_kaggle_entry import scoring_record
from tools.final_wang_kaggle_gpu import NativeRunner, coverage, digest
from tools.final_wang_kaggle_loop import OUTCOMES, R1, R3, R10, write
from tools.final_wang_kaggle_plots import write_figures
from tools.propose_final_wang_fit import circuit


SCHEMA = "sized_wang_fit_v1"
GEOMETRY_SCHEMA = "sized_wang_native_geometry_v1"
BASELINE_SCHEMA = "sized_wang_measured_reference_v1"
REFERENCE_FIELDS = frozenset(("reference_arms", "reference_repeats", "reference_neural_intervals_R10",
                              "repeat_variability_guide", "warm_start_measurements", "measured_R1_history"))
PRESERVED_FIELDS = ("index", "source_id", "label", "noise_level", "repeat", "expected_slot")


def input_contract(code):
    size_file = code / "sized_fit.json"
    config = read(size_file)
    target = read(code / "objective_summary.json")
    objective.checked_target(target)
    task = target["task"]
    center = circuit(config["center"]).to_dict()
    total = config["total_neurons"]
    require(config["schema"] == SCHEMA and config["task"] == task and "origin" in config
            and type(total) is int and total > 2000 and not (REFERENCE_FIELDS & set(target)),
            "Use one explicit larger circuit and a human-only frozen behavioral target")
    expected = dict(schema=GEOMETRY_SCHEMA, task=task, total_neurons=total, center=center)
    geometry = read(code / "base_job.json")["geometry"]
    require(geometry == dict(expected, geometry_sha256=digest(expected)),
            "Sized fitting contract and native geometry differ")
    policy = read(code / "hosted_study.json")
    require(policy["schema"] == "continuous_wang_hosted_study_v1" and policy["task"] == task
            and policy["registration_sha256"] == target["registration_sha256"]
            and set(policy["search"]) <= {"reservations", "nominal_observations", "archived_R3_resolved"}
            and not any(policy["search"].values()), "Prior trial history cannot seed a different Wang geometry")
    plan = read(code / "paired_plan.json")["repeats"]
    coverage(plan, task)
    streams = {(rep["repeat"], item["index"]): (item, rep["seed"])
               for rep in plan for batch in rep["batches"] for item in batch}
    return config, geometry, target, streams, sha(size_file)


def verify_rows(rows, streams, geometry, tier):
    by_path = {}
    for row in rows:
        key = row["repeat"], row["index"]
        require(key in streams and key not in by_path and row["repeat"] in tier
                and type(row["repeat"]) is int and type(row["index"]) is int,
                "Native rows have a duplicate or unregistered image and repeat")
        frozen, seed = streams[key]
        require(all(row[field] == frozen[field] for field in PRESERVED_FIELDS)
                and type(row["native_seed"]) is int and row["native_seed"] == seed
                and type(row["slot"]) is int and row["slot"] == frozen["expected_slot"]
                and type(row["total_neurons"]) is int and row["total_neurons"] == geometry["total_neurons"]
                and row["geometry_sha256"] == geometry["geometry_sha256"],
                "Native row changed its frozen image, seed, slot or sized geometry")
        by_path[key] = row
    require(set(by_path) == {key for key in streams if key[0] in tier},
            "The exact full-corpus physical repeat grid is required")
    return [by_path[key] for key in sorted(by_path)]


def build_reference(target, rows):
    """Derive every reference quantity from newly measured matched center rows."""
    single = {str(rep): objective.native_arm(target, [row for row in rows if row["repeat"] == rep], [rep])
              for rep in R10}
    pools = {"1": single["0"]}
    for tier in (R3, R10):
        pools[str(len(tier))] = objective.native_arm(target, [row for row in rows if row["repeat"] in tier], tier)
    # A missing continuous endpoint cannot be silently imputed into the R1 guide.
    missing = dict(repeats=[int(rep) for rep, arm in single.items() if arm["objective"] is None],
                   tiers=[int(tier) for tier, arm in pools.items() if arm["objective"] is None])
    if any(missing.values()):
        return None, missing
    samples = [dict(J=arm["objective"]["J"], **{k: arm["metrics"][k] for k in objective.CHOICE_GUARDS})
               for arm in single.values()]
    require(all(math.isfinite(row[key]) for row in samples for key in OUTCOMES),
            "Measured center guide must use finite per-repeat results")
    differences = {key: float(np.quantile([abs(a[key] - b[key]) for a, b in combinations(samples, 2)], .90))
                   for key in OUTCOMES}
    bound = dict(target, reference_arms=pools, reference_repeats=single, repeat_variability_guide=differences)
    bound["reference_neural_intervals_R10"] = objective.neural_intervals(bound, rows, len(R10))
    return bound, missing


def establish_output(output, identity):
    output.mkdir(parents=True, exist_ok=True)
    path = output / "source_identity.json"
    if path.is_file():
        require(read(path) == identity, "Resume only with the same sized geometry and private capsule")
    else:
        require(not any(output.iterdir()), "A nonempty resume folder needs its exact sized source identity")
        write(path, identity)


def load_release(output, identity):
    release = output / "release_sha256.json"
    if not release.is_file():
        return None
    inventory = read(release)
    report = read(output / "final_result.json")
    require(report["accepted"] is True and report["identity"] == identity
            and {"final_result.json", "optimized_wang_parameters.json", "center_reference.json"} <= set(inventory)
            and all((output / name).resolve().is_relative_to(output) and sha(output / name) == fingerprint
                    for name, fingerprint in inventory.items()), "Saved single sized result failed verification")
    return report


def center_failure(output, identity, status, detail):
    report = dict(status=status, accepted=False, recommended=None, identity=identity, J=None, evidence=detail)
    write(output / "center_refusal.json", report)
    write(output / "progress.json", report)
    return report


def center_accepts(score):
    """Identical paired reference by definition, with the original margins and image-blind comparison."""
    return (score["reference_acceptance_thresholds_met"] is True
            and all(score["endpoints_within_pooled_human_margins"].values())
            and all(score["matched_reference_choice_guards"].values())
            and score["joint_better_than"]["no_image"] is True)


def center_result(task, package_sha256, center, score):
    return dict(schema=search.SCHEMA, task=task, incarnation=package_sha256, status="accepted", accepted=True,
                selection=dict(kind="verified_sized_center", parameters=center), recommended="sized_center",
                locked_R10_report=score, reference_R10_report=score, archived_R1_count=0, R1_waves=[],
                R3=[], R10_attempts=[], optimizer_started=False,
                recommendation_reason="The sized center meets the original human margins and beats the image-blind control",
                fit_scope="descriptive_same_human_cohort", RT_scored=False, used_raw_human_data=False)


def run(code, output, *, deadline, package_sha256):
    code, output = Path(code).resolve(), Path(output).resolve()
    config, geometry, human_target, streams, config_sha = input_contract(code)
    task, center = config["task"], geometry["center"]
    identity = dict(task=task, package_sha256=package_sha256, objective=human_target["registration_sha256"],
                    total_neurons=geometry["total_neurons"], geometry_sha256=geometry["geometry_sha256"],
                    sized_fit_sha256=config_sha, center=center)
    establish_output(output, identity)
    if existing := load_release(output, identity):
        return existing
    refusal = output / "center_refusal.json"
    if refusal.is_file():
        report = read(refusal)
        require(report["identity"] == identity and report["accepted"] is False and report["J"] is None,
                "Saved scientific refusal belongs to another sized study")
        return report
    progress = output / "progress.json"
    write(progress, dict(status="checking_gpu", task=task, total_neurons=identity["total_neurons"]))

    def before(parameters, tier, stage="evaluating"):
        if time.monotonic() >= deadline - 60 or disk_usage(output).free < 512 * 2**20:
            raise TimeoutError("Resume the exact sized checkpoint before running another native tier")
        write(progress, dict(status=stage, task=task, total_neurons=identity["total_neurons"],
                             parameters=parameters, repeat_ids=list(tier)))

    try:
        before(center, R10, "measuring_sized_center")
        with NativeRunner(code, output / "native", deadline) as native:
            measured = native.run(center, R10)
            if measured is None:
                return center_failure(output, identity, "sized_center_nominal_control_failed",
                                      "The native sized center failed the unchanged blank or preferred-input controls.")
            baseline_rows = verify_rows(measured, streams, geometry, R10)
            target, missing = build_reference(human_target, baseline_rows)
            if target is None:
                return center_failure(output, identity, "sized_center_objective_unavailable", missing)
            baseline = scoring_record(target, center, R10, None, reference=True)
            first = scoring_record(target, center, R1, None, reference=True)
            center_receipt = output / "center_reference.json"
            reference = dict(schema=BASELINE_SCHEMA, identity=identity, native_rows_sha256=digest(baseline_rows),
                             repeat_ids=list(R10), native_paths=len(baseline_rows), same_sized_geometry=True,
                             reference_R1=first, reference_R10=baseline,
                             reference_arms=target["reference_arms"], reference_repeats=target["reference_repeats"],
                             repeat_variability_guide=target["repeat_variability_guide"],
                             reference_neural_intervals_R10=target["reference_neural_intervals_R10"])
            if center_receipt.is_file():
                require(read(center_receipt) == reference, "Saved sized reference differs from verified native cache")
            else:
                write(center_receipt, reference)
            print(json.dumps(dict(task=task, status="sized_center_R10_measured", J=baseline["J"],
                                  total_neurons=identity["total_neurons"])), flush=True)
            if center_accepts(baseline):
                result = center_result(task, package_sha256, center, baseline)
                selected, plotted = center, None
            else:
                def evaluate(parameters, tier):
                    raw = native.run(parameters, tier)
                    rows = verify_rows(raw, streams, geometry, tier) if raw is not None else None
                    score = scoring_record(target, parameters, tier, rows)
                    message = dict(task=task, total_neurons=identity["total_neurons"], repeat_ids=list(tier),
                                   parameters=parameters, status=score["status"], J=score["J"])
                    write(progress, message)
                    print(json.dumps(message), flush=True)
                    return score

                result = search.run(task=task, incarnation=package_sha256, initial_center=center,
                                    initial_measurements=[dict(parameters=center, score=first)],
                                    evaluate=evaluate, work=output / "optimization", baseline_R10=baseline,
                                    guide=target["repeat_variability_guide"], before_evaluate=before,
                                    nominal_observations=[dict(parameters=center, passed=True)])
                require(result["accepted"] is True and result["recommended"] == "locked_candidate",
                        "Only an accepted exact paired R10 can produce fitted output")
                selected = result["selection"]["parameters"]
                raw = native.run(selected, R10)
                require(raw is not None, "Accepted sized R10 paths must still pass the native controls")
                plotted = verify_rows(raw, streams, geometry, R10)
                require(scoring_record(target, selected, R10, plotted) == result["locked_R10_report"],
                        "The final resized R10 score no longer matches its verified caches")
                result["optimizer_started"] = True
    except TimeoutError:
        write(progress, dict(status="paused_checkpoint", task=task, total_neurons=identity["total_neurons"]))
        raise

    figures = write_figures(target, plotted, result, output / "figures")
    reported = result["locked_R10_report"]
    report = dict(result, resized_geometry=geometry, identity=identity, origin=config["origin"],
                  recommended_wang_parameters=selected, selected_wang_parameters=selected,
                  recommended_R10_report=reported, package_sha256=package_sha256,
                  figures=figures, objective_registration_sha256=human_target["registration_sha256"],
                  measured_center_R1_count=1, seeded_R1_geometry_count=int(result["optimizer_started"]),
                  reused_legacy_geometry_costs=0)
    write(output / "optimized_wang_parameters.json", selected)
    write(output / "final_result.json", report)
    write(progress, dict(status=result["status"], task=task, accepted=True, J=reported["J"],
                         total_neurons=identity["total_neurons"]))
    write(output / "release_sha256.json", {
        p.relative_to(output).as_posix(): sha(p) for p in output.rglob("*") if p.is_file()
        and (p.parent == output / "figures" or p.parent == output) and p.name != "release_sha256.json"
    })
    return report
