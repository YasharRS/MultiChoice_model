"""End-to-end entry point of the two user-started Kaggle notebooks."""

import json
from pathlib import Path
from shutil import disk_usage
import time

from behavioral.pilot.common import read, sha, write
from behavioral.research.final_wang_native import incumbent, require
from tools import final_wang_kaggle_loop as search
from tools import final_wang_kaggle_objective as objective
from tools.final_wang_kaggle_gpu import NativeRunner


def scoring_record(target, parameters, tier, rows, *, reference=False):
    status = dict(task=target["task"], parameters=parameters, repeat_ids=list(tier))
    repeats = len(tier)
    if rows is None and not reference:
        return dict(status, J=None, complete_coverage=False, actual_native_objective=False,
                    native_controls_eligible=False, status="native_control_ineligible")
    if reference:
        result = objective.score_reference(target, repeats)
        result.update(complete_coverage=True, actual_native_objective=True,
                      guard_deltas=dict.fromkeys(objective.CHOICE_GUARDS, 0.0),
                      matched_reference_choice_guards=dict.fromkeys(objective.CHOICE_GUARDS, True))
        result["joint_better_than"]["reference"] = False
    elif tier == search.R3:
        paired = objective.paired_R3(target, rows)
        result = paired["pooled_score"]
        result["per_repeat_J_delta"] = [r["paired_J_delta"] for r in paired["per_repeat_comparisons"]]
    else:
        result = objective.score(target, rows, repeats)
    return dict(result, **status, native_controls_eligible=True,
                native_paths=target["images"] * repeats, reference_J=result["arms"]["reference"]["objective"]["J"],
                no_image_J=result["arms"]["no_image"]["objective"]["J"])


def run(code, output, *, deadline, package_sha256):
    code, output = Path(code).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    target = read(code / "objective_summary.json")
    task = target["task"]
    protocol = read(code / "hosted_study.json")
    require(protocol["task"] == task and target["registration_sha256"] == protocol["registration_sha256"],
            "Mismatched target and frozen study")
    binding = output / "source_identity.json"
    identity = dict(task=task, package_sha256=package_sha256, objective=target["registration_sha256"])
    if binding.is_file():
        require(read(binding) == identity, "Use checkpoints made with this exact input package")
    else:
        require(not any(output.iterdir()), "Resume folder needs the exact source identity")
        write(binding, identity)

    phase = output / "progress.json"
    center = incumbent(task).to_dict()
    reference = scoring_record(target, center, search.R10, None, reference=True)
    initial = [dict(parameters=m["parameters"], score={k: m[k] for k in ("J", "guard_deltas")})
               for m in target["warm_start_measurements"]]
    write(phase, dict(status="checking_gpu", task=task))

    def before(parameters, tier):
        if time.monotonic() >= deadline - 60 or disk_usage(output).free < 512 * 2**20:
            raise TimeoutError("Checkpoint preserved before exhausting this Kaggle session")
        write(phase, dict(status="evaluating", task=task, parameters=parameters, repeat_ids=list(tier)))

    with NativeRunner(code, output / "native", deadline) as native:
        def evaluate(parameters, tier):
            rows = native.run(parameters, tier)
            result = scoring_record(target, parameters, tier, rows)
            print(json.dumps({k: result[k] for k in ("parameters", "repeat_ids", "J", "status")}),
                  flush=True)
            return result

        result = search.run(task=task, incarnation=package_sha256, initial_center=center,
                            initial_measurements=initial, evaluate=evaluate, work=output / "optimization",
                            guide=target["repeat_variability_guide"], baseline_R10=reference,
                            **protocol["search"], before_evaluate=before)
        candidate = result["locked_R10_report"]
        native_rows = (native.run(result["selection"]["parameters"], search.R10)
                       if result["selection"]["kind"] != "frozen_reference"
                       and candidate["actual_native_objective"] else None)

    from tools.final_wang_kaggle_plots import write_figures

    figures = write_figures(target, native_rows, result, output / "figures")
    selected = result["selection"]["parameters"]
    recommended = selected if result["recommended"] == "locked_candidate" else center
    reported = result["locked_R10_report"] if result["recommended"] == "locked_candidate" else reference
    report = dict(result, recommended_wang_parameters=recommended, selected_wang_parameters=selected,
                  recommended_R10_report=reported, package_sha256=package_sha256, figures=figures)
    write(output / "optimized_wang_parameters.json", recommended)
    write(output / "final_result.json", report)
    write(phase, dict(status=result["status"], task=task, J=reported["J"], accepted=result["accepted"],
                      recommended=result["recommended"]))
    lines = [f"# {task} Wang full-corpus descriptive fit", "",
             f"Status: {result['status']}", f"Reported R10 model: {result['recommended']}",
             f"Total cost J: {reported['J']:.6f}", f"Paired frozen reference J: {reference['J']:.6f}", "",
             f"Stimuli: {target['images']}. Observations: {target['observations']}.",
             "The objective uses choices, accuracy, decision time and confidence for the same cohort.",
             "", "## Human–human margins on the reported result", ""]
    lines.extend(f"- {name}: {'within' if passed else 'outside'}"
                 for name, passed in reported["endpoints_within_pooled_human_margins"].items())
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write(output / "release_sha256.json",
          {p.relative_to(output).as_posix(): sha(p) for p in output.rglob("*")
           if p.is_file() and (p.parent == output / "figures" or p.parent == output)
           and p.name != "release_sha256.json"})
    return report
