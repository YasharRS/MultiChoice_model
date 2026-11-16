"""Run the complete measured Wang optimization in one private notebook per task."""

import json
from pathlib import Path
from shutil import disk_usage
import time

from behavioral.pilot.common import read, sha, write
from behavioral.research.final_wang_native import incumbent, require
from tools import continuous_wang_hosted_loop as search
from tools import final_wang_kaggle_objective as objective
from tools.final_wang_kaggle_entry import scoring_record
from tools.final_wang_kaggle_gpu import NativeRunner
from tools.final_wang_kaggle_loop import R10
from tools.final_wang_kaggle_plots import write_figures


def run(code, output, *, deadline, package_sha256):
    code, output = Path(code).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    target = read(code / "objective_summary.json")
    protocol = read(code / "hosted_study.json")
    task = target["task"]
    require(protocol["schema"] == "continuous_wang_hosted_study_v1"
            and protocol["task"] == task and target["registration_sha256"] == protocol["registration_sha256"],
            "The notebook input and fixed scoring contract differ")

    binding = output / "source_identity.json"
    identity = dict(task=task, package_sha256=package_sha256, objective=target["registration_sha256"])
    if binding.is_file():
        require(read(binding) == identity, "Resume with the exact source and objective package")
    else:
        require(not any(output.iterdir()), "A nonempty resume folder needs a source identity")
        write(binding, identity)

    final = output / "final_result.json"
    release = output / "release_sha256.json"
    if release.is_file():
        report = read(final)
        inventory = read(release)
        require(report["accepted"] is True and report["package_sha256"] == package_sha256
                and {"final_result.json", "optimized_wang_parameters.json"} <= set(inventory)
                and all(path.resolve().is_relative_to(output) and sha(path) == inventory[name]
                        for name in inventory for path in (output / name,)),
                "Saved accepted output failed verification")
        return report

    phase = output / "progress.json"
    center = incumbent(task).to_dict()
    reference = scoring_record(target, center, R10, None, reference=True)
    write(phase, dict(status="checking_gpu", task=task))

    def before(parameters, tier):
        if time.monotonic() >= deadline - 60 or disk_usage(output).free < 512 * 2**20:
            raise TimeoutError("The session or working storage limit is near. Resume the saved checkpoint.")
        write(phase, dict(status="evaluating", task=task, parameters=parameters, repeat_ids=list(tier)))

    try:
        with NativeRunner(code, output / "native", deadline) as native:
            def evaluate(parameters, tier):
                rows = native.run(parameters, tier)
                result = scoring_record(target, parameters, tier, rows)
                progress = dict(task=task, parameters=parameters, repeat_ids=list(tier), J=result["J"],
                                status=result["status"])
                write(phase, progress)
                print(json.dumps(progress), flush=True)
                return result

            result = search.run(task=task, incarnation=package_sha256, initial_center=center,
                                initial_measurements=target["warm_start_measurements"],
                                evaluate=evaluate, work=output / "optimization",
                                guide=target["repeat_variability_guide"], baseline_R10=reference,
                                before_evaluate=before, **protocol["search"])
            require(result["accepted"] is True and result["recommended"] == "locked_candidate",
                    "Delivery requires an accepted exact paired R10 result")
            selected = result["selection"]["parameters"]
            reported = result["locked_R10_report"]
            rows = native.run(selected, R10)
    except TimeoutError:
        write(phase, dict(status="paused_checkpoint", task=task))
        raise

    figures = write_figures(target, rows, result, output / "figures")
    report = dict(result, recommended_wang_parameters=selected, selected_wang_parameters=selected,
                  recommended_R10_report=reported, package_sha256=package_sha256, figures=figures,
                  score_scope="private aggregate class-by-noise, full cohort",
                  objective_registration_sha256=target["registration_sha256"])
    write(output / "optimized_wang_parameters.json", selected)
    write(final, report)
    write(phase, dict(status=result["status"], task=task, J=reported["J"], accepted=True))
    write(release,
          {p.relative_to(output).as_posix(): sha(p) for p in output.rglob("*")
           if p.is_file() and (p.parent == output / "figures" or p.parent == output)
           and p.name != "release_sha256.json"})
    return report
