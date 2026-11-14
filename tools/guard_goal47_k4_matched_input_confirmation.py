"""Release a matched-total K4 R3 only after a guarded native TRAIN result."""

from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import numpy as np

from tools import guard_goal47_k4_connector_confirmation as prior
from tools import run_goal47_k4_matched_input_total as screen
from tools.collect_joint_conv3_wang_native import check_preparation
from tools.compare_goal38_sensory_reporting import save_new
from tools.kaggle_parallel_vision import now


review, pre, builder = screen.review, screen.pre, screen.builder


def qualification(result):
    details = result["review"]
    choice = details.get("measured_choice") or {}
    return (result["status"] == "scored_actual_choice_screen"
            and result["native_screen_qualifies"] is True
            and details["qualifies_for_disjoint_R3"] is True
            and details["original_images"] == details["native_data_paths"] == 120
            and details["actual_repeats_per_image"] == 1
            and choice["screen_qualified"] and choice["beats_no_image"]
            and choice["choice_loss_relative_reduction"] > 0
            and all(choice["guards"].values())
            and not result["held_outcomes_read"])


def screen_release():
    score_ref = pre.bind(screen.CHOICE)
    result = pre.read(pre.checked(score_ref))
    pre.require(qualification(result), "Disjoint R3 requires guarded improvement on the original native screen")
    package = pre.read(screen.OUTPUT / "preparation.json")
    execution = pre.read(pre.checked(result["execution"]))
    row, = [r for wave in execution["waves"] for r in wave["jobs"]]
    prep_ref = package["preparation"]
    controller = pre.read(row["controller"])
    pre.require(row["preparation"] == prep_ref and row["manifest"] == package["jobs_manifest"]
                and result["design"] == package["registration"]
                and result["review"]["controller"] == pre.bind(row["controller"])
                and result["review"]["bank"] == controller["bank"],
                "Screen score and authorized exact v1 controller differ")
    p = Path(prep_ref["path"]).resolve(strict=True)
    preparation, _, job, _ = check_preparation(p, prep_ref["sha256"])
    old = pre.read(pre.checked(result["design"]))
    plan, rates = screen.plan_and_rates()
    pre.require({key: old[key] for key in plan} == plan
                and preparation["rate_package"] == package["connector"]
                and preparation["panel"] == plan["panel"] and preparation["phase"] == "screen"
                and preparation["variant"] == "w0" and not job["changed_parameters"],
                "Only the verified fixed-W0 matched-total input can advance")
    with np.load(pre.checked(old["rates"]), allow_pickle=False) as z:
        pre.require(set(z.files) == rates.keys(), "The protected rate program has different fields")
        for name, expected in rates.items():
            np.testing.assert_array_equal(z[name], expected)
    return row, preparation, old["panel"], score_ref, package["connector"], result


def prepare(account, stamp):
    row, old, panel, score_ref, connector, _ = screen_release()

    def selected_screen(screen_path, score_path, task, panel_path, connector_path):
        pre.require(pre.bind(screen_path) == row["preparation"] and pre.bind(score_path) == score_ref
                    and task == "4class" and pre.bind(panel_path) == panel
                    and pre.bind(connector_path) == connector, "Confirm the exact screened rates and circuit")
        return old

    with patch.object(builder, "selected_screen", selected_screen):
        candidate = builder.build(Path(panel["path"]), Path(connector["path"]), "4class", account, stamp,
                                  "w0", phase="confirm", selected_preparation=Path(row["preparation"]["path"]),
                                  qualification=screen.CHOICE)
    prep = pre.read(pre.checked(candidate))
    pre.require(prep["candidate_paths"] == 360 and prep["missing_reference_paths"] == 0,
                "All 120 disjoint stimuli require three actual matched paths")
    print(save_new(screen.OUTPUT / "R3_preparation.json", dict(
        status="prepared_not_submitted", screen_qualification=score_ref, preparation=candidate,
        disjoint_images=120, actual_repeats_planned=3, new_native_paths_planned=360,
        no_held_outcomes_read=True, recorded_at=now())))


def score(execution):
    row, _, panel, score_ref, _, result = screen_release()
    pre.require(score_ref == pre.bind(screen.CHOICE), "Screen qualification changed")
    with patch.object(prior, "screen_release", return_value=(row, {"panel": panel}, result)), \
         patch.object(prior, "SCREEN", screen.CHOICE):
        outcome = prior.score(execution.resolve(strict=True))
    print(save_new(screen.OUTPUT / "R3_actual_choice_score.json", outcome | dict(
        screen_qualification=score_ref, no_fit_accepted=True, held_outcomes_read=False, recorded_at=now())))


def main():
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    p = modes.add_parser("prepare")
    p.add_argument("--account", choices=builder.ACCOUNTS, required=True)
    p.add_argument("--stamp", required=True)
    modes.add_parser("score").add_argument("--execution", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.account, args.stamp)
    else:
        score(args.execution)


if __name__ == "__main__":
    main()
