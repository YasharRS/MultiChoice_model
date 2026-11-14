"""Prepare and review a disjoint R3 from a qualified Goal47 fixed-W0 screen."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import numpy as np

from tools import review_goal47_joint_choice_screen as original
from tools import review_goal47_k4_connector_pilot as pilot
from tools.compare_goal38_sensory_reporting import save_new
from tools.kaggle_parallel_vision import now


PREFLIGHT = pilot.OUT / "k4_choice_distribution_preflight_01.json"
SCREEN = pilot.OUT / "k4_choice_distribution_score_01.json"
CONFIRMATION_AUDIT = pilot.rates.OUT / "confirmation_stream_audit_01.json"
R3 = (0, 1, 2)


def screen_release():
    row, proof = pilot.verify_input()
    frozen = original.read(PREFLIGHT)
    original.require(all(v == frozen[k] for k,v in proof.items() if k != "date"),
                     "Fixed input preflight changed")
    result = original.read(SCREEN)
    choice = result["review"]["measured_choice"]
    original.require(result["preparation"] == row["preparation"]
                     and result["review"]["controller"] == original.bind(row["controller"])
                     and result["review"]["original_images"] == 120
                     and result["review"]["actual_repeats_per_image"] == 1
                     and result["review"]["qualifies_for_disjoint_R3"]
                     and choice["choice_loss_relative_reduction"] > 0
                     and choice["screen_qualified"] and choice["beats_no_image"]
                     and all(choice["guards"].values()),
                     "Disjoint confirmation needs a genuine guarded improvement in actual choices")
    return row, proof, result


def prepare(account, stamp):
    from tools import build_joint_conv3_wang_native as builder
    from tools.collect_joint_conv3_wang_native import check_preparation

    row, proof, _ = screen_release()
    prep_ref = row["preparation"]
    prep, _, job, _ = check_preparation(original.checked(prep_ref), prep_ref["sha256"])
    screen_ref = original.bind(SCREEN)
    original.require(prep["phase"] == "screen" and prep["variant"] == "w0"
                     and job["changed_parameters"] == [] and prep["rate_package"] == proof["connector"],
                     "Only the verified isolated connector candidate may enter confirmation")

    def fixed_screen(screen, qualification, task, panel, connector):
        original.require(original.bind(screen) == prep_ref and original.bind(qualification) == screen_ref
                         and task == "4class" and original.bind(panel) == proof["panel"]
                         and original.bind(connector) == proof["connector"],
                         "Confirmation must reproduce the exact screened parameters")
        return prep

    with patch.object(builder, "selected_screen", fixed_screen):
        prepared = builder.build(original.checked(proof["panel"]), pilot.CONNECTOR, "4class", account, stamp,
                                 "w0", phase="confirm", selected_preparation=original.checked(prep_ref),
                                 qualification=SCREEN)
    entry = original.read(original.checked(prepared))
    return save_new(pilot.OUT / "k4_choice_distribution_R3_prepared_01.json",
                    dict(status="prepared_not_submitted", preparation=prepared, input_preflight=original.bind(PREFLIGHT),
                         train_qualification=screen_ref, source=original.bind(__file__),
                         paired_native_paths=entry["candidate_paths"], phase="confirm", recorded_at=now()))


def score(registered_execution):
    screen_row, proof, _ = screen_release()
    journal_ref = original.bind(registered_execution)
    journal = original.read(original.checked(journal_ref))
    row, = [j for wave in journal["waves"] for j in wave["jobs"]]
    prep = original.read(original.checked(row["preparation"]))
    original.require(journal["status"]=="wave_reviewed" and row["task"]=="4class"
                     and prep["phase"]=="confirm" and prep["selected_screen_preparation"]==screen_row["preparation"]
                     and prep["screen_qualification"]==original.bind(SCREEN)
                     and prep["confirmation_audit"]==original.bind(CONFIRMATION_AUDIT),
                     "Use the completed exact disjoint confirmation")
    outcome = original.verify_receipts(row,"confirm")
    if outcome["status"]!="verified_native_ready":
        return outcome | dict(r3_success=False,new_model_accepted=False)
    bank = original.read(original.checked(outcome["bank"]))
    panel = original.read(original.checked(proof["panel"]))
    audit = original.read(original.checked(prep["confirmation_audit"]))["tasks"]["4class"]
    samples, human, discovery, _, fold, classes = original.joint.local_support(panel,"4class","confirm")
    original.require(len(samples)==120 and bank["native_data_paths"]==360
                     and bank["native_repetitions_per_image"]==3 and bank["new_reference_paths"]==0,
                     "Every disjoint image needs three measured candidate and matched reference paths")
    refs = audit["original_archives"]["reference"]
    archive = original.joint.archive_subset(refs,set(panel["tasks"]["4class"]["confirm_sources"]),R3)
    streams = {(v["index"],v["repeat"]):v for v in audit["matched_streams"]}
    a,b = (original.joint.validate_endpoints(bank[key],samples,R3,"4class")
           for key in ("reference_endpoint","candidate_endpoint"))
    original.require(a.keys()==archive.keys()==streams.keys(), "Exact R3 reference archive coverage differs")
    original.joint.validate_pairs(a,b,archive,streams)
    target = original.direct.make_target(human,4,norms=fold["norms"])
    control = original.direct.predict_noimage(original.direct.learn_noimage(discovery,4),
                                               [group[0] for group in target.groups])
    ref,candidate = (original.joint.make_native(list(arm.values()),4).matrix for arm in (a,b))
    result = original.direct.compare(target,ref,candidate,control["matrix"],fold["human_human_margins"],
                                     True,original.direct.FOCAL["4class"],classes)
    if outcome["joint_score"]:
        official = original.read(original.checked(outcome["joint_score"]))
        for arm, loss in result["losses"].items():
            np.testing.assert_allclose(loss,official["native_choice"]["losses"][arm],atol=1e-12,rtol=0.)
    return outcome | dict(status="measured_disjoint_R3",native_paths=len(b),execution=journal_ref,
                          measured_choice=result, threshold_relative_improvement=.05,
                          r3_success=result["choice_loss_relative_reduction"]>=.05
                          and result["screen_qualified"] and result["beats_no_image"],
                          new_model_accepted=False)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("prepare","score"))
    p.add_argument("--account")
    p.add_argument("--stamp")
    p.add_argument("--execution",type=Path)
    args=p.parse_args()
    if args.mode=="prepare":
        if not args.account or not args.stamp: p.error("prepare requires an account and a new stamp")
        print(prepare(args.account,args.stamp))
    else:
        if args.execution is None: p.error("score requires an existing confirmation execution")
        print(save_new(pilot.OUT/"k4_choice_distribution_R3_score_01.json",score(args.execution)|dict(recorded_at=now())))


if __name__=="__main__":
    main()
