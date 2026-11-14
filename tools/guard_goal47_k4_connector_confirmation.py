"""Prepare and review a disjoint R3 from a qualified Goal47 fixed-W0 screen."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.special import rel_entr

from behavioral.research.pooled_observation import endpoint_valid
from tools import review_goal47_joint_choice_screen as original
from tools import review_goal47_k4_connector_pilot as pilot
from tools.compare_goal38_sensory_reporting import save_new
from tools.kaggle_parallel_vision import now


PREFLIGHT = pilot.OUT / "k4_choice_distribution_preflight_01.json"
SCREEN = pilot.OUT / "k4_choice_distribution_score_01.json"
CONFIRMATION_AUDIT = pilot.rates.OUT / "confirmation_stream_audit_01.json"
R3 = (0, 1, 2)


def paired_R3_intervals(target, samples, reference, candidate, margins, focal,
                        *, draws=original.direct.SOURCE_BOOTSTRAP_DRAWS):
    """Resample original sources with all five noises and three measured pairs intact."""
    expected = {(i, rep) for i in samples for rep in R3}
    original.require(reference.keys() == candidate.keys() == expected, "Incomplete matched R3 image bank")
    k = target.k
    levels = sorted({noise for noise, _ in target.groups})
    human = {}
    for row in target.rows:
        if endpoint_valid(row, "choice"):
            human[row["source_id"], row["noise_level"], row["subject_id"]] = int(row["choice_vision"])
    people = sorted({row["subject_id"] for row in target.rows})
    indices = {(r["source_id"], r["noise_level"]): i for i, r in samples.items()}
    rng = np.random.default_rng(0)
    cells = {key: np.empty((draws, len(levels), k, k+2)) for key in ("human", "reference", "candidate")}
    eye = np.eye(k+2)
    replay = np.empty((len(levels), k, k+2))

    def human_distribution(votes):
        totals = votes.sum(axis=-1, keepdims=True)
        present = (totals > 0).sum(axis=-2)
        original.require(np.all(present > 0), "A resampled human condition is empty")
        return np.divide(votes, totals, out=np.zeros_like(votes), where=totals > 0).sum(axis=-2) / present

    def column(row):
        return row["choice"] if row["choice"] >= 0 else k + int(row["timeout"])

    for label in range(k):
        ids = sorted({row["source_id"] for row in samples.values() if row["label"] == label})
        source_draw = rng.integers(len(ids), size=(draws, len(ids)))
        for level, noise in enumerate(levels):
            votes = np.zeros((len(ids), len(people), k+2))
            for i, source in enumerate(ids):
                for j, person in enumerate(people):
                    response = human.get((source, noise, person))
                    if response is not None:
                        votes[i, j, response] = 1.
            replay[level, label] = human_distribution(votes.sum(axis=0))
            cells["human"][:, level, label] = human_distribution(votes[source_draw].sum(axis=1))
            for name, rows in (("reference", reference), ("candidate", candidate)):
                c = [[column(rows[indices[source, noise], rep]) for rep in R3] for source in ids]
                responses = eye[c].mean(axis=1)
                cells[name][:, level, label] = responses[source_draw].mean(axis=1)
    np.testing.assert_allclose(replay.reshape(target.matrix.shape), target.matrix, atol=1e-12, rtol=0.)
    h, before, after = (cells[name] for name in ("human", "reference", "candidate"))
    losses = []
    diagonal = np.arange(k)
    for arm in (before, after):
        midpoint = .5 * (h+arm)
        jsd = (.5 * (rel_entr(h, midpoint) + rel_entr(arm, midpoint)).sum(axis=-1)).mean(axis=(1, 2)) / np.log(2.)
        accuracy = abs(h[:, :, diagonal, diagonal] - arm[:, :, diagonal, diagonal]).mean(axis=(1, 2))
        losses.append(np.stack((.5*(jsd/margins["choice_jsd"] + accuracy/margins["accuracy"]), jsd, accuracy)))
    loss, jsd, accuracy = np.quantile(losses[1]-losses[0], (.025, .975), axis=-1).T.tolist()
    hard = levels.index(.92)
    errors = [dict(label=label, answer=rival, candidate_minus_reference=
              np.quantile(abs(after[:, hard, label, rival] - h[:, hard, label, rival]) -
                          abs(before[:, hard, label, rival] - h[:, hard, label, rival]), (.025, .975)).tolist())
              for label, rival in focal]
    return dict(draws=draws, seed=0, scope="Paired source blocks, conditional on the cohort and recorded three neural streams",
                actual_repeats_per_stimulus=len(R3), choice_loss_candidate_minus_reference=loss,
                choice_jsd_candidate_minus_reference=jsd, accuracy_mae_candidate_minus_reference=accuracy,
                highest_noise_focal_absolute_error=errors, changes_promotion_gate=False)


def screen_release():
    result = original.read(SCREEN)
    execution = original.checked(result["execution"]) if "execution" in result else pilot.EXECUTION
    row, proof = pilot.verify_deployment(execution)
    frozen = original.read(PREFLIGHT)
    # The reviewer can gain a local handoff mode. Require the original
    # source identity and all reproduced physical checks.
    original.require(proof["source"]["path"] == frozen["source"]["path"]
                     and all(v == frozen[k] for k,v in proof.items() if k not in {"date", "source", "preparation"}),
                     "Fixed input preflight changed")
    first = original.read(original.checked(frozen["preparation"]))
    second = original.read(original.checked(row["preparation"]))
    original.require(first["portable_rates"]["sha256"] == second["portable_rates"]["sha256"],
                     "The selected deployment changes the fixed input program")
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
                                     bank["readout_eligible"],original.direct.FOCAL["4class"],classes)
    intervals = paired_R3_intervals(target, samples, a, b, fold["human_human_margins"], original.direct.FOCAL["4class"])
    if outcome["joint_score"]:
        official = original.read(original.checked(outcome["joint_score"]))
        for arm, loss in result["losses"].items():
            np.testing.assert_allclose(loss,official["native_choice"]["losses"][arm],atol=1e-12,rtol=0.)
    return outcome | dict(status="measured_disjoint_R3",native_paths=len(b),execution=journal_ref,
                          measured_choice=result, paired_source_uncertainty_95=intervals,
                          threshold_relative_improvement=.05,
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
