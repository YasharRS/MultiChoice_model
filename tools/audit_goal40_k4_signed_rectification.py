"""Test whether the fixed K4 W0 projection loses human rival information at rectification."""

from argparse import ArgumentParser
from pathlib import Path
from time import process_time

from tools import audit_goal39_image_choice_localization as probe
from tools import goal39_k4_archive as archive

import numpy as np
from threadpoolctl import threadpool_limits

from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


SCHEMA = "goal40_K4_W0_signed_rectified_choice_signal_v1"
OUT = probe.WORK / "pooled_human_fit_20261112_v40"
TASK = archive.TASK
SOURCES = (__file__, archive.__file__, probe.__file__)


def fresh(path):
    require(path.resolve().parent == OUT.resolve() and not path.exists(), "Use a new Goal40 output")


def register(output):
    fresh(output)
    start = process_time()
    prior_ref = read(probe.ROOT / "research/GOAL39_EXECUTION_20261112.json")["references"]["image_choice_localization_01"]
    prior = read(checked(prior_ref))
    require(prior["schema"] == probe.SCHEMA and prior["status"] == "ownTRAIN_image_association_complete"
            and not prior["held_outcomes_read"], "Exact original choice-signal study required")
    prior_lock = read(checked(prior["registration"]))
    require(prior_lock["adapters"][TASK] == bind(archive.__file__)
            and prior_lock["fixed_ridge"] == probe.RIDGE and prior_lock["permutations"] == probe.PERMUTATIONS,
            "Original stage probe, model, and grouping must match")
    identity = prior["tasks"][TASK]["provenance"]
    require(identity["train_signature"] == archive.TRAIN_SIGNATURE
            and identity["mapping"]["sha256"] == archive.MAPPING_SHA256, "Wrong original W0 and ownTRAIN scope")
    return save_new(output, dict(
        schema=SCHEMA, status="locked_before_scoring", sources=[bind(Path(p)) for p in SOURCES],
        original=prior_ref, identity=identity, images=560, human_rows=11200,
        stages=["exact_post_rectification_Hz", "signed_scores_in_Hz_units"],
        hypothesis="The frozen visual-only W0 projection may encode wrong-alternative information that is lost when "
                   "negative class scores are set to zero. Compare the same fixed head before and after rectification.",
        physical_scope="Signed scores are diagnostic numbers and never delivered as negative Poisson rates.",
        estimator="Same Goal39 within-class/noise ridge and three physical time epochs, all five noise versions "
                  "kept together by source. Same 499 whole-source permutations within original class and inner fold.",
        primary="Conditional wrong-alternative Brier. Require pooled and all three inner-fold gains over both the "
                "exact rectified and class/noise comparators, candidate shuffle tail at most .05, "
                "and no worse difficulty Brier than either comparator.",
        interpretation="The true stimulus label only stratifies the diagnostic. No model parameters, input "
                       "schedules, native outputs, or acceptance margins are changed.",
        held_outcomes_allowed=False, targets_opened=False,
        registration_process_seconds=process_time()-start, recorded_at=now()))


def stage_features(sequence, widths):
    return np.concatenate([
        np.average(sequence[:, start:end], weights=widths[start:end], axis=1)
        for start, end in probe.EPOCHS
    ], axis=1)


def compare(scores):
    comparison = {}
    for endpoint in probe.COMPONENTS:
        signed, rectified = (scores[name][endpoint] for name in ("signed_scores_in_Hz_units", "exact_post_rectification_Hz"))
        np.testing.assert_allclose(signed["baseline_loss"], rectified["baseline_loss"], rtol=0., atol=1e-12)
        comparison[endpoint] = dict(
            signed_loss=signed["probe_loss"], rectified_loss=rectified["probe_loss"], cell_loss=signed["baseline_loss"],
            pooled_gain_over_rectified=rectified["probe_loss"]-signed["probe_loss"],
            pooled_gain_over_cell=signed["gain"],
            fold_gains_over_rectified=(np.asarray(signed["fold_gains"])-rectified["fold_gains"]).tolist(),
            fold_gains_over_cell=signed["fold_gains"], signed_shuffle_tail=signed["permutation_tail_fraction"])
    wrong, difficult = (comparison[endpoint] for endpoint in ("wrong_alternative", "difficulty"))
    eligible = (
        min(wrong["pooled_gain_over_rectified"], wrong["pooled_gain_over_cell"],
            *wrong["fold_gains_over_rectified"], *wrong["fold_gains_over_cell"]) > 0.
        and wrong["signed_shuffle_tail"] <= .05
        and min(difficult["pooled_gain_over_rectified"], difficult["pooled_gain_over_cell"]) >= -1e-12
    )
    return comparison, eligible


def run(registration, digest, output):
    fresh(output)
    start = process_time()
    ref = bind(registration)
    lock = read(checked(ref))
    require(ref["sha256"] == digest and lock["schema"] == SCHEMA and lock["status"] == "locked_before_scoring"
            and lock["sources"] == [bind(Path(p)) for p in SOURCES] and not lock["held_outcomes_allowed"],
            "Exact prospective registration required")
    prior = read(checked(lock["original"]))["tasks"][TASK]
    targets_opened = False
    try:
        with reserve(probe.WORK / "cpu_fit_slots", timeout=30), threadpool_limits(limits=1):
            targets_opened = True
            data = archive.load()
            require(data["provenance"] == lock["identity"], "Original W0 identity changed")
            features, target, labels, cells, groups, blocks = probe.prepare(data, 4, 560)
            require(data["full"].sum() == 11200, "Wrong ownTRAIN human response coverage")
            with np.load(checked(data["provenance"]["mapping"]), allow_pickle=False) as original:
                weights = original["weights"]
            gain_hz = 40. * archive.GAIN / archive.SCALE95
            signed = (data["phi"] @ weights) * gain_hz
            np.testing.assert_allclose(np.maximum(signed, 0.), data["rates"], rtol=1e-10, atol=1e-9)
            shuffled = probe.permutations(blocks, len(labels))
            require(np.all(cells[shuffled] == cells[None, :]) and np.all(groups[shuffled] == groups[None, :]),
                    "Original class/noise/inner-group permutation support changed")
            reports = {
                "exact_post_rectification_Hz": probe.evaluate_stage(
                    features["sensory_Hz"], target[shuffled], labels, cells, groups),
                "signed_scores_in_Hz_units": probe.evaluate_stage(
                    stage_features(signed, data["lengths"]), target[shuffled], labels, cells, groups),
            }
        for endpoint in probe.COMPONENTS:
            expected = prior["stages"]["sensory_Hz"][endpoint]
            actual = reports["exact_post_rectification_Hz"][endpoint]
            for key in ("baseline_loss", "probe_loss", "fold_gains", "permutation_tail_fraction"):
                np.testing.assert_allclose(actual[key], expected[key], rtol=0., atol=1e-12)
        comparison, eligible = compare(reports)
        return save_new(output, dict(
            schema=SCHEMA, status="ownTRAIN_diagnostic_complete", registration=ref, images=560, human_rows=11200,
            rectification_reproduced_original_Hz=True, rectified_probe_reproduced=True,
            reports=reports, comparison=comparison, qualifies_connector_followup=eligible,
            ownTRAIN_targets_opened=True, held_outcomes_read=False, new_native_paths=0, gpu_jobs=0,
            process_seconds=process_time()-start, recorded_at=now()))
    except Exception as error:
        save_new(output, dict(schema=SCHEMA, status="execution_failed", registration=ref,
                              error_type=type(error).__name__, error=str(error), ownTRAIN_targets_opened=targets_opened,
                              held_outcomes_read=False, new_native_paths=0,
                              process_seconds=process_time()-start, recorded_at=now()))
        raise


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    reg = sub.add_parser("register")
    score = sub.add_parser("run")
    score.add_argument("--registration", required=True, type=Path)
    score.add_argument("--sha256", required=True)
    for action in (reg, score):
        action.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(register(args.output) if args.action == "register" else run(args.registration, args.sha256, args.output))

