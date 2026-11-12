"""Check image-only difficulty at the cached S1 encoding stage."""

from argparse import ArgumentParser
from time import perf_counter, process_time

import numpy as np
from threadpoolctl import threadpool_limits

from tools import audit_goal45_k3_conv2_image_difficulty as conv2
from tools import audit_goal45_k3_image_only_snn_difficulty as direct
from tools import score_goal43_k3_s1_amplitude as s1
from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


OWNED = direct.owned
OUT = direct.OUT
PLAN = OUT / "K3_S1_image_only_difficulty_registration_01.json"
PRETARGET = OUT / "K3_S1_image_only_difficulty_pretarget_01.json"
REPORT = OUT / "K3_S1_image_only_difficulty_01.json"
FEATURE_BANK = OWNED.WORK / "pooled_human_fit_20261112_v43/s1_amplitude_feature_bank_01/features_manifest.json"
BANK_SHA = "fef13aea796164e3f78039c92d8bcdc2c6ff5346b2f478a2f08a5a5cad15cbdd"
CONV2_SHA = "69269f94f35fabfe71bcff99cebbdb97a7cc1647d19ebd37cb459d10a43d67b1"


def design():
    prior = OWNED.fixed(conv2.REPORT, CONV2_SHA)
    scored = read(checked(prior))
    require(not scored["supports_earlier_layer_hypothesis"] and not scored["held_outcomes_read"],
            "Exact earlier layer diagnostic required")
    return dict(schema="goal45_K3_S1_image_only_difficulty_v1", source=bind(__file__),
                helpers=[bind(direct.__file__), bind(s1.__file__)], previous=prior,
                bank=OWNED.fixed(FEATURE_BANK, BANK_SHA), inputs=OWNED.inputs(),
                scope="Same 420 presented ownTRAIN images, 8400 aggregate choices, original three source groups.",
                design="One scalar Ridge1 from each of the two fixed S1 blocks, amplitude and matched first-event count. "
                       "Same three epochs, exact selected positions and preprocessing, no image label or noise feature. "
                       "Apply the frozen direct difficulty procedure and the original 499 source profile shuffles. "
                       "The older S1 study examined conditional wrong-option probabilities after adding to Conv3; "
                       "this checks recoverable correct-frequency information at the input stage itself.",
                gate="Pooled and per-group strictly lower loss than both controls, both easy strata protected, "
                     "Holm adjusted p <=.05 for the two prespecified S1 feature blocks. An S1 pass would motivate "
                     "a separate representation study. Neither S1 block is a new Wang input.",
                no_held=True, no_raw_human=True)


def run(digest):
    cpu, wall = process_time(), perf_counter()
    registration = OWNED.fixed(PLAN, digest)
    lock = read(checked(registration))
    require(not REPORT.exists() and not PRETARGET.exists() and
            {k: v for k, v in lock.items() if k != "recorded_at"} == design(), "Use a fresh exact screen")
    refs = lock["inputs"]
    with reserve(OWNED.WORK / "cpu_fit_slots", timeout=60):
        samples, ids, folds = OWNED.scope_metadata(refs)
        labels, noise, cells, inner, shuffles = OWNED.group_rows(samples, ids)
        blocks, source = s1.read_bank(lock["bank"], ids)
        pretarget = save_new(PRETARGET, dict(registration=registration, bank_registration=source,
            arrays={key: OWNED.seal_array(value) for key, value in dict(blocks=blocks, ids=ids, inner=inner,
                    shuffles=shuffles).items()}, targets_opened=False, recorded_at=now()))
        human = OWNED.own_train_targets(refs["sealed_ownTRAIN_counts"], ids, inner, folds)
        y = human[np.arange(len(ids)), labels][shuffles]
        result = {key: direct.score(blocks[:, index], y, noise, cells, inner)
                  for index, key in enumerate(s1.CUE_AXIS)}
    controls = read(checked(lock["previous"]))["result"]["scores"]
    highest = 0.
    for index, arm in enumerate(sorted(result.values(), key=lambda row: row["source_shuffle_tail"])):
        highest = max(highest, min(1., (len(result)-index)*arm["source_shuffle_tail"]))
        arm["holm_p"] = highest
        arm["source_stable_gain"] = highest <= .05 and all(arm["guards"].values())
        for key, row in arm["scores"].items():
            np.testing.assert_allclose([row["noise_only"], row["class_noise"]],
                                       [controls[key]["noise_only"], controls[key]["class_noise"]], atol=1e-12, rtol=0.)
    report = dict(schema="goal45_K3_S1_image_only_difficulty_result_v1", registration=registration, pretarget=pretarget,
                  results=result, images=len(ids), ownTRAIN_choices=8400, held_outcomes_read=False,
                  raw_human_rows_read=False, new_native_paths=0, fit_accepted=False,
                  actual_process_seconds=process_time()-cpu, wall_seconds=perf_counter()-wall, recorded_at=now())
    return dict(report=save_new(REPORT, report), comparisons={key: dict(loss=row["scores"]["pooled"]["image_only"],
        p=row["holm_p"], stable=row["source_stable_gain"]) for key, row in result.items()})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("register")
    sub.add_parser("run").add_argument("--sha256", required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        print(save_new(PLAN, dict(**design(), recorded_at=now())) if args.action == "register" else run(args.sha256))
