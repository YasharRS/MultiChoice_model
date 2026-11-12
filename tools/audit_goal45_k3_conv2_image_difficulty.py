"""Test whether exact Conv2 retains the K3 image-only difficulty signal."""

from argparse import ArgumentParser
from time import perf_counter, process_time

import numpy as np
from threadpoolctl import threadpool_limits

from tools import audit_goal45_k3_image_only_snn_difficulty as direct
from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


OWNED = direct.owned
OUT = direct.OUT
PLAN = OUT / "K3_Conv2_image_only_difficulty_registration_02.json"
PRETARGET = OUT / "K3_Conv2_image_only_difficulty_pretarget_02.json"
REPORT = OUT / "K3_Conv2_image_only_difficulty_02.json"
UPSTREAM = OWNED.OUT / "k3_conv2_increment_01.json"
UPSTREAM_SHA = "f58e1c6fa9c4bc6d8a730850fdc064a086f32008ab63600317ee502ce6f9a8a6"
DIRECT_SHA = "6deb5b996fe8c9e83606950fca33a0cd67e3f6b4791de387753819a2ff9e5607"
BANK_SHA = "5cf48fe6ea6ae30e5aa4226de9bc0a3184c88a5cdd05043d333af9aaf5476a98"


def design():
    upstream = OWNED.fixed(UPSTREAM, UPSTREAM_SHA)
    previous = OWNED.fixed(direct.REPORT, DIRECT_SHA)
    archive, scored = (read(checked(ref)) for ref in (upstream, previous))
    require(archive["status"] == "diagnostic_complete" and archive["independent_bank"]["sha256"] == BANK_SHA
            and not archive["held_outcomes_opened"] and not scored["held_outcomes_read"], "Exact prior layer controls required")
    return dict(schema="goal45_K3_Conv2_image_only_difficulty_v1", source=bind(__file__),
                first_attempt=dict(registration=bind(OUT / "K3_Conv2_image_only_difficulty_registration_01.json"),
                    feature_proof=bind(OUT / "K3_Conv2_image_only_difficulty_pretarget_01.json"),
                    source=bind(OUT / "K3_Conv2_image_only_difficulty_attempt_01.py.source"),
                    error="Float32 Gram matrix failed the frozen 1e-10 normal-equation check before any score. "
                          "Replay the same bit-exact float32 cache, then promote to float64 as in the comparator."),
                helpers=[bind(direct.__file__), bind(OWNED.__file__)], archived_layer_diagnostic=upstream,
                bank=archive["independent_bank"], frozen_feature_proof=archive["feature_freeze"],
                comparison=previous, same_scope_registration=scored["registration"],
                scope="Original exact 420 source_0 ownTRAIN images, 8400 aggregate choices, same three source groups.",
                comparison_scope="The earlier Conv2 increment fit predicted the identity of wrong responses using class/noise "
                                 "centering. This is a single direct scalar predicting correct-response frequency with no class, "
                                 "noise or image metadata at prediction. Reuse the raw frozen Conv2 physical epochs, matched "
                                 "Ridge1, original two controls and 499 source-profile permutations. No feature fitting or search.",
                advancement="Require lower pooled and every source-group loss than both controls, no regression at either "
                            "easy level, and source-profile tail <=.05. A pass would support an earlier-layer hypothesis only. "
                            "No replacement of the t11 head, no proposal fitted on outcomes, no new native or held paths.")


def prepare(lock, refs):
    bank = read(checked(lock["bank"]))
    require(bank["schema"] == OWNED.BANK_SCHEMA and bank["status"] == "verified_exact_cuda_conv2_bank"
            and bank["checkpoint_sha256"] == OWNED.CHECKPOINT and bank["images"] == bank["exact_conv3_rows"] == 420
            and bank["epochs"] == OWNED.EPOCHS and not bank["held_outcomes_opened"],
            "Exact CUDA early-layer cache and replay proof required")
    samples, ids, folds = OWNED.scope_metadata(refs)
    labels, noise, cells, inner, shuffles = OWNED.group_rows(samples, ids)
    cache = read(checked(refs["frozen_raw_Conv3"]))
    spec = cache["splits"]["test_noisy"]
    frozen = read(checked(dict(path=spec["samples_path"], sha256=spec["samples_sha256"])))
    require(len(frozen) == len(samples) and all(all(frozen[i][field] == samples[i][field]
                for field in OWNED.FIELDS) for i in ids), "Frozen Conv2 image metadata changed")
    x = OWNED.conv2_bank(bank, frozen, ids)
    proof = read(checked(lock["frozen_feature_proof"]))
    require(proof["independently_reviewed_bank"] == lock["bank"] and not proof["targets_opened"]
            and proof["ownTRAIN_indices"] == ids.tolist() and proof["feature_hashes"]["Conv2"] == OWNED.seal_array(x),
            "Archived Conv2 features do not reproduce exactly")
    return x, labels, noise, cells, inner, shuffles, ids, folds


def run(digest):
    cpu, wall = process_time(), perf_counter()
    require(not REPORT.exists() and not PRETARGET.exists(), "Use a new scoped output")
    registration = OWNED.fixed(PLAN, digest)
    lock = read(checked(registration))
    require({k: v for k, v in lock.items() if k != "recorded_at"} == design(), "Frozen assay design changed")
    refs = read(checked(lock["same_scope_registration"]))["inputs"]["behavior"]
    require(refs == OWNED.inputs(), "Original source_0 scope changed")
    with reserve(OWNED.WORK / "cpu_fit_slots", timeout=60):
        x, labels, noise, cells, inner, shuffles, ids, folds = prepare(lock, refs)
        pretarget = save_new(PRETARGET, dict(registration=registration, features=OWNED.seal_array(x),
            shuffles=OWNED.seal_array(shuffles), grouping=OWNED.seal_array(inner), targets_opened=False, recorded_at=now()))
        human = OWNED.own_train_targets(refs["sealed_ownTRAIN_counts"], ids, inner, folds)
        target = human[np.arange(len(ids)), labels][shuffles]
        result = direct.score(x.astype(np.float64), target, noise, cells, inner)
    previous = read(checked(lock["comparison"]))["stages"]["raw_Conv3"]["scores"]
    for key, row in result["scores"].items():
        np.testing.assert_allclose([row[k] for k in ("noise_only", "class_noise")],
                                   [previous[key][k] for k in ("noise_only", "class_noise")], atol=1e-12, rtol=0.)
    passes = result["source_shuffle_tail"] <= .05 and all(result["guards"].values())
    report = dict(schema="goal45_K3_Conv2_image_only_difficulty_result_v1", registration=registration, pretarget=pretarget,
                  result=result, supports_earlier_layer_hypothesis=passes, images=len(ids), ownTRAIN_choices=8400,
                  held_outcomes_read=False, raw_human_rows_read=False, new_native_paths=0, fit_accepted=False,
                  actual_process_seconds=process_time()-cpu, wall_seconds=perf_counter()-wall, recorded_at=now())
    return dict(report=save_new(REPORT, report), pooled=result["scores"]["pooled"], p=result["source_shuffle_tail"],
                supports_earlier_layer_hypothesis=passes)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("register")
    sub.add_parser("run").add_argument("--sha256", required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        print(save_new(PLAN, dict(**design(), recorded_at=now())) if args.action == "register" else run(args.sha256))
