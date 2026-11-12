"""Score the exact protected K4 S1 amplitude versus first-event count on ownTRAIN."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from tools import audit_goal43_k4_exact_w0_early_cue as early
from tools import audit_goal43_k4_teaching_map_projection as matched


base, p, layer = early.design_base, early.p, early.layer
SCHEMA = "goal43_K4_S1_amplitude_grouped_probe_v1"
BANK_SCHEMA = "goal43_S1_amplitude_bank_v1"
ORIGINAL_EARLY_SHA = "e51b01ecd9179b55a287f6cf9bc3cad91a299068dc354fe7cd27ccb1d4dabbb3"
EPOCHS = [[0, 5], [5, 15], [15, 30]]
DESIGN = dict(
    scope="560 exact v32 JPEGs, 112 original source_0 ownTRAIN sources and 11,200 observations.",
    representation="Use actual first-event positions from exact W0 S1. Within each of three fixed epochs, "
                   "two polarities and nine regions, sum normalized pre-rank amplitudes or unit events. "
                   "The same positions, regions and epochs are used for both 54-vectors.",
    comparisons="Exact W0 and complementary-source class/noise; W0 with one matched count block and W0 "
                "with one amplitude block. Fixed .10 separately TRAIN-centered, RMS-scaled and width-normalized "
                "cue kernel preserves the original W0 kernel and ridge. No feature, weight or window search.",
    inference="Three original grouped source splits, ridge 1, 499 original whole-source profile shuffles. "
              "Paired shuffles measure source-profile exchangeability, not conditional independence.",
    guards="Positive pooled, all-group and nonfocal wrong-alternative gains, both reciprocal .92 directions, "
           "nonworse pooled and easy .68/.74 difficulty, paired tails <= .05 against all three comparators.",
    limits="Diagnostic of S1 information discarded by binary ranking. No encoding alteration, human held "
           "access, fitting of SNN/Wang, native nomination or fit acceptance follows directly.",
)


def plan():
    original = base.record(early.OUT / "k4_exact_w0_early_cue_01.json", ORIGINAL_EARLY_SHA)
    previous = p.read(p.checked(original))
    previous_lock = p.read(p.checked(previous["registration"]))
    p.require(previous["status"] == "verified_grouped_ownTRAIN_diagnostic"
              and previous["images"] == 560 and previous["observations"] == 11200
              and previous["held_outcomes_opened"] is False
              and p.probe.RIDGE == 1. and p.probe.PERMUTATIONS == 499 and matched.BLOCK_WEIGHT == .10,
              "Use the original K4 W0 and exact matched scoring operator")
    return dict(schema=SCHEMA, status="locked_before_S1_feature_scoring", design=DESIGN,
                original_W0=original, scope=previous_lock["scope"], trained=previous_lock["trained"],
                layer_registration=previous_lock["layer_registration"], epochs=EPOCHS,
                source_files=[p.bind(file) for file in (__file__, early.__file__, matched.__file__,
                    base.__file__, layer.__file__, p.probe.__file__, matched.kernels.__file__,
                    base.early.__file__, base.static.__file__)],
                ownTRAIN_targets_opened=False, held_outcomes_allowed=False)


def verified_cues(bank, ids, labels, noise):
    p.require(bank["schema"] == BANK_SCHEMA and bank["status"] == "verified_target_free_S1_feature_bank"
              and bank["held_outcomes_opened"] is False and bank["ownTRAIN_targets_opened"] is False
              and bank["epochs"] == EPOCHS and bank["cue_axis"] == ["amplitude", "count"]
              and bank["tasks"]["4class"]["images"] == 560,
              "Target-free S1 feature bank with fixed epoch and cue order required")
    p.checked(bank["registration"])
    with np.load(p.checked(bank["tasks"]["4class"]["data"]), allow_pickle=False) as archive:
        indices, cues = archive["ids"], archive["cues"]
    p.require(indices.dtype == np.dtype("int32") and indices.shape == (560,)
              and np.all(np.diff(indices) > 0) and np.array_equal(indices, ids),
              "S1 rows differ from sorted exact source_0 ownTRAIN IDs")
    p.require(cues.dtype == np.float64 and cues.shape == (560, 2, 54)
              and np.isfinite(cues).all() and np.all(cues >= 0.),
              "S1 cue width, order, dtype or domain differs")
    amplitude, spike = cues.transpose(1, 0, 2)
    np.testing.assert_array_equal(amplitude > 0., spike > 0.,
                                  err_msg="S1 amplitude and count must use identical event support")
    p.require(np.all(spike == np.floor(spike)), "Matched S1 count must sum unit first events")
    for label in (2, 3):
        keep = (labels == label) & (noise == .92)
        p.require(keep.sum() == 28 and np.any(np.ptp(amplitude[keep], axis=0) > 0.)
                  and np.any(np.ptp(spike[keep], axis=0) > 0.),
                  "Both high-noise classes require varying matched S1 features")
    return {"potential": amplitude, "spike": spike}


def run(registration, digest, bank, bank_digest, output):
    cpu, wall, opened = process_time(), perf_counter(), False
    output = base.fresh(output)
    pretarget = base.fresh(output.with_name(output.stem + "_pretarget.json"))
    ref = base.record(registration, digest)
    bank_ref = base.record(bank, bank_digest)
    lock = p.read(p.checked(ref))
    try:
        with p.reserve(p.archive.WORK / "cpu_fit_slots", timeout=120), p.threadpool_limits(limits=1):
            p.require({key: value for key, value in lock.items() if key != "recorded_at"} == plan(),
                      "Prospective S1 K4 scoring design changed")
            layer_lock = p.read(p.checked(lock["layer_registration"]))
            cache, rows, metadata, samples, ids, lengths, protocol, known, scope = layer.source_plan(
                layer_lock, lock["trained"])
            p.require(scope == lock["scope"], "Original K4 source_0 scope differs")
            labels, noise, cells, groups, sources, shuffled = layer.partition(samples, ids, protocol)
            p.require(len(sources) == 112 and shuffled.shape == (500, 560), "Original profile shuffle geometry changed")
            blocks = verified_cues(p.read(p.checked(bank_ref)), ids, labels, noise)
            w0 = layer.frozen_conv3(cache, rows, ids, lengths)
            freeze = p.save_new(pretarget, dict(registration=ref, verified_bank=bank_ref,
                feature_hashes={name: sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
                                for name, value in dict(W0=w0, **blocks).items()},
                profile_shuffle_sha256=sha256(shuffled.tobytes()).hexdigest(),
                groups_sha256=sha256(groups.tobytes()).hexdigest(), ownTRAIN_targets_opened=False,
                held_outcomes_opened=False, recorded_at=p.now()))
            opened = True
            target, observations = base.early.own_train_targets(metadata["targets"], ids)
            p.require(observations == 11200, "Original ownTRAIN human observation count differs")
            y = target[shuffled]
            outputs = matched.summarize(
                matched.predictions(w0, blocks, y, labels, cells, groups), labels, cells, groups, noise, y)
            old = p.read(p.checked(lock["original_W0"]))
            layer.reproduce_reference(outputs["scores"]["W0"], known)
            layer.reproduce_reference(outputs["scores"]["W0"], old["scores"]["W0"])
            for direction, old_values in old["highest_noise_reciprocal"]["W0"].items():
                np.testing.assert_allclose(outputs["highest_noise_reciprocal"]["W0"][direction]["probe"],
                                           old_values["probe"], rtol=0., atol=1e-12)
            for key in ("comparisons", "acceptance"):
                outputs[key]["vs_W0_plus_matched_S1_count"] = outputs[key].pop("vs_W0_plus_teaching_spike")
        return p.save_new(output, dict(schema=SCHEMA, status="verified_grouped_ownTRAIN_S1_diagnostic",
            registration=ref, pretarget=freeze, verified_bank=bank_ref, observations=observations, images=len(ids),
            sources=len(sources), exact_W0_reproduced=True,
            arm_labels={"potential": "W0 plus normalized S1 amplitude", "spike": "W0 plus matched S1 count"},
            **outputs, ownTRAIN_targets_opened=True, held_outcomes_opened=False, native_qualified=False,
            human_fit_accepted=False, new_native_paths=0, process_seconds=process_time()-cpu,
            wall_seconds=perf_counter()-wall, recorded_at=p.now()))
    except Exception as error:
        p.save_new(output, dict(schema=SCHEMA, status="execution_failed", registration=ref,
            verified_bank=bank_ref, error_type=type(error).__name__, error=str(error),
            ownTRAIN_targets_opened=opened, held_outcomes_opened=False, new_native_paths=0,
            process_seconds=process_time()-cpu, wall_seconds=perf_counter()-wall, recorded_at=p.now()))
        raise


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    register, execute = actions.add_parser("register"), actions.add_parser("run")
    for action in (register, execute):
        action.add_argument("--output", type=Path, required=True)
    for name in ("registration", "bank"):
        execute.add_argument("--" + name, type=Path, required=True)
    for name in ("digest", "bank-digest"):
        execute.add_argument("--" + name, required=True)
    args = vars(parser.parse_args())
    if args.pop("action") == "register":
        print(p.save_new(base.fresh(args["output"]), dict(**plan(), recorded_at=p.now())))
    else:
        print(run(**args))

