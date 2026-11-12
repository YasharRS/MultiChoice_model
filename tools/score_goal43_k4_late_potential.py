"""Test one preregistered exact W0 late cue on the original grouped ownTRAIN sources."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from tools import audit_goal43_k4_exact_w0_early_cue as early
from tools import audit_goal43_k4_reference_full_trace as grouped
from tools import audit_goal43_k4_teaching_map_projection as matched


base, p, layer, OUT = early.design_base, early.p, early.layer, early.OUT
SCHEMA = "goal43_exact_W0_disjoint_late_cue_grouped_v1"
EARLY_REPORT_SHA = "e51b01ecd9179b55a287f6cf9bc3cad91a299068dc354fe7cd27ccb1d4dabbb3"
EARLY_REVIEW_SHA = "4ec7d34c18162b15974d34b4e5b5e5c42cad9fd0ace9bdf20e872dec80caa18b"
LATE_EDGES = (3167, 3500, 3833)
DESIGN = dict(
    scope="Exact frozen W0, all 560 original source_0 ownTRAIN images; three original inner source groups.",
    timing="Use only zero-based bins 8 and 9, modeled [316.7,383.3) ms, the first two full bins disjoint "
           "from the previous [50,300) ms early window. No timing or feature search.",
    arms="Original W0 and original W0+early voltage anchors, the latter with one duration-weighted "
         "400-channel late block. Compare late threshold-relative unlatched voltage and same-run late "
         "first-event fractions with the same spatial denominator, duration, width and ridge.",
    grouped_probe="Reuse original complementary-source class/noise comparator, training-only feature scaling, "
                  "ridge alpha 1, and all 499 pre-existing within-class whole-source profile permutations.",
    guards="Positive pooled and all-group wrong-alternative Brier gains, both .92 reciprocal focal directions, "
           "positive nonfocal wrong-option gain, nonworse pooled and easy difficulty, and paired permutation "
           "tails at most .05 against W0, W0+early voltage, matched late spikes and class/noise as applicable.",
    interpretation="A grouped CPU diagnostic pass can justify a distinct spike-compatible connector "
                   "comparison. No voltage as current, no native decision or improvement, no held use.",
)


def plan():
    early_ref = base.record(OUT / "k4_exact_w0_early_cue_01.json", EARLY_REPORT_SHA)
    early_result = p.read(p.checked(early_ref))
    frozen = p.read(p.checked(early_result["pretarget"]))
    early_review = base.record(frozen["verified_bank"]["path"], EARLY_REVIEW_SHA)
    require = p.require
    require(early_result["status"] == "verified_grouped_ownTRAIN_diagnostic"
            and early_result["images"] == 560 and early_result["observations"] == 11200
            and not early_result["held_outcomes_opened"] and early_review == frozen["verified_bank"],
            "Expected original exact W0 early comparator")
    review = p.read(p.checked(early_review))
    require(review["status"] == "verified_target_free_bank" and review["rows"] == 560
            and review["canaries"] == 5 and not review["human_outcomes_opened"]
            and not review["held_outcomes_opened"], "Exact target-free early cues required")
    early_lock = p.read(p.checked(early_result["registration"]))
    return dict(schema=SCHEMA, status="locked_before_late_cue_extraction_and_scoring",
                design=DESIGN, late_bin_edges_ticks=list(LATE_EDGES), early_result=early_ref,
                early_review=early_review, early_features=review["qualified_cue_bank"],
                layer_registration=early_lock["layer_registration"], trained=early_lock["trained"],
                source_0_scope=early_lock["scope"], ownTRAIN_targets_opened=False,
                held_outcomes_allowed=False, sources=[p.bind(name) for name in (
                    __file__, early.__file__, grouped.__file__, matched.__file__, layer.__file__, p.probe.__file__)])


def paired_summaries(predicted, labels, cells, groups, noise, y):
    common = dict(spike=predicted["matched_late_spike"], potential=predicted["late_voltage"],
                  class_noise=predicted["class_noise"])
    return {anchor: matched.summarize(dict(W0=predicted[anchor], **common), labels, cells, groups, noise, y)
            for anchor in ("W0", "W0_early_voltage")}


def run(registration, digest, bank, bank_digest, output):
    cpu, wall = process_time(), perf_counter()
    output = base.fresh(output)
    pretarget = base.fresh(output.with_name(output.stem + "_pretarget.json"))
    ref = base.record(registration, digest)
    lock = p.read(p.checked(ref))
    p.require({k: v for k, v in lock.items() if k != "recorded_at"} == plan(),
              "Preregistered exact late-cue comparison changed")
    bank_ref = base.record(bank, bank_digest)
    verified = p.read(p.checked(bank_ref))
    p.require(verified["schema"] == "goal43_K4_W0_late_cue_verified_bank_v1"
              and verified["status"] == "verified_target_free_bank" and verified["rows"] == 560
              and verified["canaries"] == 5 and verified["early_cue_replays"] == 560
              and verified["late_bin_edges_ticks"] == list(LATE_EDGES)
              and not verified["human_outcomes_opened"] and not verified["held_outcomes_opened"],
              "Independent exact W0 late-cue extraction and original early parity required")
    with p.reserve(p.archive.WORK / "cpu_fit_slots", timeout=60), p.threadpool_limits(limits=1):
        layer_lock = p.read(p.checked(lock["layer_registration"]))
        cache, rows, metadata, samples, ids, lengths, protocol, known, scope = layer.source_plan(
            layer_lock, lock["trained"])
        p.require(scope == lock["source_0_scope"], "Original source_0 scope differs")
        labels, noise, cells, groups, sources, shuffled = layer.partition(samples, ids, protocol)
        with np.load(p.checked(lock["early_features"]), allow_pickle=False) as old:
            np.testing.assert_array_equal(old["ids"], ids)
            early_cues = old["early_cues"]
        with np.load(p.checked(verified["qualified_cue_bank"]), allow_pickle=False) as new:
            np.testing.assert_array_equal(new["ids"], ids)
            late = new["late_cues"]
        p.require(early_cues.shape == (560, 2, 400) and early_cues.dtype == np.float64
                  and late.shape == (560, 2, 2, 400) and late.dtype == np.float64
                  and np.isfinite(late).all() and late.min() >= 0. and late.max() <= 1.
                  and len(sources) == 112 and shuffled.shape == (500, 560),
                  "Exact early/late feature geometry, ranges or source groups differ")
        voltage, spike = np.average(late, axis=2, weights=np.diff(LATE_EDGES)).transpose(1, 0, 2)
        for label in (2, 3):
            focal = (labels == label) & (noise == .92)
            p.require(focal.sum() == 28 and np.any(np.ptp(voltage[focal], axis=0) > 0.)
                      and np.any(np.ptp(spike[focal], axis=0) > 0.), "One focal late representation is degenerate")
        w0 = layer.frozen_conv3(cache, rows, ids, lengths)
        w0_early = np.concatenate((w0, early_cues[:, 0]), axis=1)
        matrices = dict(W0=w0, W0_early_voltage=w0_early,
                        matched_late_spike=np.concatenate((w0_early, spike), axis=1),
                        late_voltage=np.concatenate((w0_early, voltage), axis=1))
        receipt = p.save_new(pretarget, dict(registration=ref, late_bank=bank_ref,
            features={name: sha256(np.ascontiguousarray(matrix).tobytes()).hexdigest()
                      for name, matrix in matrices.items()},
            shuffle_sha256=sha256(shuffled.tobytes()).hexdigest(), ownTRAIN_targets_opened=False,
            held_outcomes_opened=False, recorded_at=p.now()))
        target, observations = base.early.own_train_targets(metadata["targets"], ids)
        target = target[shuffled]
        predictions = grouped.predictions(matrices, target, labels, cells, groups)
        reports = paired_summaries(predictions, labels, cells, groups, noise, target)
        previous = p.read(p.checked(lock["early_result"]))
        for anchor, prior in (("W0", "W0"), ("W0_early_voltage", "potential")):
            layer.reproduce_reference(reports[anchor]["scores"]["W0"], previous["scores"][prior])
        layer.reproduce_reference(reports["W0"]["scores"]["W0"], known)
    qualified = all(report["qualifies_separate_spike_compatible_probe"] for report in reports.values())
    return p.save_new(output, dict(schema=SCHEMA, status="verified_grouped_ownTRAIN_late_cue_screen",
        registration=ref, pretarget=receipt, late_bank=bank_ref, images=len(ids), sources=len(sources),
        observations=observations, reports=reports, qualifies_separate_spike_compatible_probe=qualified,
        native_qualified=False, human_fit_accepted=False, new_native_paths=0, held_outcomes_opened=False,
        process_seconds=process_time()-cpu, wall_seconds=perf_counter()-wall, recorded_at=p.now()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    register, execute = sub.add_parser("register"), sub.add_parser("run")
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
