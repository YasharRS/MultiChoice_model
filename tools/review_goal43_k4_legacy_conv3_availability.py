"""Independently classify a target-free legacy Conv3 stop as missing early activity."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter, process_time

from tools import audit_goal43_k4_legacy_conv3_potentials as audit

import numpy as np


def review(failed_path, failed_sha256, output):
    start, wall = process_time(), perf_counter()
    output = audit.fresh(output)
    failed = audit.record(failed_path, failed_sha256)
    attempt = audit.prior.read(audit.prior.checked(failed))
    audit.prior.require(attempt["schema"] == audit.SCHEMA and attempt["status"] == "execution_failed"
                        and attempt["error"] == "Invalid matched historical features"
                        and attempt["ownTRAIN_targets_opened"] is False and attempt["held_outcomes_read"] is False
                        and attempt["new_native_paths"] == 0, "Unexpected stop or targets opened")
    lock = audit.prior.read(audit.prior.checked(attempt["registration"]))
    audit.prior.require({key: value for key, value in lock.items() if key != "recorded_at"} == audit.design(),
                        "Archived stage inputs or registered scope changed")
    layer_lock = audit.prior.read(audit.prior.checked(lock["layer_registration"]))
    _, _, _, samples, ids, _, protocol, _, scope = audit.prior.layer.source_plan(
        layer_lock, lock["model_scope"]["trained"])
    audit.prior.require(scope == lock["original_scope"], "Original scope changed")
    labels, noise, _, _, sources, _ = audit.prior.layer.partition(samples, ids, protocol)
    indices = audit.exact_legacy_rows(lock, ids, samples)
    ticks = np.rint(np.linspace(500, 10500, 31)).astype(np.int64)
    overlap = audit.clock.window_overlap(ticks, audit.WINDOW_MS)
    arms = {}
    for arm, dtype in (("potential", np.float32), ("spike", np.uint16)):
        raw = np.load(audit.prior.checked(lock["inputs"][arm]), allow_pickle=False, mmap_mode="r")
        audit.prior.require(raw.shape == (720, 30, 400) and raw.dtype == dtype, "Historical array changed")
        selected = raw[indices]
        support = np.any(selected != 0., axis=2)
        active_full = support.any(axis=1)
        active_early = support[:, overlap > 0].any(axis=1)
        audit.prior.require(np.isfinite(selected).all() and not active_early.any() and active_full.any(),
                            "The registered early representations are not exactly silent as expected")
        first = int(np.flatnonzero(support.any(axis=0))[0])
        by_cell = []
        for label, name in enumerate(audit.prior.archive.CLASSES):
            for level in sorted(np.unique(noise)):
                rows = (labels == label) & (noise == level)
                by_cell.append(dict(label=name, noise=float(level), images=int(rows.sum()),
                                    nonzero_in_locked_early_window=int((rows & active_early).sum()),
                                    nonzero_anywhere=int((rows & active_full).sum())))
        arms[arm] = dict(finite=True, first_nonzero_ordered_bin_one_based=first + 1,
                         modeled_first_bin_start_ms=ticks[first].item() / 10.,
                         nonzero_images_by_bin=support.sum(axis=0).tolist(),
                         nonzero_images_early=int(active_early.sum()), nonzero_images_anywhere=int(active_full.sum()),
                         minimum=float(selected.min()), maximum=float(selected.max()), descriptive_cells=by_cell)
    return audit.prior.save_new(output, dict(
        schema="goal43_K4_legacy_Conv3_target_free_availability_v1",
        status="closed_missing_activity_in_registered_window", registration=attempt["registration"],
        preserved_first_attempt=failed, review_source=audit.prior.bind(__file__),
        exact_presented_JPEGs=len(indices), ownTRAIN_sources=len(sources), window_overlap_ticks=overlap.tolist(),
        legacy_forward=lock["legacy_forward"], arms=arms, ownTRAIN_targets_opened=False,
        held_outcomes_read=False, behavior_scores_computed=False, new_native_paths=0,
        implication="The fixed early input cannot distinguish images. Later-bin activity is reported only as "
                    "archived support, with no changed window, decoder, behavioral comparison or native promotion.",
        first_attempt_process_seconds=attempt["process_seconds"],
        review_process_seconds=process_time()-start, review_wall_seconds=perf_counter()-wall,
        recorded_at=audit.prior.now()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--first-attempt", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(review(args.first_attempt, args.sha256, args.output))
