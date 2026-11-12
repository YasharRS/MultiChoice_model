"""Measure whether the prelocked exact W0 late bins precede decisions and contain first events."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from tools import score_goal43_k4_late_potential as score


FOCAL_SHA = "dcecdd20c6563c67ef29857c1512b633a801c7dd38435ec22722bdab6af40341"
LOCK_SHA = "f4b73b1c552164ba279754506fde6f8b2be9fcfa9e541ff2418d6e654efb3cd3"
p, layer = score.p, score.layer


def run(output):
    cpu, wall = process_time(), perf_counter()
    output = score.base.fresh(output)
    lock_ref = score.base.record(score.OUT / "k4_exact_W0_late_cue_scoring_registration_01.json", LOCK_SHA)
    lock = p.read(p.checked(lock_ref))
    old_ref = score.base.record(score.OUT.parent / "pooled_human_fit_20261112_v41/k4_focal_native_rivals_01.json", FOCAL_SHA)
    old = p.read(p.checked(old_ref))
    p.require(not old["held_outcomes_read"] and not old["raw_human_rows_opened"]
              and old["original_choices_changed"] == 0 and old["new_native_paths"] == 0,
              "Exact prior archived W0 choices required")
    layer_lock = p.read(p.checked(lock["layer_registration"]))
    cache, frozen, _, samples, ids, _, _, _, scope = layer.source_plan(layer_lock, lock["trained"])
    p.require(scope == lock["source_0_scope"], "Original ownTRAIN scope differs")
    owned = {image: row for row, image in enumerate(ids)}
    events = np.empty((len(ids), 30, 400), dtype=np.uint16)
    seen = set()
    sources = []
    with p.reserve(p.archive.WORK / "cpu_fit_slots", timeout=60), p.threadpool_limits(limits=1):
        for chunk in cache["chunks"]:
            rows_ref = layer.source_ref(chunk, "rows")
            rows = p.read(p.checked(rows_ref))
            selected = [(offset, row["row_index"]) for offset, row in enumerate(rows)
                        if row["split"] == "test_noisy" and row["row_index"] in owned]
            if not selected:
                continue
            indices = [image for _, image in selected]
            p.require(len(rows) == chunk["n"] and len(indices) == len(set(indices))
                      and not seen.intersection(indices)
                      and all(rows[offset]["input"] == frozen[image]["input"]
                              and all(rows[offset][field] == samples[image][field] for field in p.archive.SOURCE_FIELDS)
                              for offset, image in selected), "Archived Conv3 sample alignment differs")
            archive = dict(path=chunk["array_path"], sha256=chunk["sha256"])
            with np.load(p.checked(archive), allow_pickle=False) as data:
                count = data["trained__global_sum"]
                p.require(count.dtype == np.uint16 and count.shape == (len(rows), 30, 400),
                          "Exact Conv3 first-event storage differs")
                events[[owned[image] for image in indices]] = count[[offset for offset, _ in selected]]
            sources.append(dict(rows=rows_ref, counts=archive))
            seen.update(indices)
    p.require(seen == set(ids) and len(ids) == 560 and np.all(events.sum(axis=1, dtype=np.int64) <= 225),
              "Archived Conv3 coverage or first-event limit differs")
    results = {}
    for label in (2, 3):
        images = {image for image in ids if samples[image]["label"] == label and samples[image]["noise_level"] == .92}
        count = events[[owned[image] for image in sorted(images)]]
        before = count[:, :8].sum(axis=(1, 2), dtype=np.int64)
        late = count[:, 8:10].sum(axis=(1, 2), dtype=np.int64)
        native = [row for row in old["paths"] if row["label"] == label]
        p.require(len(images) == 28 and len(native) == 280
                  and {(r["index"], r["repeat"]) for r in native} == {(i, repeat) for i in images for repeat in range(10)}
                  and all(r["source_id"] == samples[r["index"]]["source_id"] for r in native),
                  "Original focal W0 native support differs")
        unique = [row for row in native if row["choice"] >= 0]
        p.require(all(row["decision_tick"] is not None for row in unique), "Unique choices need a decision tick")
        results[p.archive.CLASSES[label]] = dict(images=len(images),
            images_with_fresh_first_events=int((late > 0).sum()), median_late_first_events=float(np.median(late)),
            median_late_active_channels=float(np.median(np.count_nonzero(count[:, 8:10].sum(1), axis=1))),
            median_fraction_unlatched_before_late=float(np.median(1. - before / 90000.)),
            early_late_total_event_Pearson_r=float(np.corrcoef(before, late)[0, 1]),
            archived_native_paths=len(native), unique_choices=len(unique),
            unique_at_or_after_bin_start=sum(row["decision_tick"] >= score.LATE_EDGES[0] for row in unique),
            unique_at_or_after_bin_end=sum(row["decision_tick"] >= score.LATE_EDGES[-1] for row in unique))
    return p.save_new(output, dict(schema="goal43_exact_W0_late_cue_target_free_timing_v1",
        status="verified_archived_W0_first_events_and_decision_clock", scoring_registration=lock_ref,
        frozen_conv3=scope["frozen_raw_Conv3"], exact_archived_focal_R10=old_ref, selected_chunks=sources,
        late_bin_edges_ticks=list(score.LATE_EDGES), dt_ms=.1, per_class=results,
        source=p.bind(__file__), human_outcomes_opened=False, held_outcomes_opened=False,
        new_native_paths=0, process_seconds=process_time()-cpu, wall_seconds=perf_counter()-wall, recorded_at=p.now()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output))
