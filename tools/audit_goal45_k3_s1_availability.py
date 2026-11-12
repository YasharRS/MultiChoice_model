"""Test the archived S1 mid-window cue against actual t11 decision availability."""

from argparse import ArgumentParser
import json
import re
from time import perf_counter, process_time

from tools import audit_goal45_matched_early_affinity as matched
from tools import audit_goal45_k3_image_only_snn_difficulty as difficulty
from tools import audit_goal45_k3_s1_image_difficulty as s1
from tools import goal39_k3_archive as native
from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require

import numpy as np
from threadpoolctl import threadpool_limits


OUT, OWNED = s1.OUT, s1.OWNED
PLAN = OUT / "K3_s1_causal_availability_registration_01.json"
PRETARGET = OUT / "K3_s1_causal_availability_pretarget_01.json"
REPORT = OUT / "K3_s1_causal_availability_01.json"
SCHEMA = "goal45_K3_S1_causal_availability_v1"
IMAGE_INDEX = re.compile(rb'"index"\s*:\s*(\d+)')
ENDPOINTS_MS = (166.7, 500., 1000.)


def registration():
    early_ref = matched.fixed(matched.paths("3class")[-1], "e229bb05a45c080a69e399125fa6f24d833f2fd9a20eeee620bb5eca5ccc8d29")
    full_ref = matched.fixed(s1.REPORT, "02789c938bed7ed64e8ef5d41bceb3275dc223c113ef1b9790e7e96f71d070c6")
    early, full = map(read, (checked(early_ref), checked(full_ref)))
    lock = read(checked(full["registration"]))
    require(early["correct_frequency"]["S1_count"]["stable_correct_frequency_signal"] is False
            and full["results"]["count"]["source_stable_gain"] is False
            and all(not x["held_outcomes_read"] for x in (early, full)), "Require both exact earlier cue anchors")
    archive = matched.fixed(native.ARCHIVE_REGISTRATION, native.ARCHIVE_REGISTRATION_SHA256)
    archive_data = read(checked(archive))
    original = matched.fixed(native.REGISTRATION, native.REGISTRATION_SHA256)
    scope = read(checked(original))
    require(archive_data["ownTRAIN_signature"] == native.protected.SIGNATURE
            and archive_data["native_endpoints"] == scope["inputs"]["t11_endpoints"],
            "Original t11 verified path or scope differs")
    return dict(schema=SCHEMA, status="locked_before_midpoint_outcome_score", task="3class", context="source_0",
                sources=[bind(p) for p in (__file__, matched.__file__, difficulty.__file__, native.__file__)],
                early=early_ref, full=full_ref, inputs=lock["inputs"], bank=lock["bank"], original=original,
                archive=archive, endpoints=archive_data["native_endpoints"], images=420, observations=8400,
                prefix_end_ms_since_onset=list(ENDPOINTS_MS), new_test="One first-15-bin S1 count predictor. "
                    "Use the two complete archived feature epochs together (36 counts), ending 500ms after onset. "
                    "Reproduce the existing early and whole-window scores. Apply the same ownTRAIN-only blind Ridge1, "
                    "grouped controls and 499 source-profile shuffles. No search over windows.",
                availability="Count exact protected t11 R0 unique decisions made strictly before each feature is "
                    "complete. Decisions exactly at the boundary are a separate category. Report timeout/tie separately. "
                    "No new decisions or same-path causal interpretation. No held outcomes or model-fit claims.",
                held_outcomes_allowed=False, raw_human_rows_allowed=False, native_or_gpu_allowed=False)


def availability(lock, samples, ids):
    archive = read(checked(lock["archive"]))
    inventory = read(checked(archive["exact_job_inventory"]))
    require(inventory["version_number"] == 1 and inventory["session_status"] == "COMPLETE"
            and inventory["backup_complete"], "Protected exact native run unavailable")
    wanted = set(ids.tolist())
    states = {}
    with checked(lock["endpoints"]).open("rb") as stream:
        for line in stream:
            index = IMAGE_INDEX.search(line)
            require(index is not None, "A protected endpoint has no stimulus index")
            key = int(index[1])
            if key not in wanted:
                continue
            row = json.loads(line)
            if row["repeat"] != 0:
                continue
            require(key not in states and all(row[name] == samples[key][name] for name in OWNED.FIELDS)
                    and row["physical_native_path"] == dict(ref=inventory["ref"], version=1, batch=row["batch"],
                        slot=row["slot"], seed=native.NATIVE_SEED) and row["slot"] == row["expected_slot"],
                    "Incorrect or duplicated native source, seed or slot")
            native.require_row_policy(row, native.raw_archive.POLICY)
            choice, tie, timeout = (row[k] for k in ("choice", "tie", "timeout"))
            require(type(choice) is int and -1 <= choice < 3 and type(tie) is type(timeout) is bool
                    and int(choice >= 0) + int(tie) + int(timeout) == 1, "Invalid native choice categories")
            latency = row["L_s"]
            require((latency is None) == (choice < 0) and
                    (latency is None or np.isfinite(latency) and latency >= 0.), "Invalid native decision latency")
            states[key] = (None if latency is None else 1000. * latency, tie, timeout)
    require(set(states) == wanted, "Incomplete exact protected R0 support")
    report = {}
    scopes = dict(pooled=ids, easy=[i for i in ids if samples[i]["noise_level"] <= .74],
                  high=[i for i in ids if samples[i]["noise_level"] >= .86])
    for window in ENDPOINTS_MS:
        summary = {}
        for name, subset in scopes.items():
            rows = [states[i] for i in subset]
            latencies = np.array([ms for ms, _, _ in rows if ms is not None])
            same = np.isclose(latencies, window, atol=1e-7, rtol=0.)
            summary[name] = dict(images=len(rows), before=int(np.count_nonzero((latencies < window) & ~same)),
                                 exactly_at=int(np.count_nonzero(same)), after=int(np.count_nonzero((latencies > window) & ~same)),
                                 ties=sum(tie for _, tie, _ in rows), timeouts=sum(timeout for _, _, timeout in rows))
            counts = summary[name]
            require(sum(value for key, value in counts.items() if key != "images") == len(rows), "Lost a native path")
        report[str(window)] = summary
    return report


def run(digest):
    ref = bind(PLAN)
    lock = read(checked(ref))
    require(ref["sha256"] == digest and lock == registration() and not PRETARGET.exists() and not REPORT.exists(),
            "Use the unchanged timing registration once")
    start, wall = process_time(), perf_counter()
    with reserve(OWNED.WORK / "cpu_fit_slots", timeout=60), threadpool_limits(limits=1):
        samples, ids, folds = OWNED.scope_metadata(lock["inputs"])
        labels, noise, cells, groups, shuffles = OWNED.group_rows(samples, ids)
        cues, _ = s1.s1.read_bank(lock["bank"], ids)
        counts = cues[:, 1]
        require(counts.shape == (420, 54), "Original epoch-specific S1 count geometry differs")
        timing = availability(lock, samples, ids)
        before = save_new(PRETARGET, dict(registration=ref, counts=OWNED.seal_array(counts),
            shuffles=OWNED.seal_array(shuffles), native_availability=timing,
            human_choice_values_opened=False, recorded_at=now()))
        human = OWNED.own_train_targets(lock["inputs"]["sealed_ownTRAIN_counts"], ids, groups, folds)
        y = human[np.arange(len(ids)), labels][shuffles]
        results = {str(ms): difficulty.score(counts[:, :k], y, noise, cells, groups)
                   for ms, k in zip(ENDPOINTS_MS, (18, 36, 54), strict=True)}
        anchors = (read(checked(lock["early"]))["correct_frequency"]["S1_count"],
                   read(checked(lock["full"]))["results"]["count"])
        for ms, anchor in zip((ENDPOINTS_MS[0], ENDPOINTS_MS[-1]), anchors, strict=True):
            for scope, scores in results[str(ms)]["scores"].items():
                np.testing.assert_allclose(list(scores.values()), list(anchor["scores"][scope].values()), atol=1e-12, rtol=0.)
            np.testing.assert_allclose(results[str(ms)]["source_shuffle_tail"], anchor["source_shuffle_tail"], atol=1e-12, rtol=0.)
        middle = results["500.0"]
        supports = middle["source_shuffle_tail"] <= .05 and all(middle["guards"].values())
    return save_new(REPORT, dict(schema=SCHEMA, status="ownTRAIN_timing_screen_complete", registration=ref,
        pretarget=before, results=results, timing=timing, supports_separate_late_physical_proposal=supports,
        images=len(ids), observations=len(ids)*20, raw_human_rows_read=False, held_outcomes_read=False,
        new_native_paths=0, fit_accepted=False, actual_process_seconds=process_time()-start,
        wall_seconds=perf_counter()-wall, recorded_at=now()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "run"))
    parser.add_argument("--digest")
    args = parser.parse_args()
    print(save_new(PLAN, registration()) if args.action == "register" else run(args.digest))
