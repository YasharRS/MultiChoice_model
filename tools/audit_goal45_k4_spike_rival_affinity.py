"""Replay the qualified visual rival-affinity diagnostic on causal W0 spikes."""

from argparse import ArgumentParser
from pathlib import Path, PurePosixPath
from time import perf_counter, process_time

from tools import audit_goal39_raw_regional_signal as raw
from tools import audit_goal45_k4_visual_rival_affinity as affinity
from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require

import numpy as np
from threadpoolctl import threadpool_limits


PLAN = affinity.OUT / "K4_spike_rival_affinity_registration_01.json"
PRETARGET = affinity.OUT / "K4_spike_rival_affinity_pretarget_01.json"
FEATURES = affinity.OUT / "K4_spike_rival_affinity_scores_01.npz"
REPORT = affinity.OUT / "K4_spike_rival_affinity_01.json"
SCHEMA = "goal45_K4_causal_spike_rival_affinity_v1"
PREFIX = 6


def registration():
    visual_ref = bind(affinity.REPORT)
    visual = read(checked(visual_ref))
    require(visual_ref["sha256"] == "ad859047697492f2983b924e1b2d031c2bf378f8fdfc19c64429d3edf076e5b6"
            and visual["result"]["supports_spike_cue"] and not visual["held_outcomes_read"],
            "The exact pre-registered visual affinity result must first qualify")
    visual_plan = read(checked(visual["registration"]))
    prior = read(checked(visual_plan["original_localization"]))["tasks"][affinity.archive.TASK]["provenance"]
    cache_ref = prior["spike_cache_proof"]
    cache = read(checked(cache_ref))
    require(cache_ref["sha256"] == raw.MANIFESTS[affinity.archive.TASK][0]
            and cache["cases"]["trained"] == prior["identity"]
            and cache["status"] == "verified" and not cache["human_data_used"], "Exact frozen W0 regional bank required")
    return dict(schema=SCHEMA, status="locked_before_new_spike_score", source=bind(__file__),
                method=bind(affinity.__file__), visual_comparator=visual_ref, visual_plan=visual["registration"],
                frozen_regional=cache_ref, task="4class", context="source_0", images=560, observations=11200,
                representation="Sum exact 3x3 Conv3 first-event counts in the first six completed bins. "
                               "The original input starts at 50ms and this prefix ends at 250ms. L2 normalize "
                               "nonzero rows for cosine geometry only. Silent rows stay zero. No Wang input change.",
                selection="Reuse the qualified analysis unchanged with spike-derived class centroids, the same three "
                          "source groups, 68% template views, wrong alternatives and original 499 profile shuffles. "
                          "Complementary images fit the one bounded nonnegative slope. Retain class/noise "
                          "difficulty and compare against the same class/noise conditional wrong-frequency control.",
                gates=visual_plan["guards"], held_outcomes_allowed=False, native_or_gpu_allowed=False)


def prefix_activity(cache, pixels, ids):
    position = {index:i for i,index in enumerate(ids)}
    pixel = {row["index"]:row for row in pixels["rows"]}
    output = np.empty((len(ids),3600), dtype=np.float64)
    seen, proof = set(), []
    for chunk in cache["chunks"]:
        rows_ref = dict(path=chunk["rows_path"], sha256=chunk["rows_sha256"])
        rows = read(checked(rows_ref))
        selected = [(i, row) for i, row in enumerate(rows)
                    if row["split"] == "test_noisy" and row["row_index"] in position]
        if not selected:
            continue
        array_ref = dict(path=chunk["array_path"], sha256=chunk["sha256"])
        with np.load(checked(array_ref), allow_pickle=False) as store:
            region = store["trained__regional_sum"]
        require(len(rows) == chunk["n"] and region.shape == (len(rows),30,400,3,3)
                and region.dtype == np.uint8, "Frozen W0 event shape differs")
        for offset,row in selected:
            index = row["row_index"]
            jpeg = pixel[index]
            require(index not in seen and row["input"]["kind"] == "original_TEST_file"
                    and row["input"]["image_sha256"] == jpeg["sha256"]
                    and PurePosixPath(jpeg["relative_path"]) == PurePosixPath("4-class/4-class/test_noisy") / row["input"]["relative_path"]
                    and all(row[field] == jpeg[field] for field in affinity.archive.SOURCE_FIELDS),
                    "Archived Conv3 index or exact presented image identity differs")
            output[position[index]] = region[offset,:PREFIX].sum(axis=0).ravel()
            seen.add(index)
        proof.append(dict(rows=rows_ref, array=array_ref, selected=len(selected)))
    require(seen == set(ids), "Every original ownTRAIN image needs its exact spike prefix")
    norm = np.linalg.norm(output,axis=1,keepdims=True)
    return np.divide(output,norm,out=np.zeros_like(output),where=norm > 0.), int((norm == 0.).sum()), proof


def run(digest):
    ref = bind(PLAN)
    lock = read(checked(ref))
    require(ref["sha256"] == digest and lock == registration()
            and not any(path.exists() for path in (PRETARGET,FEATURES,REPORT)), "Use the unchanged prospective plan once")
    start, wall = process_time(), perf_counter()
    visual = read(checked(lock["visual_plan"]))
    with reserve(affinity.archive.WORK / "cpu_fit_slots", timeout=60), threadpool_limits(limits=1):
        ids,labels,noise,cells,groups,shuffles,_,rival = affinity.visual_design(visual)
        cache = read(checked(lock["frozen_regional"]))
        x,silent,proof = prefix_activity(cache,read(checked(visual["pixels"])),ids)
        score = np.empty((3,len(ids),4))
        for group in range(3):
            fit = groups != group
            centers = np.stack([x[fit & (noise == .68) & (labels == i)].mean(axis=0) for i in range(4)])
            norm = np.linalg.norm(centers,axis=1,keepdims=True)
            require((norm > 0.).all(), "Empty spike prototype")
            scores = x @ (centers / norm).T
            for cell in range(20):
                rows = cells == cell
                scores[rows] -= scores[rows & fit].mean(axis=0)
            score[group] = np.where(rival,scores,0.)
        with FEATURES.open("xb") as stream:
            np.savez_compressed(stream,indices=ids,affinity=score,labels=labels,noise=noise,groups=groups)
        before = save_new(PRETARGET,dict(registration=ref, visual_scores=bind(FEATURES), archive_chunks=proof,
                                       first_bins=PREFIX, silent_prefix=silent, human_choice_values_opened=False))
        with np.load(checked(visual["targets"]),allow_pickle=False) as stored:
            full = stored["full"]
        np.testing.assert_array_equal(np.flatnonzero(full.sum(axis=1)),ids)
        counts = np.rint(full[ids]*11200).astype(np.int64)
        np.testing.assert_array_equal(counts.sum(axis=1),20)
        np.testing.assert_allclose(full[ids],counts/11200.,rtol=0.,atol=1e-12)
        result = affinity.compare((counts/20.)[shuffles],score,rival,cells,groups,labels,noise)
        visual_result = read(checked(lock["visual_comparator"]))["result"]
        np.testing.assert_allclose(result["baseline"],visual_result["baseline"],rtol=0.,atol=1e-12)
    return save_new(REPORT,dict(schema=SCHEMA,status="ownTRAIN_complete",registration=ref,pretarget=before,
        images=len(ids),observations=int(counts.sum()),silent_prefix=silent,result=result,
        frozen_visual_rival_affinity=visual_result["candidate"], actual_process_seconds=process_time()-start,
        wall_seconds=perf_counter()-wall, raw_human_rows_read=False, held_outcomes_read=False, new_native_paths=0,
        fit_accepted=False, recorded_at=now()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register","run"))
    parser.add_argument("--digest")
    args = parser.parse_args()
    print(save_new(PLAN,registration()) if args.action == "register" else run(args.digest))
