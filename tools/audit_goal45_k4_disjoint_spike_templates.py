"""Check whether more disjoint visual TRAIN sources stabilize the early W0 cue."""

from argparse import ArgumentParser
from time import perf_counter, process_time

from tools import audit_goal45_k4_spike_rival_affinity as spike
from tools import audit_goal45_k4_visual_rival_affinity as affinity
from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require

import numpy as np
from threadpoolctl import threadpool_limits


PLAN = affinity.OUT / "K4_disjoint_spike_templates_registration_01.json"
PRETARGET = affinity.OUT / "K4_disjoint_spike_templates_pretarget_01.json"
FEATURES = affinity.OUT / "K4_disjoint_spike_templates_scores_01.npz"
REPORT = affinity.OUT / "K4_disjoint_spike_templates_01.json"
SCHEMA = "goal45_K4_disjoint_visual_TRAIN_spike_rival_templates_v1"


def registration():
    prior_ref = bind(spike.REPORT)
    prior = read(checked(prior_ref))
    require(prior_ref["sha256"] == "69933b7676466807645135e25a40dd9292c386a85922e0f17a2f70288b60818b"
            and prior["result"]["gates"] == dict(pooled=True, all_groups=False, grouped_tail=True, both_focal=True)
            and not prior["held_outcomes_read"], "Need the exact near-pass causal spike result")
    lock = read(checked(prior["registration"]))
    return dict(schema=SCHEMA, status="locked_before_disjoint_template_score", source=bind(__file__),
                prior=prior_ref, spike_plan=prior["registration"], spike_source=bind(spike.__file__),
                visual_plan=lock["visual_plan"], method=bind(affinity.__file__), frozen_regional=lock["frozen_regional"],
                images=560, observations=11200, task="4class", context="source_0", template_sources=1496,
                fixed_change="Use all 1,496 canonical visual TRAIN sources disjoint from every presented source. "
                             "Take their existing .68 gray-noise views with the same first-six-bin regional "
                             "representation, unit cosine geometry and shared four class prototypes. Replace "
                             "only the template-estimation pool. Keep the original target, loss, scalar bound, "
                             "three source folds, cell centering, shuffles and focal directions.",
                guards=lock["gates"], raw_human_rows_allowed=False, held_outcomes_allowed=False,
                native_or_gpu_allowed=False)


def templates(cache):
    split = cache["splits"]
    manifest_ref = {name: dict(path=split[name]["samples_path"], sha256=split[name]["samples_sha256"])
                    for name in ("train_augmented", "test_noisy")}
    train, presented = (read(checked(manifest_ref[name])) for name in ("train_augmented", "test_noisy"))
    records = {row["row_index"]: row for row in train if row["noise_level"] == .68}
    sources = {row["source_id"] for row in records.values()}
    require(len(records) == len(sources) == 1496 and not sources & {row["source_id"] for row in presented}
            and np.bincount([row["label"] for row in records.values()]).tolist() == [374] * 4,
            "Visual TRAIN source identities must be balanced and disjoint from all presented sources")
    centers = np.zeros((4,3600),dtype=np.float64)
    seen, receipts = set(), []
    for chunk in cache["chunks"]:
        rows_ref = dict(path=chunk["rows_path"], sha256=chunk["rows_sha256"])
        rows = read(checked(rows_ref))
        selected = [(i,row) for i,row in enumerate(rows) if row["split"] == "train_augmented"
                    and row["row_index"] in records]
        if not selected:
            continue
        array_ref = dict(path=chunk["array_path"], sha256=chunk["sha256"])
        with np.load(checked(array_ref),allow_pickle=False) as store:
            region = store["trained__regional_sum"]
        require(len(rows) == chunk["n"] and region.shape == (len(rows),30,400,3,3)
                and region.dtype == np.uint8, "Frozen visual TRAIN Conv3 shape differs")
        for offset,row in selected:
            index = row["row_index"]
            require(index not in seen and all(value == records[index][key] for key,value in row.items())
                    and row["input"]["kind"] == "generated_visual_TRAIN",
                    "Wrong or duplicated canonical training row")
            value = region[offset,:spike.PREFIX].sum(axis=0).ravel().astype(np.float64)
            norm = np.linalg.norm(value)
            if norm > 0.:
                centers[row["label"]] += value / norm
            seen.add(index)
        receipts.append(dict(rows=rows_ref, array=array_ref, selected=len(selected)))
    norm = np.linalg.norm(centers,axis=1,keepdims=True)
    require(seen == records.keys() and (norm > 0.).all(), "Incomplete disjoint visual template archive")
    return centers / norm, receipts, manifest_ref


def run(digest):
    ref = bind(PLAN)
    lock = read(checked(ref))
    require(ref["sha256"] == digest and lock == registration()
            and not any(path.exists() for path in (PRETARGET,FEATURES,REPORT)), "Use the unchanged plan once")
    start, wall = process_time(), perf_counter()
    visual = read(checked(lock["visual_plan"]))
    with reserve(affinity.archive.WORK / "cpu_fit_slots",timeout=60), threadpool_limits(limits=1):
        ids,labels,noise,cells,groups,shuffles,_,rival = affinity.visual_design(visual)
        cache = read(checked(lock["frozen_regional"]))
        centers,archive,manifests = templates(cache)
        x,silent,presented = spike.prefix_activity(cache,read(checked(visual["pixels"])),ids)
        score = np.empty((3,len(ids),4))
        raw = x @ centers.T
        for group in range(3):
            current = raw.copy()
            for cell in range(20):
                rows = cells == cell
                current[rows] -= raw[rows & (groups != group)].mean(axis=0)
            score[group] = np.where(rival,current,0.)
        with FEATURES.open("xb") as stream:
            np.savez_compressed(stream,indices=ids,affinity=score,template=centers,labels=labels,noise=noise,groups=groups)
        before = save_new(PRETARGET,dict(registration=ref, visual_scores=bind(FEATURES), template_chunks=archive,
                                         original_manifests=manifests, presented_chunks=presented,
                                         human_choice_values_opened=False))
        with np.load(checked(visual["targets"]),allow_pickle=False) as stored:
            full = stored["full"]
        np.testing.assert_array_equal(np.flatnonzero(full.sum(axis=1)),ids)
        counts = np.rint(full[ids]*11200).astype(np.int64)
        np.testing.assert_array_equal(counts.sum(axis=1),20)
        np.testing.assert_allclose(full[ids],counts/11200.,rtol=0.,atol=1e-12)
        result = affinity.compare((counts/20.)[shuffles],score,rival,cells,groups,labels,noise)
        prior = read(checked(lock["prior"]))["result"]
        np.testing.assert_allclose(result["baseline"],prior["baseline"],rtol=0.,atol=1e-12)
    return save_new(REPORT,dict(schema=SCHEMA,status="ownTRAIN_complete",registration=ref,pretarget=before,
        images=len(ids),observations=int(counts.sum()),silent_prefix=silent,result=result,
        earlier_small_spike_templates=prior["candidate"],actual_process_seconds=process_time()-start,
        wall_seconds=perf_counter()-wall,raw_human_rows_read=False,held_outcomes_read=False,new_native_paths=0,
        fit_accepted=False,recorded_at=now()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register","run"))
    parser.add_argument("--digest")
    args = parser.parse_args()
    print(save_new(PLAN,registration()) if args.action == "register" else run(args.digest))
