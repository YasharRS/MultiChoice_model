"""Measure the source stability and added response support of the archived K4 t6 improvement."""

from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.special import rel_entr

from tools import audit_goal44_k4_deadline as prior
from tools import audit_goal39_image_choice_localization as grouped
from tools.compare_goal38_sensory_reporting import save_new
from tools.kaggle_parallel_vision import now


PLAN = prior.PLAN.with_name("K4_t6_source_stability_registration_02.json")
OUT = prior.RESULT.with_name("K4_t6_source_stability_01.json")
LOCALIZATION = grouped.OUT / "image_choice_localization_01.json"
LOCALIZATION_SHA = "4a4559c00dca368190b6cb34f3cf6180bc7604449d4df006f8d6c8b3c19a95e1"
DEADLINE_SHA = "d12ba4e7ac09929d6763141f51a029a343acc7f9877602402a35ba16b45542c5"
B = 5000
SEED = 20261112
METRICS = ("choice_jsd", "accuracy_mae", "easy_accuracy_mae", "max_response_bias",
           "tie_fraction", "timeout_fraction")


def plan():
    localization = prior.reference(LOCALIZATION)
    deadline = prior.reference(prior.RESULT)
    prior.require(localization["sha256"] == LOCALIZATION_SHA and deadline["sha256"] == DEADLINE_SHA,
                  "Original exact ownTRAIN files required")
    provenance = prior.read(LOCALIZATION)["tasks"]["4class"]["provenance"]
    receipt = prior.read(prior.bound(prior.read(prior.RESULT)["registration"]))
    inputs = receipt["inputs"]
    prior.require(provenance["native_endpoints"] == inputs["protected"] and provenance["protocol"] == inputs["protocol"]
                  and provenance["train_signature"] == prior.TRAIN_SIGNATURE,
                  "The original human and W0 archive contexts differ")
    return dict(schema="goal44_K4_t6_source_stability_v1", status="locked_before_source_stability_score",
                source=prior.reference(Path(__file__)), paired_source=prior.reference(Path(prior.__file__)),
                grouping_source=prior.reference(Path(grouped.inner_assignment.__code__.co_filename)),
                deadline=deadline, localization=localization, inputs=inputs, ownTRAIN_targets=provenance["targets"],
                bootstrap_draws=B, seed=SEED,
                design="Compare exact ownTRAIN W0 repeat 0 with t6 plus the locked deadline response. Stratify "
                       "paired whole-source resampling by class; all five noises and the same observed human aggregate "
                       "and native stream stay together. Report 95% percentile intervals and the original three "
                       "source-group contrasts. Contrast the complete ten actual W0 repeats only for response "
                       "coverage on each changed image, not as a paired t6 frequency estimate.",
                scope="Conditional on the adaptively selected archival arms and one t6 repeat. The intervals reflect "
                      "source resampling only, not neural seed, participant or selection uncertainty. No held "
                      "human targets, time/RT/confidence refit, new model or remote run.")


def response(row):
    choice = row["choice"]
    states = (choice in range(4), bool(row["tie"]), bool(row["timeout"]))
    prior.require(sum(states) == 1, "Invalid original readout state")
    return choice if states[0] else prior.TIE if states[1] else prior.TIMEOUT


def r10_support(ref, own):
    support = {i: np.zeros(6, dtype=int) for i in own}
    seen = {i: set() for i in own}
    streams = {i: set() for i in own}
    with prior.bound(ref, prior.ENDPOINTS_SHA256).open(encoding="utf-8-sig") as stream:
        for line in stream:
            row = json.loads(line)
            i = row["index"]
            if i not in own:
                continue
            physical = row["physical_native_path"]
            prior.case_locked_readout.require_row_policy(row, prior.PRIMARY)
            prior.require(all(row[k] == own[i][k] for k in ("source_id","label","noise_level"))
                          and row["task"] == "4class" and physical["version"] == 1
                          and row["batch"] == physical["batch"] and row["slot"] == physical["slot"]
                          and row["native_seed"] == physical["seed"] == prior.SEED
                          and row["repeat"] not in seen[i] and (physical["seed"],physical["slot"]) not in streams[i],
                          "W0 repeat identity or pairing changed")
            if row["repeat"] == 0:
                prior.require(row["slot"] == own[i]["slot"] and response(row) == response(own[i]),
                              "W0 repeat-zero outcome or physical slot changed")
            seen[i].add(row["repeat"])
            streams[i].add((physical["seed"],physical["slot"]))
            support[i][response(row)] += 1
    prior.require(all(x == set(range(10)) for x in seen.values()), "Incomplete original W0 actual repeats")
    return support


def metrics(human, native):
    # Arrays have class, noise, outcome as their last three axes.
    middle = .5*(human+native)
    jsd = (rel_entr(human,middle)+rel_entr(native,middle)).sum(axis=-1)/(2*np.log(2.))
    error = np.abs(np.diagonal((native-human)[...,:4],axis1=-3,axis2=-1))
    bias = np.abs((native-human).mean(axis=(-3,-2))[...,:4]).max(axis=-1)
    rejects = native.mean(axis=(-3,-2))
    return np.stack((jsd.mean(axis=(-2,-1)),error.mean(axis=(-2,-1)),error[...,:2,:].mean(axis=(-2,-1)),
                     bias,rejects[...,prior.TIE],rejects[...,prior.TIMEOUT]), axis=-1)


def run(digest):
    cpu, wall = process_time(), perf_counter()
    lock = prior.reference(PLAN)
    design = prior.read(PLAN)
    prior.require(lock["sha256"] == digest and not OUT.exists() and
                  {k:v for k,v in design.items() if k!="recorded_at"} == plan(), "Exact fresh registration required")
    inp = design["inputs"]
    fold = prior.read(prior.bound(inp["protocol"]))["tasks"]["4class"]["folds"]["source"][0]
    train = set(fold["train_ids"])
    arms = {arm:prior.load_endpoints(ref,train) for arm,ref in inp["endpoints"].items()}
    old, new = arms["W0"], arms["t6"]
    prior.require(fold["train_signature"] == prior.TRAIN_SIGNATURE and old.keys() == new.keys() and
                  all(all(row[k] == new[i][k] for k in prior.PHYSICAL_FIELDS) for i,row in old.items()),
                  "Exact ownTRAIN and matched stimulus streams required")
    locked = prior.read(prior.bound(design["deadline"]))
    fallback = {r["index"]:prior.CLASSES.index(r["fallback_choice"])
                for r in locked["arms"]["t6"]["replay"] if r["fallback_choice"] is not None}
    support = r10_support(inp["protected"], old)
    with np.load(prior.bound(design["ownTRAIN_targets"]),allow_pickle=False) as arrays:
        target = arrays["full"]
    ids = sorted(old)
    prior.require(target.shape == (720,4) and list(np.flatnonzero(target.sum(1))) == ids, "Wrong target scope")
    counts = np.rint(target * (560*20)).astype(int)
    np.testing.assert_allclose(target*(560*20),counts,rtol=0.,atol=1e-9)
    np.testing.assert_array_equal(counts[ids].sum(1),np.full(len(ids),20))
    source_map = {}
    for i,row in old.items():
        source_map.setdefault(row["source_id"],[]).append(i)
    sources = sorted(source_map)
    levels = tuple(sorted({v["noise_level"] for v in old.values()}))
    indices = np.array([sorted(source_map[s],key=lambda i:old[i]["noise_level"]) for s in sources])
    labels = np.array([old[row[0]]["label"] for row in indices])
    prior.require(len(sources)==112 and all(tuple(old[i]["noise_level"] for i in row)==levels for row in indices)
                  and all(len({old[i]["label"] for i in row})==1 for row in indices), "Incomplete source profiles")
    source_groups = grouped.inner_assignment([dict(source_id=s,true_label_vision=int(k)) for s,k in
                                              zip(sources,labels,strict=True)], "source",4)
    group = np.array([source_groups[s] for s in sources])
    before = {i:response(r) for i,r in old.items()}
    after = {i:fallback.get(i,response(r)) for i,r in new.items()}
    outcomes = np.stack([np.array([mapping[int(i)] for i in indices.flat]).reshape(indices.shape)
                         for mapping in (before,after)])
    human = np.pad(counts[indices]/20,((0,0),(0,0),(0,2)))
    model = np.eye(6)[outcomes]
    strata = np.array([np.flatnonzero(labels==k) for k in range(4)])
    prior.require(strata.shape==(4,28), "Original class/source strata changed")

    def scores_at(rows):
        h = human[rows].mean(axis=-3)
        n = model[:,rows].mean(axis=-3)
        return metrics(h,n)

    measured = scores_at(strata)
    for j,arm in enumerate(("W0","t6")):
        expected = locked["arms"][arm]["with_fallback"]
        prior.require(all(abs(measured[j,k]-expected[name])<=prior.TOLERANCE for k,name in
                          enumerate(METRICS) if name!="easy_accuracy_mae"), "Published pooled scores differ")
    rng = np.random.default_rng(SEED)
    draws = strata[np.arange(4)[None,:,None],rng.integers(0,28,(B,4,28))]
    boot = np.concatenate([scores_at(chunk) for chunk in np.array_split(draws,10)],axis=1)
    delta = boot[1]-boot[0]
    groups = []
    for g in sorted(set(group)):
        h = np.stack([human[(labels==k)&(group==g)].mean(axis=0) for k in range(4)])
        n = np.stack([model[:,(labels==k)&(group==g)].mean(axis=1) for k in range(4)],axis=1)
        local = metrics(h,n)
        groups.append(dict(group=int(g), sources=int((group==g).sum()),
                           candidate_minus_reference=dict(zip(METRICS,(local[1]-local[0]).tolist(),strict=True))))
    changes = [i for i in ids if before[i]!=after[i]]
    novel = [i for i in changes if after[i]<4 and support[i][after[i]]==0]
    lost_easy = [i for i in changes if old[i]["noise_level"]<=.74 and before[i]==old[i]["label"]]
    gained_easy = [i for i in changes if old[i]["noise_level"]<=.74 and after[i]==old[i]["label"]]
    novel_human = [i for i in novel if counts[i,after[i]]>0]
    result = dict(schema="goal44_K4_t6_source_stability_result_v1",status="verified_archived_ownTRAIN_diagnostic",
                  registration=lock, sources=len(sources), images=len(ids), human_observations=int(counts.sum()),
                  W0_R10_verified_ownTRAIN_paths=sum(int(v.sum()) for v in support.values()),
                  absolute={arm:dict(zip(METRICS,score.tolist(),strict=True)) for arm,score in
                            zip(("W0","t6"),measured,strict=True)},
                  candidate_minus_reference_source95={
                    name:dict(delta=float(measured[1,k]-measured[0,k]),
                              interval=np.quantile(delta[:,k],[.025,.975]).tolist())
                    for k,name in enumerate(METRICS)}, groups=groups,
                  support=dict(changed_paths=len(changes),ordinary_or_deadline_new_option_against_W0_R10=len(novel),
                               such_options_observed_in_humans=len(novel_human),
                               such_options_human_wrong=sum(old[i]["label"]!=after[i] for i in novel_human),
                               changed_previously_correct_easy=len(lost_easy),new_correct_easy=len(gained_easy)),
                  held_outcomes_read=False, new_native_paths=0, candidate_fits=0, human_fit_accepted=False,
                  actual_process_seconds=process_time()-cpu,wall_seconds=perf_counter()-wall)
    save_new(OUT,result)
    return dict(report=prior.reference(OUT),intervals=result["candidate_minus_reference_source95"],support=result["support"])


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="action",required=True)
    sub.add_parser("register")
    sub.add_parser("audit").add_argument("--sha256",required=True)
    args=parser.parse_args()
    print(save_new(PLAN,dict(**plan(),recorded_at=now())) if args.action=="register" else run(args.sha256))

