"""Seal the protected t11 ON readouts for the paired native comparison."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from threadpoolctl import threadpool_limits

from behavioral.research import accumulated_readout as accumulated
from behavioral.research.case_locked_readout import apply_policy
from decision.readout import causal_rates
from tools import collect_goal43_t11_recurrence as collector
from tools import audit_goal42_k3_conv2_increment as own
from tools import build_goal41_k3_t11_focal_r10 as original
from tools import validate_goal43_t11_nominal as nominal
from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


OUT=nominal.OUT
SCHEMA="goal43_exact_t11_archived_ON_readout_bank_v1"
OLD_NOMINAL=OUT/"t11_archived_CUDA_accumulated_nominal_01.json"
OLD_NOMINAL_SHA="8c95c75ef816295b37f0616ed5a09067e3075572cb666462af2dad9614fc4a0d"
SCORING=OUT/"t11_native_scoring_registration_01.json"
DESIGN=dict(
    scope="All420 original source_0 ownTRAIN exact t11 R0 ON slots from archived complete v1, no new output or human outcomes.",
    arms="Original 20Hz gate; 1000ms fixed pooled winner; preregistered 250ms exposure accumulated readout with its protected "
         "CUDA blank boundary. This is the ON half of the pending paired system comparison.",
    requirements="Reproduce original 20Hz archive endpoints for every owned image, confirm both nominal conditions, "
                 "match all420 exact sensory schedules and slot identities. Preserve ties and omissions.",
    interpretation="Differences describe these same archived trajectories under fixed alternative readouts. "
                   "No behavioral score, no inferred OFF results, no fitted identity, and no held use.")


def plan():
    n=own.fixed(OLD_NOMINAL,OLD_NOMINAL_SHA)
    x=read(checked(n))
    require(x["preferred"]["eligible"] and x["background_unique"]<=1
            and not x["human_outcomes_opened"] and not x["held_outcomes_opened"],"Protected ON nominal proof differs")
    score=own.fixed(SCORING,collector.launcher.SCORING_SHA)
    _,archive=collector.original_inventory()
    return dict(schema=SCHEMA,status="locked_before_protected_ON_decode",design=DESIGN,original_nominal=n,
                scoring_registration=score,original_inventory=archive,
                sources=[bind(q) for q in (__file__,collector.__file__,accumulated.__file__)],
                human_outcomes_allowed=False,held_outcomes_allowed=False)


def encode(native):
    choice,tie,timeout=(native[k] for k in ("choice","tie","timeout"))
    require(np.all((choice>=0).astype(int)+tie.astype(int)+timeout.astype(int)==1),
            "Original choice states are not exhaustive")
    return np.where(tie,3,np.where(timeout,4,choice))


def run(registration,digest,output):
    cpu,wall=process_time(),perf_counter()
    output=nominal.output_path(output)
    reference=own.fixed(registration,digest)
    lock=read(checked(reference))
    require({k:v for k,v in lock.items() if k!="recorded_at"}==plan(),"Exact fixed ON lock differs")
    archive,inventory=collector.original_inventory()
    require(inventory==lock["original_inventory"],"Protected archive changed")
    refs=own.inputs()
    samples,ids,_=own.scope_metadata(refs)
    with np.load(checked(refs["frozen_t11_rates"]),allow_pickle=False) as z:
        np.testing.assert_array_equal(z["index"],ids)
        frozen=dict(zip(ids,z["physical_additional_rates_Hz"],strict=True))
    native_path=original.T11/"verified_native_01/wang-g33ax-3c-t11_endpoints.jsonl"
    exact_endpoint=own.fixed(native_path,original.ENDPOINT_SHA)
    endpoint={r["index"]:r for r in original.lines(checked(exact_endpoint)) if r["index"] in frozen}
    require(set(endpoint)==set(frozen) and all(x["repeat"]==0 for x in endpoint.values()),
            "Expected every original R0 owned row")
    before=read(checked(lock["original_nominal"]))
    boundary=before["boundary"]
    picked,batches=[],{}
    with reserve(OUT.parent/"cpu_fit_slots",timeout=60),threadpool_limits(limits=1):
        for b in collector.BATCHES:
            meta,raw,hz,proof=collector.original_batch(archive,b)
            require(meta["native_seed"]==nominal.CFG.seed and meta["decision_readout_policy"]==nominal.POLICY
                    and meta["input_window_ms"]==[50,1050.] and meta["index"]==b,"Archived ON physical identity differs")
            r=apply_policy(causal_rates(raw["pool_counts"],dt_ms=.1,pool_size=240),
                           raw["time_ms"],nominal.POLICY,window_ms=1000.)
            choice=encode(r)
            count=collector.fixed_counts(raw)
            accumulator=collector.decoded(raw,boundary)
            for slot,item in enumerate(meta["items"]):
                index=item["index"]
                if index not in frozen:
                    continue
                saved=endpoint[index]
                sample=samples[index]
                require(item["expected_slot"]==saved["slot"]==slot and saved["batch"]==b
                        and all(item[k]==saved[k]==sample[k] for k in ("label","noise_level","source_id"))
                        and int(choice[slot])==(3 if saved["tie"] else 4 if saved["timeout"] else saved["choice"]),
                        "Original matched slot or 20Hz result changed")
                np.testing.assert_array_equal(hz[slot],frozen[index])
                picked.append(dict(index=index,slot=slot,batch=b,label=sample["label"],noise=sample["noise_level"],
                                   original=int(choice[slot]),fixed=int(count[slot]),accumulated=int(accumulator[slot])))
            batches[str(b)]=proof
    require(len(picked)==420 and {x["index"] for x in picked}==set(ids),"Owned ON coverage differs")
    arms=("original","fixed","accumulated")
    focal=[x for x in picked if x["label"]==0 and x["noise"]==.92]
    return save_new(output,dict(schema=SCHEMA,status="verified_all_archived_ON_readouts",
        registration=reference,original_endpoints=exact_endpoint,original_inventory=inventory,
        original_blank_boundary=boundary,owned_rows=len(picked),focal_images=len(focal),
        counts={arm:{str(i):Counter(x[arm] for x in picked)[i] for i in range(5)} for arm in arms},
        focal_cow92={arm:{str(i):Counter(x[arm] for x in focal)[i] for i in range(5)} for arm in arms},
        choices_changed_from_original={arm:sum(x[arm]!=x["original"] for x in picked) for arm in arms},
        rows=sorted(picked,key=lambda x:x["index"]),batches=batches,
        new_native_paths=0,human_outcomes_opened=False,held_outcomes_opened=False,
        process_seconds=process_time()-cpu,wall_seconds=perf_counter()-wall,recorded_at=now()))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="action",required=True)
    for action in ("register","run"):
        cmd=sub.add_parser(action)
        cmd.add_argument("--output",type=Path,required=True)
        if action=="run":
            cmd.add_argument("--registration",type=Path,required=True)
            cmd.add_argument("--digest",required=True)
    args=vars(parser.parse_args())
    if args.pop("action")=="register":
        print(save_new(nominal.output_path(args["output"]),dict(**plan(),recorded_at=now())))
    else:
        print(run(**args))
