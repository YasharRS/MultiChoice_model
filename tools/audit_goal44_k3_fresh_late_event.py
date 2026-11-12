"""Check fresh late Conv3 event information about K3 ownTRAIN wrong alternatives."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter, process_time

from tools import audit_goal42_k3_conv2_increment as original
from tools import audit_goal44_k3_late_visual_nuisance as late_prior

import numpy as np
from scipy.linalg import solve
from threadpoolctl import threadpool_limits

from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


OUT = original.WORK / "pooled_human_fit_20261112_v44"
PRIOR_REPORT = OUT / "k3_late_visual_nuisance_01.json"
PRIOR_SHA = "2de3f0ad0f66d9b6a708d5f0d5992f7e0283d2ff979d8d601ed8dad4e7a74f9e"
SCHEMA = "goal44_k3_fresh_late_event_innovation_v1"
BASE, EARLY, CANDIDATE = "class_noise", "early_events", "early_plus_late_innovation"
BINS = 8
HALF_COUNT = .5
TOL = 1e-12


def fresh(path):
    path = Path(path).resolve()
    require(path.parent == OUT.resolve() and not path.exists(), "Use a fresh K3 study output")
    return path


def plan():
    ref = original.fixed(PRIOR_REPORT, PRIOR_SHA)
    result = read(checked(ref))
    require(result["status"] == "verified_late_only_target_free_projection"
            and not result["qualifies_separate_ownTRAIN_behavior_screen"]
            and not result["human_outcomes_opened"]
            and result["guards"]["all_easy_ranks_preserved"]
            and not result["guards"]["pooled_offset_gain"]
            and not np.any(late_prior.LATE[:BINS]) and np.all(late_prior.LATE[BINS:]),
            "Require exact prior late correction and time boundary")
    return dict(
        schema=SCHEMA, status="locked_before_features_or_ownTRAIN_targets", prerequisite=ref,
        sources=[bind(p) for p in (__file__, original.__file__, original.probe.__file__, late_prior.__file__)],
        inputs=original.inputs(), task=original.TASK, context=original.CONTEXT, images=420, sources_count=84,
        ownTRAIN_observations=8400, split_bin=BINS, split_offset_ms=late_prior.LATE_START_MS,
        representations="Same 400 channels × 3×3 regions. Sum distinct first events before the boundary and "
                        "sum only new first events after the boundary. No cumulative-state carryover into late block.",
        design="Per true class and original inner source fold, center early and late coordinates by TRAIN "
               "noise-cell means. Estimate one no-intercept scalar slope of late on early per coordinate in "
               "complementary TRAIN. Zero early variance gives slope zero. Subtract early-predicted late "
               "activity, then separately TRAIN-RMS-standardize and divide Gram matrices by active width. "
               "Compare original class/noise, the fixed early kernel and a fixed 50:50 early/late-innovation kernel. "
               "Labels and noise define diagnostic strata; this is not a deployed connector.",
        fitting="Direct binary conditional wrong-option ridge with fixed lambda 1, training wrong-count weighting "
                "and 0.5 pseudocount per rival for the TRAIN noise-cell prior. Clip probabilities to [0,1]. "
                "Difficulty is a separate unweighted class-correctness ridge using the same kernels and fixed lambda.",
        shuffles="Refit all models for the original 499 seed-zero full source-profile shuffles within class "
                 "and inner source group. All five noise rows move together. Primary paired late-minus-early "
                 "gain tests joint exchangeability, not conditional independence given early features.",
        gate="Positive conditional wrong Brier gain pooled and in every group and on Cow92, plus nonworse "
             "pooled and easy .68/.74 difficulty against both controls. Primary paired shuffle tail <=.05. "
             "A pass motivates a causal follow-up; late events may arrive after some actual t11 decisions.",
        raw_human_rows_allowed=False, held_outcomes_allowed=False, new_native_paths=0)


def register(output):
    return save_new(fresh(output),dict(**plan(),recorded_at=now()))


def event_banks(ref, samples, ids):
    cache = read(checked(ref))
    spec = cache["splits"]["test_noisy"]
    sample_ref = dict(path=spec["samples_path"], sha256=spec["samples_sha256"])
    frozen = read(checked(sample_ref))
    require(cache["status"] == "verified" and cache["task"] == original.TASK
            and cache["cases"]["trained"]["checkpoint_sha256"] == original.CHECKPOINT
            and cache["all_original_TEST_pixels_and_features_match"] and not cache["human_data_used"]
            and spec["n"] == len(frozen) == len(samples) == 540, "Expected protected Conv3 event bank")
    positions = {int(index): pos for pos,index in enumerate(ids)}
    early = np.empty((len(ids),3600),dtype=np.uint16)
    late = np.empty_like(early)
    seen, receipts = set(), []
    for chunk in cache["chunks"]:
        rows_ref = dict(path=chunk["rows_path"], sha256=chunk["rows_sha256"])
        rows = read(checked(rows_ref))
        selected = [(offset, row["row_index"]) for offset,row in enumerate(rows)
                    if row["split"] == "test_noisy" and row["row_index"] in positions]
        if not selected:
            continue
        for offset, index in selected:
            row = rows[offset]
            require(index not in seen and all(row[k] == frozen[index][k] == samples[index][k]
                                              for k in original.FIELDS)
                    and row["input"] == frozen[index]["input"]
                    and row["input"]["kind"] == "original_TEST_file", "Original cached JPEG or sample differs")
            seen.add(index)
        ref_ = dict(path=chunk["array_path"],sha256=chunk["sha256"])
        offsets, indices = zip(*selected,strict=True)
        with np.load(checked(ref_),allow_pickle=False) as arrays:
            raw = arrays["trained__regional_sum"]
            require(raw.dtype == np.uint8 and raw.shape == (len(rows),30,400,3,3),
                    "Unexpected regional event geometry")
            counts = raw[list(offsets)].reshape(len(offsets),30,3600)
        a = counts[:,:BINS].sum(1,dtype=np.uint16)
        b = counts[:,BINS:].sum(1,dtype=np.uint16)
        np.testing.assert_array_equal(a+b,counts.sum(1,dtype=np.uint16))
        require(int((a+b).max()) <= 25,"A region has repeated or impossible first events")
        output_rows = [positions[i] for i in indices]
        early[output_rows], late[output_rows] = a,b
        receipts.append(dict(rows=rows_ref, events=ref_, images=len(offsets)))
    require(seen == set(positions),"Protected ownTRAIN regional event support changed")
    return early.astype(float),late.astype(float),dict(rows=sample_ref,chunks=receipts)


def normalized_kernel(train, valid):
    rms = np.sqrt(np.mean(train**2,axis=0))
    active = rms > TOL
    x = train[:,active]/rms[active]
    y = valid[:,active]/rms[active]
    width = max(1,int(active.sum()))
    return (x@x.T/width,y@x.T/width), int(active.sum())


def operators(early, late, labels, cells, inner):
    for label in np.unique(labels):
        for fold in range(3):
            train = np.flatnonzero((labels==label)&(inner!=fold))
            valid = np.flatnonzero((labels==label)&(inner==fold))
            train_cell, valid_cell = ((cells[index,None]==cells[None,train]).astype(float) for index in (train,valid))
            require(np.all(valid_cell.sum(1)>0.),"Original TRAIN noise strata differ")
            train_cell /= train_cell.sum(1,keepdims=True)
            valid_cell /= valid_cell.sum(1,keepdims=True)
            a0,a1 = (early[index] - weights@early[train] for index,weights in ((train,train_cell),(valid,valid_cell)))
            b0,b1 = (late[index] - weights@late[train] for index,weights in ((train,train_cell),(valid,valid_cell)))
            energy = np.sum(a0*a0,axis=0)
            slope = np.divide(np.sum(a0*b0,axis=0),energy,out=np.zeros_like(energy),where=energy>TOL)
            fresh0, fresh1 = b0-a0*slope,b1-a1*slope
            # Independent normal-equation residual check, only on the complementary TRAIN coordinates.
            np.testing.assert_allclose(np.sum(a0*fresh0,axis=0),0.,rtol=0.,atol=1e-8)
            k0,width0 = normalized_kernel(a0,a1)
            k1,width1 = normalized_kernel(fresh0,fresh1)
            mixed = tuple(.5*(left+right) for left,right in zip(k0,k1,strict=True))
            options = np.flatnonzero(np.arange(3)!=label)
            if label==0:
                require(options.tolist()==[1,2],"Original Dog/Horse alternative order changed")
            kernels = {EARLY:k0,CANDIDATE:mixed}
            difficulty = {arm:original.operator(*kernel,train_cell,valid_cell) for arm,kernel in kernels.items()}
            yield (train,valid,int(label),options,train_cell,valid_cell,kernels,difficulty,
                   dict(group=fold,label=int(label),early_active=width0,late_innovation_active=width1,
                        slope_hash=original.seal_array(slope)))


def conditional(kernels, learn, train_cell, valid_cell):
    wrong = learn.sum(1)
    baseline_train, baseline_valid = (weights@learn for weights in (train_cell,valid_cell))
    p0,p1 = ((a[:,0]+HALF_COUNT)/(a.sum(1)+2.*HALF_COUNT) for a in (baseline_train,baseline_valid))
    used = wrong>0.
    require(np.any(used),"No original wrong-count mass in one TRAIN class")
    y = learn[used,0]/wrong[used]
    penalty = original.probe.RIDGE*wrong[used].mean()/wrong[used]
    predictions = {BASE:p1}
    for arm,(gram,cross) in kernels.items():
        system = gram[np.ix_(used,used)].copy()
        system.flat[::len(system)+1] += penalty
        predictions[arm] = np.clip(p1+cross[:,used]@solve(system,y-p0[used],assume_a="pos"),0.,1.)
    return predictions


def score(cached, permutations, counts):
    arms = (BASE,EARLY,CANDIDATE)
    shape = (len(permutations),len(counts))
    rivals = {arm:np.empty(shape) for arm in arms}
    difficulty = {arm:np.empty(len(counts)) for arm in arms}
    for train,valid,label,options,train_cell,valid_cell,kernels,ops,_ in cached:
        for i, permutation in enumerate(permutations):
            learn = counts[permutation[train]]
            for arm,p in conditional(kernels,learn[:,options],train_cell,valid_cell).items():
                rivals[arm][i,valid] = p
            if i==0:
                correct = learn[:,label]/20.
                difficulty[BASE][valid] = valid_cell@correct
                for arm, operator in ops.items():
                    difficulty[arm][valid] = np.clip(operator@correct,0.,1.)
    return rivals,difficulty


def summarize(rivals,difficulty, counts, permutations, labels, noise, inner):
    columns = np.stack([np.flatnonzero(np.arange(3)!=label) for label in labels])
    targets = counts[permutations[:,np.arange(len(counts))][...,None],columns]
    wrong = targets.sum(2)
    observed = np.divide(targets[...,0],wrong,out=np.zeros_like(wrong,dtype=float),where=wrong>0.)
    actual_correct = counts[np.arange(len(counts)),labels]/20.
    losses = {arm:2.*wrong*(p-observed)**2 for arm,p in rivals.items()}
    difficulty_loss = {arm:(p-actual_correct)**2 for arm,p in difficulty.items()}
    masks = dict(pooled=np.ones(len(labels),dtype=bool),
                 focal=(labels==0)&(noise==.92),
                 **{f"group_{group}":inner==group for group in range(3)},
                 **{f"easy_{n}":noise==n for n in original.EASY})
    require(masks["focal"].sum()==28 and np.all(wrong.sum(1)>0.),"Original focal or wrong-response scope changed")
    report = {}
    for arm in rivals:
        report[arm] = {}
        for name,mask in masks.items():
            mass = wrong[0,mask].sum()
            require(mass>0,"An original comparison stratum has no wrong responses")
            report[arm][name] = dict(wrong_Brier=float(losses[arm][0,mask].sum()/mass),
                                     difficulty_Brier=float(difficulty_loss[arm][mask].mean()),
                                     images=int(mask.sum()))
        mask = masks["focal"]
        report[arm]["focal"]["conditional_dog_share"] = float(np.average(rivals[arm][0,mask],weights=wrong[0,mask]))
        report[arm]["focal"]["human_conditional_dog_share"] = float(np.average(observed[0,mask],weights=wrong[0,mask]))
    gain = (losses[EARLY]-losses[CANDIDATE]).sum(1)/wrong.sum(1)
    tail = float((1+(gain[1:]>=gain[0]).sum())/len(gain))
    baseline = report[CANDIDATE]
    gates = dict(paired_shuffle_tail_at_most_05=tail<=.05,
                 pooled_and_group_rival_gain=all(baseline[key]["wrong_Brier"]<report[arm][key]["wrong_Brier"]
                                                for arm in (BASE,EARLY) for key in ("pooled","group_0","group_1","group_2")),
                 focal_rival_gain=all(baseline["focal"]["wrong_Brier"]<report[arm]["focal"]["wrong_Brier"]
                                      for arm in (BASE,EARLY)),
                 easy_and_pooled_difficulty_preserved=all(
                     baseline[key]["difficulty_Brier"]<=report[arm][key]["difficulty_Brier"]+TOL
                     for arm in (BASE,EARLY) for key in ("pooled","easy_0.68","easy_0.74")))
    return report,dict(observed_gain=float(gain[0]),shuffle_tail=tail,
                       shuffle_gain_q95=float(np.quantile(gain[1:],.95))),gates


def run(registration,digest,output):
    cpu,wall=process_time(),perf_counter()
    output=fresh(output)
    lock_ref=original.fixed(registration,digest)
    lock=read(checked(lock_ref))
    require({k:v for k,v in lock.items() if k!="recorded_at"}==plan(),"Use exact pretarget lock and source")
    pretarget_path=fresh(output.with_name(output.stem+"_pretarget.json"))
    opened=False
    try:
        with reserve(original.WORK/"cpu_fit_slots",timeout=60),threadpool_limits(limits=1):
            refs=lock["inputs"]
            samples, ids, saved=original.scope_metadata(refs)
            labels, noise, cells, inner, shuffled=original.group_rows(samples,ids)
            early, late, proof=event_banks(refs["frozen_raw_Conv3"],samples,ids)
            cached=list(operators(early,late,labels,cells,inner))
            pretarget=save_new(pretarget_path,dict(registration=lock_ref, event_archive=proof,
                early_hash=original.seal_array(early),late_hash=original.seal_array(late),
                shuffled_hash=original.seal_array(shuffled),inner_groups=original.seal_array(inner),
                operators=[row[-1] for row in cached],ownTRAIN_targets_opened=False,held_outcomes_opened=False,recorded_at=now()))
            opened=True
            target=original.own_train_targets(refs["sealed_ownTRAIN_counts"],ids,inner,saved)
            counts=np.rint(target*20).astype(int)
            np.testing.assert_array_equal(counts.sum(1),np.full(len(ids),20))
            rivals, difficulty=score(cached,shuffled,counts)
            scores, primary, gates=summarize(rivals,difficulty,counts,shuffled,labels,noise,inner)
        return save_new(output,dict(schema=SCHEMA,status="verified_grouped_ownTRAIN_fresh_event_diagnostic",
            registration=lock_ref,pretarget=pretarget,images=len(ids),observations=int(counts.sum()),
            scores=scores,primary=primary,gates=gates,qualifies_causal_connector_probe=all(gates.values()),
            ownTRAIN_targets_opened=opened,raw_human_rows_opened=False,held_outcomes_opened=False,
            new_native_paths=0,model_promoted=False,human_fit_accepted=False,
            process_seconds=process_time()-cpu,wall_seconds=perf_counter()-wall,recorded_at=now()))
    except Exception as error:
        save_new(output,dict(schema=SCHEMA,status="execution_failed",registration=lock_ref,
            error_type=type(error).__name__,error=str(error),ownTRAIN_targets_opened=opened,
            held_outcomes_opened=False,new_native_paths=0,process_seconds=process_time()-cpu,wall_seconds=perf_counter()-wall))
        raise


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="action",required=True)
    reg, assay=sub.add_parser("register"),sub.add_parser("run")
    for cmd in (reg,assay):
        cmd.add_argument("--output",type=Path,required=True)
    assay.add_argument("--registration",type=Path,required=True)
    assay.add_argument("--digest",required=True)
    args=vars(parser.parse_args())
    print(register(**args) if args.pop("action")=="register" else run(**args))

