"""Bound a causal K3 second-bin switch using two already measured paired R3 arms."""

from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter, process_time

from tools import audit_goal39_k3_t11_archived_column_sensitivity as archive
from tools import audit_goal42_k3_conv2_increment as frozen

import numpy as np

from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


OUT = frozen.WORK / "pooled_human_fit_20261112_v44"
COLUMN_REPORT = frozen.probe.OUT / "k3_t11_column_sensitivity_01.json"
COLUMN_SHA = "6ac29e0ff2ed9e9e38c6bae65c9227a01b41379fa4b95ac7c2929ad1f407a94e"
SCHEMA = "goal44_k3_second_bin_causal_switch_capacity_v1"
CENTER, ALTERNATIVE = "center", "dog_plus_horse_minus"
PREFIX_END = 833
TOL = 1e-12


def fresh(path):
    path = Path(path).resolve()
    require(path.parent == OUT.resolve() and not path.exists(), "Use a fresh Goal44 output")
    return path


def plan():
    report = frozen.fixed(COLUMN_REPORT, COLUMN_SHA)
    results = read(checked(report))
    require(results["status"] == "ownTRAIN_archived_column_sensitivity_complete"
            and not results["held_outcomes_read"] and results["physical"]["all_column_native_endpoints_replayed"]
            and results["physical"]["exact_repeats_paired_by_image_seed_slot"]
            and results["analysis"]["qualified_directions"] == [], "Exact previously rejected full arm required")
    return dict(schema=SCHEMA,status="locked_before_second_bin_analysis",original=report,
        column_registration=results["registration"],protected=frozen.inputs(),
        source_files=[bind(p) for p in (__file__,archive.__file__,archive.neutral.__file__,frozen.__file__)],
        matched_arms=[CENTER,ALTERNATIVE],threshold_family="Switch to the existing +Dog/−Horse arm at the "
        "first boundary after visual input begins, only if both arms' first bins are exactly silent, their "
        "already measured pre-boundary selective population counts agree, and the original t11 precomputed "
        "second-bin evidence is active with normalized (top − runner-up)/sum at or below one common cutoff. "
        "All three slot repeats for an image use the same feature and decision. Ineligible rows keep t11.",
        clock="50.0 ms sensory onset, 83.3 ms branch boundary, 0.1 ms Euler. Using the original precomputed "
        "feature-bin availability convention only. No later-bin, label, noise or behavior information is a "
        "gate input. This is a conditional archived replay; a mixed-batch native job would require its own "
        "physical state and replay certification.",
        assessment="Enumerate every distinct outcome breakpoint after physical eligibility, plus no switch. "
        "The simultaneous full-pilot and group feasibility bounds can read all inner-group outputs and "
        "must never select a deployable threshold. Report whether a focal Cow92 Dog gain can be added "
        "while preserving every original correct easy path. Also check pooled and every represented "
        "source-group JSD, accuracy MAE, bias, ties and omissions. Compare original noise-only control "
        "from the column diagnostic.",
        branch_tick=PREFIX_END,raw_human_rows_opened=False,outer_held_outcomes_allowed=False,new_native_paths=0)


def register(output):
    return save_new(fresh(output),dict(**plan(),recorded_at=now()))


def read_arm(name, lock, bank, inventories, jobs, images):
    seen = {}
    paths = set()
    candidate = bank[name]["candidate"]
    endpoints = lock["endpoints"][name]
    require(endpoints["sha256"]==bank[name]["endpoint_sha256"],"Prior endpoint identity changed")
    by_batch = {}
    with checked(endpoints).open(encoding="utf-8-sig") as stream:
        for line in stream:
            row = json.loads(line)
            by_batch.setdefault((row["repeat"],row["batch"]),[]).append(row)
    for (repeat,batch),rows in sorted(by_batch.items()):
        require(repeat in (0,1,2),"Unexpected archived repeat")
        inv = inventories[repeat]
        meta, raw, saved = inv.batch(batch)
        planned = jobs[repeat]["native_plan"]["batches"][batch]
        require(meta["phase"]==planned["phase"]==archive.DATA_PHASE
                and meta["setting"]==planned["setting"]==candidate,
                "Original class-column batch setting changed")
        for row in rows:
            i,slot = row["index"],row["slot"]
            key = (i,repeat)
            physical = dict(ref=inv.info["ref"],version=1,batch=batch,slot=slot,seed=archive.NATIVE_SEED)
            fields = ("index","repeat","expected_slot","source_id","label","noise_level")
            archive.require_row_policy(row,jobs[repeat]["decision_readout"])
            require(key not in seen and tuple(physical.values()) not in paths
                    and i in images and row["setting"]==candidate and row["physical_native_path"]==physical
                    and row["native_seed"]==archive.NATIVE_SEED and slot==row["expected_slot"]
                    and all(row[k]==planned["items"][slot][k]==meta["items"][slot][k] for k in fields)
                    and all(row[k]==images[i][k] for k in ("source_id","label","noise_level")),
                    "Original image/slot/readout alignment changed")
            response,_ = archive.neutral.raw_choice(raw,saved,slot,row)
            paths.add(tuple(physical.values()))
            seen[key] = (slot,response,raw["input_evidence"][slot,:2].copy(),
                         float(raw["gain_hz"]),raw["pool_counts"][slot,:,:PREFIX_END].copy())
    require(len(seen)==450 and set(seen)=={(i,r) for i in images for r in range(3)},
            "All 450 original class-column paths required per arm")
    return seen


def profiles():
    reg = read(checked(plan()["column_registration"]))
    bank_raw = read(checked(reg["archive"]))
    bank = archive.check_bank(bank_raw)
    require(bank[CENTER]["candidate"]["circuit"]==bank[ALTERNATIVE]["candidate"]["circuit"],
            "Protected full t11 recurrent circuit changed")
    archive_plan = read(checked(reg["neutral_registration"]))
    refs = archive_plan["input_proofs"]
    jobs = sorted(read(checked(bank_raw["jobs_manifest"]))["jobs"],key=lambda row:row["native_plan"]["repeat_shard"])
    inventories = [archive.ColumnInventory(refs[f"neutral_inventory_{i}"]) for i in range(3)]
    require(len(jobs)==3 and all(job["kernel_slug"]==inv.info["ref"] for job,inv in zip(jobs,inventories,strict=True)),
            "Original repeat shards changed")
    images = {row["index"]:row for row in jobs[0]["native_plan"]["pilot_selection"]["rows"]}
    require(len(images)==150 and all(job["native_plan"]["pilot_selection"]==jobs[0]["native_plan"]["pilot_selection"]
            for job in jobs),"Exact class-column pilot images required")
    old,new = [read_arm(name,reg,bank,inventories,jobs,images) for name in (CENTER,ALTERNATIVE)]
    return images,old,new,archive_plan["original_margins"]


def audit(images,old,new,margins,refs):
    samples,all_ids,folds = frozen.scope_metadata(refs)
    labels,noise,cells,group,_ = frozen.group_rows(samples,all_ids)
    loc = {i:j for j,i in enumerate(all_ids)}
    order = sorted(images)
    positions = [loc[i] for i in order]
    with np.load(checked(refs["frozen_t11_rates"]),allow_pickle=False) as z:
        np.testing.assert_array_equal(z["index"],all_ids)
        rates = z["physical_additional_rates_Hz"][positions,:2]
        ticks = 500+np.r_[0,np.cumsum(np.rint(z["bin_lengths_seconds"]*10000).astype(int))]
    require(ticks[:3].tolist()==[500,833,1167],"Original bin schedule differs")
    group,labels,noise = group[positions],labels[positions],noise[positions]
    require(all(samples[i]["source_id"]==images[i]["source_id"] for i in order)
            and set(group)=={0,1,2},"Original ownTRAIN source scope changed")
    silent = np.all(rates[:,0]==0.,axis=1)
    native_a,native_b = np.empty((len(order),3),dtype=int),np.empty((len(order),3),dtype=int)
    for j,i in enumerate(order):
        for repeat in range(3):
            a,b = old[i,repeat],new[i,repeat]
            require(a[0]==b[0] and a[3]==b[3],"Common physical seed/slot or gain differs")
            np.testing.assert_allclose(a[2]*a[3],rates[j],rtol=2e-15,atol=2e-13)
            if silent[j]:
                np.testing.assert_array_equal(a[2][0],np.zeros(3))
                np.testing.assert_array_equal(b[2][0],a[2][0])
                np.testing.assert_array_equal(b[4],a[4],err_msg="Silent common-prefix trajectory differs")
            native_a[j,repeat],native_b[j,repeat]=a[1],b[1]
    ordered = np.sort(rates[:,1],axis=1)
    total = ordered.sum(1)
    eligible = silent & (total>0.)
    cue = np.divide(ordered[:,-1]-ordered[:,-2],total,out=np.full(len(order),np.inf),where=eligible)
    changed = np.any(native_a!=native_b,axis=1)
    cuts = np.r_[-1.,np.unique(cue[eligible&changed])]
    targets = frozen.own_train_targets(refs["sealed_ownTRAIN_counts"],all_ids,
                                     frozen.group_rows(samples,all_ids)[3],folds)[positions]
    easy = (noise<=.74)[:,None] & (native_a==labels[:,None])
    focal = (labels==0)&(noise==.92)
    endpoint_names = ("choice_jsd","accuracy_mae","max_response_bias","ties","timeouts")
    groups = [("pooled",np.ones(len(order),dtype=bool)),*((str(g),group==g) for g in (0,1,2))]
    available = [(name,mask) for name,mask in groups
                 if len(set(zip(labels[mask],noise[mask],strict=True)))==15]
    require(available[0][0]=="pooled","Original pooled image balance changed")
    def scores(a,mask):
        return archive.grouped_native(targets[mask],np.eye(5)[a[mask]].mean(1),labels[mask],noise[mask],margins)
    baseline = {name:scores(native_a,mask) for name,mask in available}
    prior = read(checked(plan()["original"]))
    no_image = prior["analysis"]["native_choice_guards"]["no_image"]
    require(all(abs(baseline["pooled"][k]-prior["analysis"]["native_choice_guards"][CENTER][k])<TOL
                for k in endpoint_names),"Original native center scores changed")
    results = []
    before = int((native_a[focal]==1).sum())
    for cutoff in cuts:
        routed = np.where((cue<=cutoff)[:,None],native_b,native_a)
        lost = int((easy&(routed!=native_a)).sum())
        added = int((routed[focal]==1).sum())-before
        actual = {name:scores(routed,mask) for name,mask in available}
        all_nonworse = (len(available)==len(groups) and all(
            values[k]<=baseline[name][k]+TOL for name,values in actual.items() for k in endpoint_names))
        better = all(actual["pooled"][k]<min(baseline["pooled"][k],no_image[k])-TOL
                     for k in endpoint_names[:2])
        results.append(dict(focal_dog_gain=added,easy_losses=lost,pooled=actual["pooled"],
            all_groups_and_pooled_nonworse=all_nonworse,pooled_better_than_center_and_no_image=better,
            changed_paths=int((native_a!=routed).sum())))
    return dict(first_silent_images=int(silent.sum()),verified_prefix_paths=int(silent.sum()*3),
        second_active_and_eligible_images=int(eligible.sum()),eligible_with_native_choice_change=int((eligible&changed).sum()),
        original_focal_dog=before,original_focal_paths=int(focal.sum()*3),
        exact_distinct_patterns=len(cuts),baseline=baseline["pooled"],no_image=no_image,
        groups_with_all_cells=[name for name,_ in available],
        groups_without_all_cells=[name for name,_ in groups if name not in dict(available)],
        maximum_focal_dog_gain_any_pattern=max(x["focal_dog_gain"] for x in results),
        maximum_focal_dog_gain_easy_protected=max(x["focal_dog_gain"] for x in results if not x["easy_losses"]),
        patterns_with_focal_gain_and_easy_protection=sum(x["focal_dog_gain"]>0 and not x["easy_losses"] for x in results),
        patterns_also_passing_all_choice_protections=sum(x["focal_dog_gain"]>0 and not x["easy_losses"] and
            x["all_groups_and_pooled_nonworse"] and x["pooled_better_than_center_and_no_image"] for x in results),
        outcome_pattern_metrics=results)


def run(registration,digest,output):
    cpu,wall=process_time(),perf_counter()
    output=fresh(output)
    ref=frozen.fixed(registration,digest)
    lock=read(checked(ref))
    require({k:v for k,v in lock.items() if k!="recorded_at"}==plan(),"Exact pre-analysis lock required")
    try:
        with reserve(frozen.WORK/"cpu_fit_slots",timeout=45):
            result = audit(*profiles(),lock["protected"])
        return save_new(output,dict(schema=SCHEMA,status="verified_archived_second_bin_capacity",registration=ref,
            analysis=result,outer_held_outcomes_opened=False,raw_human_rows_opened=False,new_native_paths=0,
            deployable_cutoff_selected=False,process_seconds=process_time()-cpu,wall_seconds=perf_counter()-wall))
    except Exception as error:
        save_new(output,dict(schema=SCHEMA,status="blocked_archived_second_bin_replay",registration=ref,
            reason=str(error),error_type=type(error).__name__,outer_held_outcomes_opened=False,raw_human_rows_opened=False,
            new_native_paths=0,process_seconds=process_time()-cpu,wall_seconds=perf_counter()-wall))
        raise


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest="action",required=True)
    reg,run_=sub.add_parser("register"),sub.add_parser("run")
    for action in (reg,run_):
        action.add_argument("--output",type=Path,required=True)
    run_.add_argument("--registration",type=Path,required=True)
    run_.add_argument("--digest",required=True)
    args=vars(cli.parse_args())
    print(register(**args) if args.pop("action")=="register" else run(**args))

