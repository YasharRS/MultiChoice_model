"""Localize actual native t6 response changes to the paired physical sensory schedules."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from decision.readout import causal_rates
from tools import audit_goal40_k4_reservoir_input_scope as sensory
from tools import audit_goal44_k4_deadline as policy
from tools import audit_goal44_k4_t6_source_stability as stable
from tools import score_goal44_k4_t6_paired_repeat as paired
from tools.compare_goal38_sensory_reporting import save_new
from tools.kaggle_parallel_vision import now


RESULT_SHA = "f62749e8ade87f0934c663c90385d05dd2de3018f6970f350a5f764bc8949061"
OUTPUT = "paired_repeat_physical_localization_01.json"
require,read,ref,bound = paired.require,paired.read,paired.ref,paired.bound


def dose(physical,widths,labels,until=None):
    use = widths if until is None else np.clip(until-np.r_[0,np.cumsum(widths[:-1])],0,widths)
    mean = use@physical/use.sum()
    gap = mean[labels] - np.max(np.delete(mean,labels))
    return dict(mean_hz=mean.tolist(),sum_mean_hz=float(mean.sum()),true_minus_strongest_other_hz=float(gap))


def summaries(before,after,widths,label):
    return {name:{arm:dose(value,widths,label,end) for arm,value in (("W0",before),("t6",after))}
            for name,end in (("initial_250ms",2500),("all_1000ms",None))}


def native_peaks(raw,slot):
    counts = raw["pool_counts"][slot:slot+1]
    rates = causal_rates(counts,window_ms=50.)[0]
    clock = raw["time_ms"]
    primary,late = policy.policies((counts,clock))
    return dict(max_after_sensory_onset_hz=float(rates[:,clock>=50.].max()),
                max_after_sensory_offset_hz=float(rates[:,clock>=1050.].max()),
                primary_choice=int(primary["choice"][0]),primary_timeout=bool(primary["timeout"][0]),
                primary_crossing_ms=float(primary["crossing_time_ms"][0]) if primary["choice"][0]>=0 else None,
                fallback_choice=int(late["choice"][0]),fallback_timeout=bool(late["timeout"][0]))


def run(preparation,digest):
    cpu,wall = process_time(),perf_counter()
    root = preparation.parent
    prep = read(bound(dict(path=str(preparation),sha256=digest)))
    score = ref(root/paired.RESULT)
    require(score["sha256"]==RESULT_SHA and not (root/OUTPUT).exists(),"Use the exact new paired result")
    record = read(bound(score))
    require(record["new_actual_paths"]==156 and not record["qualified_paired_choice_confirmation"]
            and not record["held_outcomes_read"], "Use the actual failed protective choice guards")
    lock = read(bound(record["registration"]))
    require(lock["preparation"]==ref(preparation),"Original paired scope differs")
    official = {r["ref"]:r for r in read(bound(record["official"]))["jobs"]}
    terminal = read(bound(record["terminal_deployment"]))["jobs"]
    protocol = read(bound(lock["protocol"]))
    fold = protocol["tasks"]["4class"]["folds"]["source"][0]
    original = paired.protected_rows(lock,set(fold["train_ids"]))
    inspection_path,inspection_digest = sensory.FILES["visual_inspection"]
    original_evidence,gain,_,idx,ticks = sensory.frozen_inputs(read(bound(
        dict(path=str(inspection_path),sha256=inspection_digest))),protocol)
    require(gain==paired.build.GAIN and set(idx)=={i for i,_ in original},"Wrong W0 sensory scope")
    widths = np.diff(ticks)
    w0_archives = {}
    for inventory in lock["w0_inventories"]:
        x = read(bound(inventory))
        x["files_by_name"]={row["name"]:row for row in x["files"]}
        require(x["backup_complete"] and x["session_status"]=="COMPLETE","Incomplete W0 archive")
        w0_archives[x["ref"]]=x
    changes = []
    checked = 0
    for job in read(bound(lock["jobs"]))["jobs"]:
        paths,_ = paired.new_paths(root,job,terminal[job["job"]],official[job["kernel_slug"]],prep)
        checked += len(paths)
        for key,new in sorted(paths.items()):
            old = original[key]
            w0 = stable.response(old)
            require(w0!=policy.TIMEOUT,"Expected original repeat 1/2 zero omissions")
            if w0==new["choice"]:
                continue
            i,repeat=key
            s=new["physical"]["slot"]
            path=old["physical_native_path"]
            require(s==path["slot"] and new["physical"]["seed"]==path["seed"],"Physical pair differs")
            raw=paired.arrays(bound(new["activity"]))
            t6_hz=raw["input_evidence"][s]*gain
            w0_hz=original_evidence[i]*gain
            changed_to_timeout=new["choice"]==policy.TIMEOUT
            lost_easy=old["noise_level"]<=.74 and w0==old["label"] and new["choice"]!=old["label"]
            row=dict(index=i,repeat=repeat,noise=old["noise_level"],label=policy.CLASSES[old["label"]],
                     original_state=w0,candidate_state=new["choice"],became_timeout=changed_to_timeout,
                     lost_easy_correct=lost_easy,sensory=summaries(w0_hz,t6_hz,widths,old["label"]))
            if changed_to_timeout:
                w0_path,w0_ref=policy.artifact(w0_archives[path["ref"]],path["batch"],"activity.npz")
                w0_raw=paired.arrays(w0_path)
                np.testing.assert_allclose(w0_raw["input_evidence"][s]*float(w0_raw["gain_hz"]),w0_hz,
                                           rtol=1e-12,atol=1e-10)
                row["observed_neural_rates"]={"W0":native_peaks(w0_raw,s),"t6":native_peaks(raw,s)}
                row["raw_path_proofs"]={"W0":w0_ref,"t6":new["activity"]}
            changes.append(row)
    require(checked==156 and len(changes)==sum(record["changed_per_repeat"].values())
            and sum(x["became_timeout"] for x in changes)==2 and sum(x["lost_easy_correct"] for x in changes)==2,
            "Physical changes did not reconcile with the complete paired scores")
    result = dict(schema="goal44_K4_t6_paired_physical_localization_v1",status="verified_paired_physical_diagnostic",
                  source=ref(Path(__file__)),paired_score=score,checked_selected_paths=checked,
                  changes=changes,uses_image_label_for_reporting_only=True,raw_human_outcomes_read=False,
                  held_outcomes_read=False,new_native_paths=0,process_seconds=process_time()-cpu,
                  wall_seconds=perf_counter()-wall,recorded_at=now())
    save_new(root/OUTPUT,result)
    return dict(report=ref(root/OUTPUT),timeouts=[r for r in changes if r["became_timeout"]],
                lost_easy=[r for r in changes if r["lost_easy_correct"]])


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--preparation",type=Path,required=True)
    cli.add_argument("--sha256",required=True)
    args=cli.parse_args()
    print(run(args.preparation.resolve(strict=True),args.sha256))

