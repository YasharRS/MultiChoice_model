"""Independently verify saved connected Vision/Wang outputs; never simulate.

Frozen TRAIN reconstructs semantic pooling, its scale, and candidate selection.
TEST labels are used only after selection to describe saved choices.  Four-class
empty-population preflight is a scientifically blocked baseline, not a GPU error.
"""
from __future__ import annotations
import argparse
import csv
from datetime import datetime,timezone
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
if __package__:
    from .collect_kaggle_wang_results import Inventory,MissingArtifact,_same
else:
    from collect_kaggle_wang_results import Inventory,MissingArtifact,_same
from bridge import load_task_cache,fit_pooling,prepare_split_manifest,calibration_candidates,select_candidate
from bridge.data import sha256,fingerprint
from decision.config import WangConfig
from decision.readout import causal_rates,threshold_readout

SCHEMA="connected_wang_verified_comparison_v1"
NOTE=("Frozen vision and full-spiking Wang only; no SNN training or human fitting. Pooling/gain selection uses clean TRAIN validation only. "
      "TEST results have already been inspected in earlier vision work and are not a new blind test. Neural latency is simulated time, not observed DT/RT. "
      "The firing-rate gap is an uncalibrated confidence proxy. Reused native slots create common random numbers across executable launches; "
      "images/conditions/repeats are not all independent random samples. Missing decisions remain in accuracy denominators.")


def read(path):return json.loads(Path(path).read_text(encoding="utf-8"))
def require(test,message):
    if not test:raise ValueError(message)


def json_list(inv,name):
    """Read the three explicitly list-valued artifacts without weakening reports."""
    value=read(inv.get(name))
    require(isinstance(value,list),"Expected a JSON list: "+name)
    return value


def metrics(rows,classes):
    import numpy as np
    k=len(classes);matrix=np.zeros((k,k+2),dtype=int)
    for row in rows:
        require(0<=row["label"]<k,"Trial label outside class order")
        require(not(row["tie"] and row["timeout"]),"Tie/timeout overlap")
        require((row["choice"]>=0) == (not row["tie"] and not row["timeout"]),"Outcomes do not partition trials")
        column=row["choice"] if row["choice"]>=0 else k if row["tie"] else k+1
        require(0<=column<k+2,"Trial choice outside class order")
        matrix[row["label"],column]+=1
    totals=matrix.sum(axis=1)
    recall=[float(matrix[i,i]/totals[i]) if totals[i] else None for i in range(k)]
    latency=[r["neural_latency_ms"] for r in rows if r["choice"]>=0]
    gap=[r["rate_gap_hz"] for r in rows if r["choice"]>=0]
    return dict(n=len(rows),classes=list(classes),prediction_columns=list(classes)+["tie","no_decision"],
        confusion_matrix=matrix.tolist(),accuracy=float(np.trace(matrix[:,:k])/len(rows)) if rows else None,
        balanced_accuracy=float(np.mean([v for v in recall if v is not None])) if rows else None,
        recall=recall,response_counts=matrix.sum(axis=0).tolist(),ties=sum(r["tie"] for r in rows),
        no_decisions=sum(r["timeout"] for r in rows),
        neural_latency_ms_quantiles=np.quantile(latency,[.1,.5,.9]).tolist() if latency else None,
        rate_gap_hz_quantiles=np.quantile(gap,[.1,.5,.9]).tolist() if gap else None,
        timing="simulation milliseconds from modeled sensory onset; not observed human DT or RT",
        confidence="uncalibrated winner-minus-runner-up firing-rate gap in Hz")


def group_diagnostics(rows,classes):
    """Describe verified physical input strengths without conditioning on response."""
    import numpy as np
    summary=metrics(rows,classes);n=len(rows);k=len(classes)
    result=dict(response_probabilities=[count/n for count in summary["response_counts"]] if n else None,
                response_probability_denominator="all group trials, including ties and no decisions",
                input_window_ms=[50.,550.],input_strength_units="Hz per selective neuron during the 500 ms active input window",
                zero_input_trial_count=0,zero_input_trial_fraction=None,
                active_window_input_mean_hz_by_pool=None,active_window_input_mean_hz_quantiles_by_pool=None,
                active_window_input_peak_hz_by_pool=None,active_window_input_peak_hz_quantiles_by_pool=None,
                active_window_total_input_mean_hz=None,active_window_total_input_mean_hz_quantiles=None,
                quantile_probabilities=[.1,.5,.9],input_strength_denominator="all group trials; zeros and missing decisions retained")
    if not n:return result
    means=np.asarray([r["input_mean_hz"] for r in rows],dtype=float)
    peaks=np.asarray([r["input_peak_hz"] for r in rows],dtype=float)
    require(means.shape==peaks.shape==(n,k) and np.isfinite(means).all() and np.isfinite(peaks).all()
        and np.all(means>=0) and np.all(peaks>=0)
        and np.all(peaks+1e-10*np.maximum(1.,peaks)>=means),"Malformed verified input-strength rows")
    zero=np.all(means==0,axis=1)
    require(np.array_equal(zero,np.all(peaks==0,axis=1)),"Zero mean and peak input indicators disagree")
    result.update(zero_input_trial_count=int(zero.sum()),zero_input_trial_fraction=float(zero.mean()),
        active_window_input_mean_hz_by_pool=means.mean(axis=0).tolist(),
        active_window_input_mean_hz_quantiles_by_pool=np.quantile(means,[.1,.5,.9],axis=0).T.tolist(),
        active_window_input_peak_hz_by_pool=peaks.mean(axis=0).tolist(),
        active_window_input_peak_hz_quantiles_by_pool=np.quantile(peaks,[.1,.5,.9],axis=0).T.tolist(),
        active_window_total_input_mean_hz=float(means.sum(axis=1).mean()),
        active_window_total_input_mean_hz_quantiles=np.quantile(means.sum(axis=1),[.1,.5,.9]).tolist())
    return result


def repeat_items(cache):
    """Reconstruct four paired clean/highest-noise sources/class and native slots."""
    samples=cache["samples"];highest=max(r["noise_level"] for r in samples["test_noisy"])
    noisy={r["source_id"]:i for i,r in enumerate(samples["test_noisy"]) if r["noise_level"]==highest}
    chosen=[]
    for label in range(len(cache["classes"])):
        rows=sorted((r["source_id"],i) for i,r in enumerate(samples["test_clean"]) if r["label"]==label and r["source_id"] in noisy)
        require(len(rows)>=4,"Missing four paired repeat sources/class")
        chosen.extend((source,index,noisy[source]) for source,index in rows[:4])
    items=[]
    for start in range(0,len(chosen),4):
        for split,column in (("test_clean",1),("test_noisy",2)):
            for source in chosen[start:start+4]:
                items.extend(dict(split=split,index=source[column],repeat=i) for i in range(5))
    return items


def plans(cache,split):
    import numpy as np
    calibration=[dict(split="train_clean",index=i,repeat=0) for i in split["calibration_indices"]]
    calibration=[calibration[i] for i in np.random.default_rng(0).permutation(len(calibration))]
    test=[dict(split=s,index=i,repeat=0) for s in ("test_clean","test_noisy") for i in range(len(cache["samples"][s]))]
    test=[test[i] for i in np.random.default_rng(0).permutation(len(test))]
    return calibration,test,repeat_items(cache)


def verify_cache_identity(cache,job):
    task=job["tasks"][0];p=cache["provenance"]
    for name,expected in (("checkpoint_sha256",job["expected_checkpoint_sha256"][task]),
                          ("parameter_sha256",job["expected_parameter_sha256"][task]),
                          ("counts",job["expected_counts"][task]),("classes",job["classes"]),
                          ("feature_manifest_sha256",job["extraction_source"]["feature_manifest_sha256"]),
                          ("kernel_slug",job["extraction_source"]["ref"])):
        require(p.get(name)==expected,"Frozen source identity mismatch: "+name)


def fitted_models(cache,split):
    rows=cache["samples"]["train_clean"];indices=split["fit_indices"]
    result={};invalid={}
    for method in ("sum","globalmax"):
        try:result[method]=fit_pooling(cache["events"]["train_clean"][indices],
            [rows[i]["label"] for i in indices],cache["classes"],method,[rows[i]["source_id"] for i in indices],cache["provenance"])
        except ValueError as exc:invalid[method]=str(exc)
    return result,invalid


def blocked_audit(cache,audit,job,state):
    import numpy as np
    require(state.get("status")=="BLOCKED_EMPTY_POPULATION" and state.get("version_number") is None,
            "Blocked task has an unexpected remote deployment/version")
    task=job["tasks"][0];rows=cache["samples"]["train_clean"];classes=cache["classes"]
    split=prepare_split_manifest(rows,classes);labels=np.array([r["label"] for r in rows]);cases=[]
    saved=audit["tasks"][task]
    _same(split,saved["split"],"blocked split")
    for role,indices in (("calibration_fit",split["fit_indices"]),("all_clean_train",np.arange(len(rows)))):
        for method in ("sum","globalmax"):
            a=cache["events"]["train_clean"][indices]
            total=(a if method=="sum" else a>0).sum(axis=1,dtype=np.float64)
            means=np.stack([total[labels[indices]==k].mean(0) for k in range(len(classes))])
            maximum=means.max(0);ties=(means==maximum).sum(0)!=1
            assigned=np.where((maximum>0)&~ties,means.argmax(0),-1)
            counts=np.bincount(assigned[assigned>=0],minlength=len(classes)).tolist()
            expected=dict(pool_channel_counts=counts,all_zero_channels=int(np.sum(maximum==0)),
                positive_tied_channels=int(np.sum((maximum>0)&ties)),excluded_channels=int(np.sum(assigned<0)),
                missing_classes=[classes[k] for k,n in enumerate(counts) if not n],eligible=all(counts),
                raw_class_channel_means=means.tolist(),channel_class=assigned.tolist())
            match=next(c for c in saved["cases"] if c["role"]==role and c["method"]==method)
            _same(expected,match,"blocked "+role+"/"+method)
            require(not expected["eligible"],"Agreed blocked method unexpectedly has every population")
            cases.append(dict(role=role,method=method,**expected))
    return dict(task=task,n_choices=len(classes),verification_status="verified",scientific_status="blocked_empty_population",
                execution_status="not_submitted",score=None,reason="No cow-preferred channels under either agreed pooling rule",
                classes=classes,pooling_audit=cases,trials=[],metrics=None,errors=[],warnings=[])


def source_identity(inv,manifest,job,state):
    remote=inv.json("remote_job_manifest.json")
    require(remote.get("schema")=="connected_wang_job_v1","Old/unrelated remote job schema")
    for key,expected in (("job",job["job"]),("account",job["account"]),("kernel_slug",job["kernel_slug"]),
                          ("run_id",manifest["run_id"]),("version_number",state["version_number"]),
                          ("bundle_sha256",job["bundle_sha256"]),("n_choices",job["n_choices"]),
                          ("vision_connected",True),("snn_training",False),("human_fitting",False),("gpu_required",True)):
        require(remote.get(key)==expected,"Remote identity mismatch: "+key)
    expected=manifest["source_manifests"][str(job["n_choices"])];prefix="wang_code/"+job["bundle_sha256"][:16]+"/"
    require(remote.get("source_manifest")==expected,"Remote source/evidence manifest mismatch")
    require(inv.json(prefix+"source_manifest.json")==expected,"Saved source manifest mismatch")
    code={name:value for name,value in expected["files"].items() if name.startswith(("bridge/","decision/"))}
    shared=hashlib.sha256(json.dumps(code,sort_keys=True).encode()).hexdigest()
    require(shared==manifest["shared_code_sha256"]==job["shared_code_sha256"],"Shared code binding mismatch")
    for name,digest in expected["files"].items():
        require(sha256(inv.get(prefix+name))==digest,"Saved source/evidence bytes mismatch: "+name)
        if name.startswith(("bridge/","decision/")):
            require(sha256(ROOT/name)==digest,"Local collector interpreter source changed: "+name)
    bundle=Path(job["bundle_path"])
    require(bundle.is_file() and sha256(bundle)==job["bundle_sha256"],"Prepared bundle hash mismatch")
    with zipfile.ZipFile(bundle) as archive:
        require(set(archive.namelist())==set(expected["files"])|{"source_manifest.json"},"Bundle entry list mismatch")
        for name,digest in expected["files"].items():
            require(hashlib.sha256(archive.read(name)).hexdigest()==digest,"Bundle source bytes mismatch")
    original=inv.json(prefix+"validation_evidence/original_report.json")
    require(original.get("passed") is True and original["cases"]["2"]["supplied_script_vs_dense"]["passed"],
            "Original supplied-script fidelity gate missing/failed")
    for evidence in (original,inv.json(prefix+"validation_evidence/timed/report.json")):
        for name,digest in evidence["source_hashes"].items():
            require(expected["files"].get("decision/"+name)==digest,"CPU evidence belongs to another decision source")
    return remote,prefix


def gpu_gate(inv,prefix,k):
    import numpy as np
    from decision.validation import compare_snapshots
    report=inv.json("connected_outputs/gpu_validation/report.json")
    reference=inv.json(prefix+"validation_evidence/timed/reference_manifest.json")
    cpu=inv.json(prefix+"validation_evidence/timed/report.json")
    require(cpu.get("passed") is True and cpu["cases"][str(k)]["passed"] is True,"Timed CPU gate did not pass")
    require(report.get("schema")=="wang_timed_input_validation_v1" and report.get("passed") is True and
        report.get("status")=="passed" and report.get("backend")=="cuda_standalone" and
        report.get("brian2_version")=="2.10.1" and report.get("brian2cuda_version")=="1.0b1" and
        report.get("source_hashes")==cpu["source_hashes"]==reference["source_hashes"] and
        report.get("tolerances")==cpu["tolerances"]==reference["tolerances"] and set(report["cases"])=={str(k)},
        "Timed CUDA gate identity/coverage mismatch")
    case=report["cases"][str(k)]
    require(case.get("passed") is True and all(case[name].get("passed") for name in
        ("cpu_vs_cuda_timed","actual_source_protocol","zero_before_source_protocol","zero_after_source_protocol","zero_reset_repeatability")),
        "Timed CUDA subgate did not pass")
    def arrays(path):
        with np.load(path,allow_pickle=False) as values:return {name:values[name] for name in values.files}
    spec=reference["cases"][str(k)]
    expected=arrays(inv.get(prefix+"validation_evidence/timed/"+spec["files"]["reference.npz"]["path"]))
    actual=arrays(inv.get(f"connected_outputs/gpu_validation/cuda_timed_K{k}.npz"))
    before=arrays(inv.get(f"connected_outputs/gpu_validation/cuda_zero_before_K{k}.npz"))
    after=arrays(inv.get(f"connected_outputs/gpu_validation/cuda_zero_after_K{k}.npz"))
    parity=compare_snapshots(expected,actual,.1);reset=compare_snapshots(before,after,.1)
    require(parity["passed"] and reset["passed"],"Independent saved timed CUDA parity/reset comparison failed")
    # Physical source trace/spike arrays are compared too, not just downstream V.
    for key in ("stimulus_trace_indices","stimulus_trace_times_ms","stimulus_trace_hz","stimulus_spike_indices","stimulus_spike_times_ms"):
        require(key in expected and expected[key].shape==actual[key].shape and
            (np.array_equal(expected[key],actual[key]) if key.endswith("indices") else
             np.allclose(expected[key],actual[key],rtol=1e-12,atol=1e-9)),"Actual timed sensory source differs: "+key)
    return report,dict(cpu_vs_cuda=parity,zero_reset=reset)


def verify_rasters(data,counts,k):
    import numpy as np
    ticks=counts.shape[-1]
    for prefix,n in (("raster",1600),("raster_i",400)):
        arrays=[np.asarray(data[prefix+"_"+field]) for field in ("indices","times_ms","trial_ids","pool_ids")]
        indices,times,trials,pools=arrays
        require(all(v.ndim==1 and v.shape==indices.shape for v in arrays),"Raster array geometry mismatch")
        require(all(np.isfinite(v).all() for v in arrays) and np.all(indices==np.floor(indices)) and
            np.all(indices>=0) and np.all(indices<n) and np.all(trials==0),"Raster must contain only valid replica-zero cells")
        bins=np.rint(times/.1).astype(int)
        require(np.all(bins>=0) and np.all(bins<ticks) and np.allclose(times,bins*.1,rtol=0,atol=1e-8),"Raster has invalid spike times")
        expected=np.minimum(indices.astype(int)//240,k) if prefix=="raster" else np.full(indices.shape,-1)
        require(np.array_equal(pools,expected),"Raster population IDs mismatch")
        if prefix=="raster":
            selected=pools<k
            reconstructed=np.bincount(pools[selected].astype(int)*ticks+bins[selected],minlength=k*ticks).reshape(k,ticks)
            require(np.array_equal(reconstructed,counts[0]),"Replica-zero raster disagrees with actual population spike counts")


def verify_batch(inv,path,cache,model,multiplier,items,stage,candidate,index):
    import numpy as np
    metadata=inv.json(path+"/batch.json");trials=json_list(inv,path+"/trials.json")
    require(0<len(items)<=20,"Bad planned valid-slot count")
    require(metadata.get("stage")==stage and metadata.get("candidate")==candidate and metadata.get("valid_slots")==len(items)
        and metadata.get("padded_slots")==20-len(items) and metadata.get("input_shape")==[30000,20,len(cache["classes"])]
        and metadata.get("input_window_ms")==[50,550] and metadata.get("model_sha256")==fingerprint(model.to_dict()),
        "Batch identity/model/padding mismatch")
    boundaries=(np.rint(np.linspace(50,550,31)/.1)*.1).tolist()
    _same(boundaries,metadata.get("bin_boundaries_ms"),"physical input boundaries")
    require(set(metadata.get("artifacts",{}))=={"activity.npz","readout.npz","trials.json"},"Batch artifacts missing or unexpected")
    for name,evidence in metadata["artifacts"].items():inv.bound(path+"/"+name,evidence)
    k=len(cache["classes"]);expected_evidence=np.zeros((20,30,k))
    events=np.stack([cache["events"][item["split"]][item["index"]] for item in items])
    expected_evidence[:len(items)]=model.transform(events);gain=model.gain_hz(multiplier)
    with np.load(inv.get(path+"/activity.npz"),allow_pickle=False) as data:
        counts,times=data["pool_counts"],data["time_ms"]
        require(counts.shape==(20,k,30000) and times.shape==(30000,),"Incomplete raw count/time geometry")
        require(counts.dtype.kind in "iu" and np.isfinite(counts).all() and np.all(counts>=0) and np.all(counts<=240),"Invalid raw spiking counts")
        require(np.allclose(times,np.arange(30000)*.1,rtol=0,atol=1e-8),"Wrong neural simulation time grid")
        require(data["input_evidence"].shape==expected_evidence.shape and np.array_equal(data["input_evidence"],expected_evidence),"Input evidence differs from proper frozen model/row order/padding")
        require(data["gain_hz"].shape==() and math.isclose(float(data["gain_hz"]),gain,rel_tol=1e-12),"Physical gain differs from TRAIN scale")
        verify_rasters(data,counts,k)
        rates=causal_rates(counts,dt_ms=.1,pool_size=240,window_ms=50)
        reconstructed=threshold_readout(rates,times,threshold_hz=25,stimulus_on_ms=50)
    with np.load(inv.get(path+"/readout.npz"),allow_pickle=False) as saved:
        require(set(saved.files)==set(reconstructed),"Readout fields mismatch")
        for name,value in reconstructed.items():
            require(saved[name].shape==(20,) and np.allclose(saved[name],value,rtol=1e-10,atol=1e-8,equal_nan=True),"Saved readout differs from raw counts: "+name)
    widths=np.diff(np.rint(np.linspace(50,550,31)/.1))
    input_mean=np.average(expected_evidence,axis=1,weights=widths)*gain
    input_peak=expected_evidence.max(axis=1)*gain
    expected=[]
    for slot,item in enumerate(items):
        sample=cache["samples"][item["split"]][item["index"]];choice=int(reconstructed["choice"][slot])
        def value(name):
            v=float(reconstructed[name][slot]);return v if math.isfinite(v) else None
        row=dict(trial_uid=f"{stage}/{candidate}/{item['split']}/{item['index']}/r{item['repeat']}",stage=stage,candidate=candidate,
            batch=index,slot=slot,split=item["split"],source_index=item["index"],source_id=sample["source_id"],relative_path=sample["relative_path"],
            label=sample["label"],class_name=sample["class_name"],noise_level=sample["noise_level"],repeat=item["repeat"],choice=choice,
            choice_class=cache["classes"][choice] if choice>=0 else None,tie=bool(reconstructed["tie"][slot]),timeout=bool(reconstructed["timeout"][slot]),
            crossing_time_ms=value("crossing_time_ms"),neural_latency_ms=value("neural_latency_ms"),rate_gap_hz=value("confidence_rate_gap_hz"),
            input_mean_hz=input_mean[slot].tolist(),input_peak_hz=input_peak[slot].tolist(),pooling=model.method,gain_multiplier=multiplier,gain_hz=gain)
        expected.append(row)
    _same(expected,trials,"Trial metadata/native slot/readout")
    require(metadata.get("raster_slot")==0 and metadata.get("raster_trial_uid")==expected[0]["trial_uid"],"Raster slot/image binding mismatch")
    return expected


def collect_job(job,manifest,state,run_root,cache,audit):
    result=dict(task=job["tasks"][0],n_choices=job["n_choices"],job=job["job"],ref=job["kernel_slug"],version=state.get("version_number"),
        verification_status="unavailable",scientific_status="unavailable",trials=[],errors=[],warnings=[])
    try:
        verify_cache_identity(cache,job)
        if not job["scientific_preflight"]["eligible"]:
            result.update(blocked_audit(cache,audit,job,state));return result
        require(state.get("ref")==job["kernel_slug"] and state.get("account")==job["account"] and state.get("version_number")==job["expected_version_number"],"Deployment identity/version mismatch")
        inv=Inventory(Path(run_root)/"artifact_inventory"/(job["job"]+".json"),job,state,run_root)
        result.update(inventory=str(inv.path),inventory_sha256=sha256(inv.path),backup_complete=inv.value.get("backup_complete") is True,
                      inventory_files_verified=len(inv.verified),session_status=inv.value.get("session_status"))
        remote,prefix=source_identity(inv,manifest,job,state)
        report=inv.json("connected_outputs/report.json");worker=inv.json("connected_outputs/connected_result.json")
        config=WangConfig(job["n_choices"],batch_size=20,seed=job["seed"],stim_on_ms=50,stim_off_ms=550)
        require(report.get("schema")=="frozen_vision_wang_baseline_v1" and report.get("config")==config.to_dict()
            and report.get("task")==job["tasks"][0] and report.get("vision_connected") is True
            and all(report.get(name) is False for name in ("snn_training","human_fitting","cpu_fallback")),"Connected scope/config mismatch")
        provenance=dict(run_id=manifest["run_id"],ref=job["kernel_slug"],version=state["version_number"],bundle_sha256=job["bundle_sha256"],
            shared_code_sha256=job["shared_code_sha256"],source_reference_sha256=job["original_reference_sha256"],extraction_source=job["extraction_source"])
        require(report.get("provenance")==provenance,"Connected report run/source binding mismatch")
        _same(cache["provenance"],report.get("feature_provenance"),"Frozen feature provenance")
        gpu,parity=gpu_gate(inv,prefix,job["n_choices"])
        require(report.get("gpu_validation")==gpu,"Controller CUDA gate report mismatch")
        result.update(gpu_validation_passed=True,independently_recomputed_timed_gate=parity,execution_status=remote["status"],
                      controller_status=report["status"],worker_status=worker["status"],verification_status="verified")
        require(report.get("result")==worker,"Controller and worker results disagree")
        split=prepare_split_manifest(cache["samples"]["train_clean"],cache["classes"])
        require(inv.json("connected_outputs/train_split.json")==split,"TRAIN grouped split/calibration rows changed")
        models,invalid=fitted_models(cache,split)
        require(inv.json("connected_outputs/pooling_preflight.json")==dict(valid_methods=list(models),invalid_methods=invalid),"Pooling gate changed")
        for method,model in models.items():_same(model.to_dict(),inv.json("connected_outputs/models/calibration_"+method+".json"),"TRAIN-fold model "+method)
        calibration,test,repeats=plans(cache,split)
        candidates=[c for c in calibration_candidates() if c["method"] in models]
        expected_batches=[]
        for candidate in candidates:
            name=f"{candidate['method']}_g{candidate['gain_multiplier']:g}"
            for start in range(0,len(calibration),20):expected_batches.append(("calibrating",name,models[candidate["method"]],candidate["gain_multiplier"],calibration[start:start+20]))
        selected=None;final_model=None;calibration_scores=[];verified_batches=[];selection_checked=False
        for index in range(len(expected_batches)+math.ceil(len(test)/20)+math.ceil(len(repeats)/20)):
            if index==len(expected_batches) and not selection_checked:
                for candidate in candidates:
                    name=f"{candidate['method']}_g{candidate['gain_multiplier']:g}"
                    rows=[r for r in result["trials"] if r["stage"]=="calibrating" and r["candidate"]==name]
                    require(len(rows)==len(calibration),"Candidate calibration is incomplete")
                    summary=metrics(rows,cache["classes"])
                    calibration_scores.append(dict(candidate,balanced_accuracy=summary["balanced_accuracy"],metrics=summary))
                _same(calibration_scores,json_list(inv,"connected_outputs/calibration_results.json"),"Calibration metrics")
                _same(calibration_scores,worker.get("calibration"),"Worker calibration metrics")
                selected=select_candidate(calibration_scores)
                _same(selected,worker.get("selected_candidate"),"Worker TRAIN-selected candidate")
                train=cache["samples"]["train_clean"]
                final_model=fit_pooling(cache["events"]["train_clean"],[r["label"] for r in train],cache["classes"],selected["method"],[r["source_id"] for r in train],cache["provenance"])
                _same(final_model.to_dict(),inv.json("connected_outputs/models/selected_pooling.json"),"All-TRAIN final pooling")
                selection=inv.json("connected_outputs/selection.json")
                _same(selected,selection.get("selected"),"TRAIN-only selection")
                require(selection.get("test_labels_used_for_selection") is False and selection.get("refit_on_all_clean_train") is True
                    and math.isclose(selection["final_gain_hz"],final_model.gain_hz(selected["gain_multiplier"]),rel_tol=1e-12),"Selection/refit/gain protocol mismatch")
                selection_checked=True
            if index<len(expected_batches):stage,candidate,model,multiplier,items=expected_batches[index]
            else:
                offset=index-len(expected_batches)
                if offset<math.ceil(len(test)/20):stage="evaluating";items=test[offset*20:(offset+1)*20]
                else:
                    offset-=math.ceil(len(test)/20);stage="repeating";items=repeats[offset*20:(offset+1)*20]
                candidate,model,multiplier="selected",final_model,selected["gain_multiplier"]
            path=f"connected_outputs/batches/batch_{index:04d}"
            try:rows=verify_batch(inv,path,cache,model,multiplier,items,stage,candidate,index)
            except MissingArtifact as exc:
                result["warnings"].append(str(exc));break
            result["trials"].extend(rows);verified_batches.append(index)
            result["verified_batches"]=len(verified_batches)
            if index<len(worker.get("batches",[])):
                descriptor=worker["batches"][index]
                _same(dict(index=index,stage=stage,candidate=candidate,n=len(items),path=f"batches/batch_{index:04d}"),descriptor,"Worker batch plan")
            else:
                require(worker.get("status")!="complete","Complete worker omits a saved batch")
                result["warnings"].append("Verified durable batch not yet appended to worker report: "+str(index))
        result.update(verification_status="verified",verified_batches=len(verified_batches),selected_candidate=selected,calibration=calibration_scores,
                      expected_batches=len(expected_batches)+math.ceil(len(test)/20)+math.ceil(len(repeats)/20))
        main=[r for r in result["trials"] if r["stage"]=="evaluating"]
        repeated=[r for r in result["trials"] if r["stage"]=="repeating"]
        result["evaluation_counts"]={s:sum(r["split"]==s for r in main) for s in ("test_clean","test_noisy")}
        result["evaluation_by_split"]={s:metrics([r for r in main if r["split"]==s],cache["classes"]) for s in ("test_clean","test_noisy")}
        result["evaluation_by_noise"]={str(level):metrics([r for r in main if r["noise_level"]==level],cache["classes"]) for level in sorted({r["noise_level"] for r in main})}
        result["repeats"]=metrics(repeated,cache["classes"])
        complete=len(verified_batches)==result["expected_batches"]
        if complete:
            require(result["evaluation_counts"]=={s:len(cache["samples"][s]) for s in ("test_clean","test_noisy")} and len(repeated)==len(repeats),"Full TEST/repeat coverage differs")
            require(worker.get("repeat_manifest")==repeats,"Repeat source/noise/native slot plan changed")
            _same(metrics(main,cache["classes"]),worker.get("evaluation"),"Full TEST metrics")
            _same(result["evaluation_by_noise"],worker.get("evaluation_by_noise"),"Noise metrics")
            _same(result["repeats"],worker.get("repeats"),"Repeat metrics")
            require(remote.get("status")==report.get("status")==worker.get("status")=="complete","Complete data has inconsistent execution status")
            require(set(worker.get("stages_complete",[]))=={"calibration","evaluation","repeats"},"Complete run omits a stage")
            require(worker.get("trial_count")==len(result["trials"]) and len(worker.get("batches",[]))==len(verified_batches),"Worker trial/batch totals differ")
            _same(result["trials"],json_list(inv,"connected_outputs/trials_partial.json"),"Complete saved trial rows")
            result["scientific_status"]="complete"
        else:
            require(not result.get("backup_complete") or not any(r.get("status")=="complete" for r in (remote,report,worker)),"Complete claim omits required batches")
            result["scientific_status"]="partial"
    except MissingArtifact as exc:
        result["warnings"].append(str(exc));result["scientific_status"]="partial" if result["trials"] else "unavailable"
    except (ValueError,KeyError,IndexError,TypeError,OSError,EOFError,zipfile.BadZipFile) as exc:
        result.update(verification_status="invalid",scientific_status="invalid")
        result["errors"].append(type(exc).__name__+": "+str(exc))
    # Keep published-core metric comparisons above unchanged. These independent
    # descriptions are additional fields, not fields expected in the GPU runner.
    if result["verification_status"]=="verified":
        main=[r for r in result["trials"] if r["stage"]=="evaluating"]
        for name,grouping in (("evaluation_by_split","split"),("evaluation_by_noise","noise_level")):
            for key,summary in result.get(name,{}).items():
                rows=[r for r in main if str(r[grouping])==str(key)]
                summary.update(group_diagnostics(rows,cache["classes"]))
        if "repeats" in result:
            result["repeats"].update(group_diagnostics([r for r in result["trials"] if r["stage"]=="repeating"],cache["classes"]))
    return result


def collect(jobs_path,state_path,features_root,pooling_audit_path,output_dir):
    manifest,state,audit=read(jobs_path),read(state_path),read(pooling_audit_path)
    require(manifest.get("stage")=="vision_wang_bridge" and manifest["run_id"]==state["run_id"],"Wrong connected run identity")
    require(len(manifest["jobs"])==2 and {j["n_choices"] for j in manifest["jobs"]}=={3,4},"Expected both planned connected tasks")
    output=Path(output_dir).resolve();require(not output.exists(),"Never overwrite verified connected results")
    jobs=[]
    for job in manifest["jobs"]:
        require(sha256(pooling_audit_path)==job["scientific_preflight"]["pooling_audit_sha256"],"Prepared pooling audit changed")
        cache=load_task_cache(Path(features_root)/job["tasks"][0],job["tasks"][0])
        jobs.append(collect_job(job,manifest,state["jobs"].get(job["job"],{}),Path(state_path).resolve().parent,cache,audit))
    runnable=[j for j in jobs if j["scientific_status"]!="blocked_empty_population"]
    status="invalid" if any(j["verification_status"]=="invalid" for j in jobs) else "complete_with_blocked_task" if all(j["scientific_status"]=="complete" for j in runnable) else "partial" if any(j["trials"] for j in jobs) else "unavailable"
    result=dict(schema=SCHEMA,run_id=manifest["run_id"],status=status,collected_at=datetime.now(timezone.utc).isoformat(),
                jobs_manifest_sha256=sha256(jobs_path),deployment_sha256=sha256(state_path),pooling_audit_sha256=sha256(pooling_audit_path),
                collector_sha256=sha256(__file__),interpretation_note=NOTE,jobs=jobs)
    output.mkdir(parents=True)
    (output/"comparison.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    rows=[dict(task=j["task"],**r) for j in jobs for r in j["trials"]]
    if rows:
        with (output/"trials.csv").open("w",newline="",encoding="utf-8") as stream:
            fields=[k for k in rows[0] if k not in ("input_mean_hz","input_peak_hz")]
            writer=csv.DictWriter(stream,fieldnames=fields,extrasaction="ignore");writer.writeheader();writer.writerows(rows)
    with (output/"comparison.csv").open("w",newline="",encoding="utf-8") as stream:
        fields=["task","scientific_status","group","n","accuracy","balanced_accuracy","ties","no_decisions","median_neural_latency_ms",
                "zero_input_trial_fraction","active_window_total_input_mean_hz"]
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for job in jobs:
            groups={**job.get("evaluation_by_split",{}),**{"noise_"+str(k):v for k,v in job.get("evaluation_by_noise",{}).items()}}
            if not groups:
                writer.writerow(dict(task=job["task"],scientific_status=job["scientific_status"],group="not_evaluated"))
            for group,summary in groups.items():
                writer.writerow(dict(task=job["task"],scientific_status=job["scientific_status"],group=group,
                    **{key:summary[key] for key in ("n","accuracy","balanced_accuracy","ties","no_decisions")},
                    zero_input_trial_fraction=summary.get("zero_input_trial_fraction"),
                    active_window_total_input_mean_hz=summary.get("active_window_total_input_mean_hz"),
                    median_neural_latency_ms=(summary["neural_latency_ms_quantiles"][1] if summary["neural_latency_ms_quantiles"] else None)))
    with (output/"input_strength_by_noise.csv").open("w",newline="",encoding="utf-8") as stream:
        fields=["task","noise_level","pool","n","mean_input_hz","input_p10_hz","input_median_hz","input_p90_hz",
                "mean_peak_input_hz","peak_p10_hz","peak_median_hz","peak_p90_hz","zero_input_trial_fraction"]
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for job in jobs:
            for noise,summary in job.get("evaluation_by_noise",{}).items():
                if not summary["n"]:continue
                for pool,name in enumerate(summary["classes"]):
                    q=summary["active_window_input_mean_hz_quantiles_by_pool"][pool]
                    peak=summary["active_window_input_peak_hz_quantiles_by_pool"][pool]
                    writer.writerow(dict(task=job["task"],noise_level=noise,pool=name,n=summary["n"],
                        mean_input_hz=summary["active_window_input_mean_hz_by_pool"][pool],input_p10_hz=q[0],input_median_hz=q[1],input_p90_hz=q[2],
                        mean_peak_input_hz=summary["active_window_input_peak_hz_by_pool"][pool],peak_p10_hz=peak[0],peak_median_hz=peak[1],peak_p90_hz=peak[2],
                        zero_input_trial_fraction=summary["zero_input_trial_fraction"]))
    with (output/"response_frequencies.csv").open("w",newline="",encoding="utf-8") as stream:
        fields=["task","group","response","count","n","probability"]
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for job in jobs:
            groups={**job.get("evaluation_by_split",{}),**{"noise_"+str(k):v for k,v in job.get("evaluation_by_noise",{}).items()}}
            for group,summary in groups.items():
                for i,name in enumerate(summary["prediction_columns"]):
                    writer.writerow(dict(task=job["task"],group=group,response=name,count=summary["response_counts"][i],n=summary["n"],
                        probability=summary["response_probabilities"][i] if summary["response_probabilities"] is not None else None))
    lines=["Verified frozen Vision → full-spiking Wang baseline", "",NOTE,""]
    for job in jobs:
        lines.append(f"{job['task']}: {job['scientific_status']}; raw batches verified {job.get('verified_batches',0)}/{job.get('expected_batches',0)}.")
        if job.get("selected_candidate"):lines.append("TRAIN-selected method/gain: "+json.dumps(job["selected_candidate"]))
        for split,summary in job.get("evaluation_by_split",{}).items():lines.append(f"{split}: n={summary['n']}, accuracy={summary['accuracy']}, no decision={summary['no_decisions']}, ties={summary['ties']}.")
        for noise,summary in job.get("evaluation_by_noise",{}).items():
            if summary["n"]:
                lines.append(f"Noise {noise}: active-window mean input per pool (Hz) {summary['active_window_input_mean_hz_by_pool']}; "
                    f"zero-input trials {summary['zero_input_trial_count']}/{summary['n']}; "
                    f"response probabilities {dict(zip(summary['prediction_columns'],summary['response_probabilities']))}.")
        lines.extend(job.get("errors",[])+job.get("warnings",[]));lines.append("")
    (output/"report.txt").write_text("\n".join(lines)+"\n",encoding="utf-8")
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("jobs","state","features-root","pooling-audit","output"):parser.add_argument("--"+name,type=Path,required=True)
    args=parser.parse_args()
    report=collect(args.jobs,args.state,args.features_root,args.pooling_audit,args.output)
    print(json.dumps(dict(status=report["status"],run_id=report["run_id"],tasks={j["task"]:j["scientific_status"] for j in report["jobs"]})))
    raise SystemExit(1 if report["status"]=="invalid" else 0)
