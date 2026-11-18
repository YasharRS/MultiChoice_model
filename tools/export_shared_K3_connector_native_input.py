"""Export local K3 DATA evidence from one independently reviewed fixed direction.

No fitting, worker changes, packet construction, upload or native execution.
Candidate evidence is BEFORE existing working exp(u) scaling. The original
technical evidence NPZ is copied byte-for-byte for unchanged technical replay.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import sys
import time
from zipfile import ZipFile

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_name] = "1"
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from threadpoolctl import threadpool_limits
from behavioral.research.roshan_native_protocol import bin_ticks, validate_protocol
from tools import audit_filtered_connector_replay as replay_helper

LIMIT_BYTES = 2*2**20


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def pin(path):
    path=Path(path).resolve()
    with path.open("rb") as stream:
        value=hashlib.file_digest(stream,"sha256").hexdigest()
    return dict(path=str(path),sha256=value,bytes=path.stat().st_size)


def checked(receipt):
    require(pin(receipt["path"])["sha256"]==receipt["sha256"],"Pinned local input changed")
    return Path(receipt["path"])


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def encoded(value):
    return json.dumps(value,sort_keys=True,allow_nan=False).encode()


def contains_pin(value, expected):
    if isinstance(value,dict):
        if value.get("sha256")==expected["sha256"] and "path" in value:
            if Path(value["path"]).resolve()==Path(expected["path"]).resolve():
                return True
        return any(contains_pin(v,expected) for v in value.values())
    return isinstance(value,list) and any(contains_pin(v,expected) for v in value)


def reviewed_direction(review,diagnostic_pin,direction_pin):
    require(review.get("schema")=="independent_shared_K3_saved_direction_review_v1"
            and str(review.get("status","")).lower() in ("passed","pass","verified")
            and review.get("accepted",False) is False
            and contains_pin(review,diagnostic_pin) and contains_pin(review,direction_pin),
            "Independent PASS review must pin this exact actual diagnostic AND direction")


def evidence_from_head(phi,head,contrast):
    require(phi.dtype==head.dtype==np.float64 and phi.ndim==3 and phi.shape[1]==30
            and head.shape==(phi.shape[2],3) and np.isfinite(phi).all()
            and np.isfinite(head).all() and contrast==.25,"Frozen K3 float64 geometry/contrast required")
    positive=np.maximum(phi@head,0.)
    return contrast*positive+(1-contrast)*positive.mean(axis=-1,keepdims=True)


def scheduled_domain(candidate,gain_hz,protocol,log_gains,*,dt_ms=.1,sensory_event_scale=1.):
    validate_protocol(protocol)
    require(dt_ms==.1 and sensory_event_scale==1. and protocol["stimulus_duration_ms"]==500.
            and protocol["threshold_hz"]==25. and protocol["rate_dose"]=="preserve_expected_events"
            and candidate.dtype==np.float64 and candidate.ndim==3 and candidate.shape[1:]==(30,3)
            and np.isfinite(candidate).all() and np.min(candidate)>=0
            and np.isfinite(gain_hz) and gain_hz>0 and log_gains==[0.,.05,-.05],
            "Current K3 schedule, fixed working scaling and nonnegative domain required")
    widths=np.diff(bin_ticks(dt_ms,1000.))/np.diff(bin_ticks(dt_ms,500.))
    # This is EXACTLY the frozen image-DATA dose compensation, before its
    # repeated tick expansion. Nominal controls do not receive this factor.
    scheduled=candidate*np.exp(log_gains)[None,None,:]*gain_hz*widths[None,:,None]
    p=scheduled*dt_ms/1000./sensory_event_scale
    require(np.isfinite(scheduled).all() and np.min(p)>=0 and np.max(p)<1.,
            "Scheduled sensory dt*Hz leaves the native Poisson timestep domain")
    return dict(dt_ms=dt_ms,exposure_ms=500.,stimulus_onset_ms=50.,simulation_ms=3000.,
        rate_dose="preserve_expected_events",dose_width_ratios=widths.tolist(),
        working_scaling_application_count_in_this_check=1,
        minimum_scheduled_rate_Hz=float(np.min(scheduled)),maximum_scheduled_rate_Hz=float(np.max(scheduled)),
        maximum_dt_times_rate=float(np.max(p)),sensory_event_scale=1.,
        nominal_controls_dose_compensated=False,native_execution_or_control_pass_claimed=False)


def save_bytes(path,data):
    with Path(path).open("xb") as stream:
        stream.write(data)
    return pin(path)


def export(replay_path,prepared_path,diagnostic_path,review_path,output):
    from tools.monitor_intrinsic_filtered_wang import numerical_slot
    from tools.kaggle_parallel_vision import state_lock
    output=Path(output);require(not output.exists(),"Preserve previous immutable exports")
    diagnostic_pin=pin(diagnostic_path);diagnostic=read(diagnostic_path)
    require(diagnostic["status"]=="local_association_qualified" and diagnostic["diagnostic"]["qualified"] is True
            and diagnostic["accepted"] is False,"A qualified local association, not native acceptance, is required")
    direction_pin=diagnostic["direction"];direction=read(checked(direction_pin))
    reviewed_direction(read(review_path),diagnostic_pin,direction_pin)
    require(direction["schema"]=="prospective_shared_K3_rank_one_direction_v1"
            and direction["accepted"] is False and direction["native_performance_predicted"] is False,
            "One fixed prospective rank-one direction required")
    require(pin(replay_path)["sha256"]==diagnostic["input_pins"]["replay"]["sha256"]
            and pin(prepared_path)["sha256"]==diagnostic["input_pins"]["prepared"]["sha256"],
            "Diagnostic replay/preparation identity changed")
    method=read(checked(direction["prospective_method"]))
    require(direction["prospective_method"]==diagnostic["prospective_method"]
            and method["method"]["fixed_class_contrast"]==[0.,1.,-1.]
            and method["method"]["early_action_fraction"]==method["method"]["whole_schedule_action_fraction"]==.05,
            "Registered contrast or prospective action bounds changed")
    checked(method["source"])
    replay=read(replay_path);record=next(r for r in replay["tasks"] if r["task"]=="3class")
    require(replay["status"]=="verified" and replay["source_sha256"]==pin(replay_helper.__file__)["sha256"],
            "Verified current connector replay source required")
    lineage=read(checked(replay["lineage"]));model=next(r for r in lineage["tasks"] if r["task"]=="3class")
    for name in ("base_head","basis","feature_array"):
        original=record["head" if name=="base_head" else name]
        require(direction[name]["sha256"]==original["sha256"],"Direction belongs to another head/basis/feature array")
    prepared=read(prepared_path);lock_pin=prepared["tasks"]["3class"]["reference_lock"];lock=read(checked(lock_pin))
    require(lock["geometry"]["total_neurons"]==3000 and lock["DT_slope"]==1.
            and lock["DT_offset_s"]==diagnostic["DT_offset_s"]
            and lock["intrinsic_parameters"]["sensory_event_scale"]==1.,"Current physical geometry/clock differs")
    protocol=lock["native_protocol"];validate_protocol(protocol)
    baseline=read(checked(lock["native_bank"]));paired_pin=baseline["paired_plan"]
    paired=read(checked(paired_pin))
    bank=read(checked(diagnostic["working_native_bank"]));deployment=read(checked(bank["deployment"]))
    working=[r for r in bank["records"] if r["repeat_ids"]==[0,1,2]
             and r["class_gain_spec"]["class_log_gains"]==[0.,.05,-.05]]
    require(len(working)==1 and working[0]["endpoints"]==diagnostic["working_endpoints"]
            and working[0]["intrinsic_parameters"]==lock["intrinsic_parameters"]
            and digest(encoded(paired))==deployment["request"]["paired_plan_sha256"],"Working head/paired physical plan differs")
    wall,cpu=time.monotonic(),time.process_time()
    with numerical_slot(state_lock,ROOT.parent/"work/native_intrinsic_observer_coordination"),threadpool_limits(limits=1):
        require(replay_helper.replay(model,checked(record["feature_plan"]))==record,"Original full30-bin sensory tensor does not replay")
        phi=np.load(checked(record["feature_array"]),allow_pickle=False,mmap_mode="r")
        head=np.load(checked(record["head"]),allow_pickle=False)
        require(phi.shape==(540,30,256) and head.shape==(256,3),"Full current K3 feature geometry required")
        a,b=np.array(direction["a"],dtype=np.float64),np.array(direction["b"],dtype=np.float64)
        require(a.shape==(256,) and np.array_equal(b,[0.,1.,-1.]) and np.isfinite(a).all(),"One shared rank-one parameter vector required")
        require(np.linalg.norm(head.T@a)<=1e-10*max(1.,np.linalg.norm(head)*np.linalg.norm(a)),"Direction re-entered old class-column span")
        with ZipFile(checked(record["capsule"])) as archive:
            technical=archive.read("final_wang_frozen_inputs/evidence.npz")
            manifest=json.loads(archive.read("final_wang_frozen_inputs/manifest.json"))
        require(digest(technical)==record["original_evidence_sha256"]==direction["native_evidence"]
                ==manifest["evidence_sha256"],"Original technical tensor identity changed")
        with np.load(BytesIO(technical),allow_pickle=False) as arrays:
            original=arrays["input_evidence"].copy();index=arrays["index"].copy();gain=arrays["gain_hz"].copy()
        require(np.array_equal(index,np.arange(540)) and index.dtype==np.int64
                and original.dtype==gain.dtype==np.float64 and gain.shape==()
                and np.array_equal(evidence_from_head(phi,head,.25),original),"Original tensor/index/gain is not byte-exact")
        newhead=head+a[:,None]*b
        candidate=evidence_from_head(phi,newhead,.25)
        raw=(phi@newhead)-(phi@head)
        bounds=direction["bound"]
        require(float(np.max(np.abs(raw[:,:6])))<=bounds["early_action_limit"]*(1+1e-9)
                and float(np.max(np.abs(raw)))<=bounds["whole_schedule_action_limit"]*(1+1e-9),"Registered early/full schedule action bound exceeded")
        require(np.array_equal(evidence_from_head(np.zeros((1,30,256)),newhead,.25),np.zeros((1,30,3))),"Zero feature input became nonzero")
        domain=scheduled_domain(candidate,float(gain),protocol,[0.,.05,-.05])
        require(np.isclose(float(gain),record["gain_hz"],rtol=0,atol=0),"Static gain changed")
        npz=BytesIO();np.save(npz,candidate,allow_pickle=False)
        npy=BytesIO();np.save(npy,newhead,allow_pickle=False)
        require(len(technical)+len(npz.getvalue())+len(npy.getvalue())<LIMIT_BYTES-65536,"Export leaves no metadata budget below2MiB")
        output.mkdir(parents=True)
        payloads={"original_technical_evidence":save_bytes(output/"original_technical_evidence.npz",technical),
                  "candidate_DATA_evidence":save_bytes(output/"candidate_DATA_evidence.npy",npz.getvalue()),
                  "candidate_shared_head":save_bytes(output/"candidate_shared_head.npy",npy.getvalue())}
        require((output/"original_technical_evidence.npz").read_bytes()==technical,"Technical NPZ readback bytes changed")
        reread=np.load(output/"candidate_DATA_evidence.npy",allow_pickle=False)
        require(reread.dtype==np.float64 and np.array_equal(reread,candidate),"Candidate evidence readback changed")
        require(np.array_equal(np.load(output/"candidate_shared_head.npy",allow_pickle=False),newhead),"Shared head readback changed")
    identity=dict(schema="prospective_shared_K3_rank_one_native_input_identity_v1",task="3class",
        base_head=record["head"]["sha256"],basis=record["basis"]["sha256"],feature_array=record["feature_array"]["sha256"],
        direction=direction_pin["sha256"],candidate_head=payloads["candidate_shared_head"]["sha256"],
        candidate_evidence=payloads["candidate_DATA_evidence"]["sha256"],original_technical_evidence=digest(technical),
        candidate_evidence_canonical_float64_C_order_sha256=digest(candidate.tobytes(order="C")),
        candidate_head_canonical_float64_C_order_sha256=digest(newhead.tobytes(order="C")),
        original_index_canonical_int64_sha256=digest(index.tobytes(order="C")),
        paired_plan=digest(encoded(paired)),class_gain_spec=working[0]["class_gain_spec"],
        intrinsic_parameters=lock["intrinsic_parameters"],geometry=lock["geometry"],native_protocol=protocol,
        static_q95=record["static_q95"],global_gain=model["gain"],gain_hz=float(gain),contrast=.25,
        DT_slope=1.,DT_offset_s=lock["DT_offset_s"])
    record_out=dict(schema="local_shared_K3_rank_one_native_input_export_v1",recorded_at=datetime.now(timezone.utc).isoformat(),
        identity=identity,input_identity_sha256=digest(encoded(identity)),payloads=payloads,
        candidate_stage="after_relu_and_frozen_contrast_BEFORE_working_class_scaling",
        candidate_shape=[540,30,3],candidate_dtype="float64",working_class_scaling_already_applied=False,
        future_DATA_scaling_application_count_required=1,original_technical_tensor_byte_exact=True,
        zero_feature_input_exact_zero=True,full_schedule_domain=domain,
        pins=dict(replay=pin(replay_path),prepared=pin(prepared_path),diagnostic=diagnostic_pin,
            direction=direction_pin,independent_direction_review=pin(review_path),method=direction["prospective_method"],
            basis=record["basis"],feature_plan=record["feature_plan"],paired_plan=paired_pin,
            original_capsule=record["capsule"],reference_lock=lock_pin),
        raw_human_rows_or_targets_exported=False,per_image_fitted_parameters=False,
        native_controls_or_performance_verified=False,worker_or_hosted_sources_modified=False,
        uploads=0,notebook_packets=0,neural_runs=0,new_fits=0,accepted=False)
    manifest_pin=save_bytes(output/"export_manifest.json",json.dumps(record_out,indent=2,allow_nan=False).encode()+b"\n")
    log=dict(schema="local_shared_K3_native_input_export_run_v1",manifest=manifest_pin,source=pin(__file__),
        CPU_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-wall,threads=1,
        original_evidence_bytes=len(technical),candidate_evidence_bytes=len(npz.getvalue()),head_bytes=len(npy.getvalue()),
        new_fits=0,API_calls=0,hosted_sources_modified=0,accepted=False)
    log_pin=save_bytes(output/"run_log.json",json.dumps(log,indent=2,allow_nan=False).encode()+b"\n")
    total=sum(p.stat().st_size for p in output.iterdir())
    require(total<LIMIT_BYTES,"Full local export exceeds2MiB")
    return dict(manifest=manifest_pin,run_log=log_pin,total_export_bytes=total,accepted=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("replay","prepared","diagnostic","direction-review","output"):
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    print(json.dumps(export(a.replay,a.prepared,a.diagnostic,a.direction_review,a.output)))


if __name__=="__main__":
    main()
