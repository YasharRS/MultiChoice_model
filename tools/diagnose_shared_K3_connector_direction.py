"""Local, source-grouped residual association for one fixed shared connector direction.

This does not predict native performance or prepare/upload a native experiment.
The frozen human-trained head is held fixed: the folds assess only the NEW
direction conditional on that head and the already-used descriptive cohort.
"""
from __future__ import annotations

import argparse
import csv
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

METHOD = dict(schema="shared_K3_rank_one_residual_diagnostic_method_v1", early_bins=6,
    total_bins=30, exposure_ms=500., fixed_class_contrast=[0., 1., -1.],
    ridge_relative_strength=1., ridge_formula="trace(X_train.T@X_train)/feature_dimension",
    intercept_in_direction=False, projection="Euclidean orthogonal complement of frozen W column span",
    feature_summary="mean of first six bins; no feature or amplitude selection",
    qualification="strict aggregate out-of-source MSE improvement over BOTH null0 and train-mean intercept",
    qualification_tolerance=1e-12, early_action_fraction=.05, whole_schedule_action_fraction=.05,
    direction_is_native_response_Jacobian=False, physical_or_selection_acceptance=False)
HISTORY_SHA = "99a34039d6b252d32202dc091ca24f7ebfc1e11ba0fb7bf30cf75b831bf903a5"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def pin(path):
    path = Path(path).resolve()
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return dict(path=str(path), sha256=digest, bytes=path.stat().st_size)


def checked(receipt):
    require(pin(receipt["path"])["sha256"] == receipt["sha256"], "Pinned diagnostic input changed")
    return Path(receipt["path"])


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return pin(path)


def projected_early(phi, weights):
    require(phi.ndim == 3 and phi.shape[1] == 30 and weights.shape[0] == phi.shape[2]
            and weights.shape[1] == 3 and np.isfinite(weights).all(), "Frozen K3 feature/head geometry differs")
    require(np.isfinite(phi).all(), "Nonfinite frozen features")
    u, s, _ = np.linalg.svd(weights, full_matrices=False)
    rank = int(np.sum(s > np.finfo(float).eps * max(weights.shape) * s[0])) if s[0] else 0
    q = u[:, :rank]
    early = np.mean(phi[:, :6], axis=1)
    return early - (early @ q) @ q.T, q


def ridge_direction(x, y):
    require(x.ndim == 2 and y.shape == (len(x),) and len(x) > 1
            and np.isfinite(x).all() and np.isfinite(y).all(), "Finite matching training arrays required")
    gram = x.T @ x
    strength = float(np.trace(gram) / x.shape[1])
    require(strength > 0 and np.isfinite(strength), "No projected training feature action")
    return np.linalg.solve(gram + strength * np.eye(x.shape[1]), x.T @ y), strength


def source_folds(sources, protocol=None):
    unique = set(sources)
    require(len(unique) >= 5, "At least five source groups required")
    if protocol is None:
        assigned = {s: int(hashlib.sha256(("shared_K3_connector_v1|"+s).encode()).hexdigest(), 16) % 5 for s in unique}
        kind = "fixed_SHA256_source_fivefold_fallback"
    else:
        assigned = {}
        folds = protocol["tasks"]["3class"]["folds"]["source"]
        require(len(folds) == 5, "Original five source folds required")
        for f in folds:
            valid = f["validation_ids"]
            require(len(valid) == len(set(valid)) and not set(valid) & set(assigned)
                    and set(valid) <= unique and set(f["train_ids"]) == unique-set(valid)
                    and not set(f["train_ids"]) & set(valid), "Original source folds leak or mismatch")
            assigned.update({s: int(f["fold"]) for s in valid})
        require(set(assigned) == unique, "Original folds omit a current source")
        kind = "original_protocol_source_folds"
    require(len(set(assigned.values())) == 5, "Five nonempty source folds required")
    return np.array([assigned[s] for s in sources]), kind


def metrics(y, prediction):
    return dict(MSE=float(np.mean((y-prediction)**2)), MAE=float(np.mean(np.abs(y-prediction))))


def crossfit(phi, weights, y, sources, folds, *, deadline=float("inf")):
    x, q = projected_early(phi, weights)
    require(len(y) == len(x) == len(sources) == len(folds) and np.isfinite(y).all(), "Image support differs")
    require(all(len(set(folds[np.array(sources) == s])) == 1 for s in set(sources)), "Noise variants leak source folds")
    predicted, intercept = np.full(len(x), np.nan), np.full(len(x), np.nan)
    rows = []
    for f in sorted(set(folds)):
        require(time.monotonic() < deadline, "Local diagnostic time budget expired")
        train, test = folds != f, folds == f
        require(train.any() and test.any(), "Empty training/evaluation fold")
        coef, strength = ridge_direction(x[train], y[train])
        predicted[test] = x[test] @ coef
        intercept[test] = np.mean(y[train])
        rows.append(dict(fold=int(f), train_images=int(train.sum()), evaluation_images=int(test.sum()),
            train_sources=len(set(np.array(sources)[train])), evaluation_sources=len(set(np.array(sources)[test])),
            ridge_strength=strength, train=metrics(y[train], x[train]@coef),
            evaluation=metrics(y[test], predicted[test]), null=metrics(y[test], np.zeros(test.sum())),
            intercept_only=metrics(y[test], intercept[test])))
    require(np.isfinite(predicted).all() and np.isfinite(intercept).all(), "Every image must have exactly one held prediction")
    scores = dict(direction=metrics(y, predicted), null=metrics(y, np.zeros(len(y))), intercept_only=metrics(y, intercept))
    qualified = scores["direction"]["MSE"] + METHOD["qualification_tolerance"] < min(scores["null"]["MSE"], scores["intercept_only"]["MSE"])
    return dict(folds=rows, aggregate_out_of_source=scores, qualified=bool(qualified),
                projection_rank=int(q.shape[1]), projected_feature_dimension=int(x.shape[1]-q.shape[1])), x, q


def bounded_direction(phi, weights, x, q, y):
    coef, strength = ridge_direction(x, y)
    coef -= q @ (q.T @ coef)
    b = np.array(METHOD["fixed_class_contrast"])
    original = phi @ weights
    raw_action = (phi @ coef)[:, :, None] * b
    early_limit = METHOD["early_action_fraction"] * float(np.max(np.abs(original[:, :6])))
    full_limit = METHOD["whole_schedule_action_fraction"] * float(np.max(np.abs(original)))
    early_max = float(np.max(np.abs(raw_action[:, :6])))
    full_max = float(np.max(np.abs(raw_action)))
    require(min(early_limit, full_limit, early_max, full_max) > 0, "No nonzero bounded connector direction")
    scale = min(1., early_limit/early_max, full_limit/full_max)
    a = scale * coef
    changed = phi @ (weights + a[:, None]*b)
    action = changed-original
    require(np.isfinite(changed).all() and np.max(np.abs(action[:, :6])) <= early_limit*(1+1e-10)
            and np.max(np.abs(action)) <= full_limit*(1+1e-10), "Whole-schedule connector action bound failed")
    orthogonality = float(np.linalg.norm(weights.T@a))
    require(orthogonality <= 1e-10*max(1.,np.linalg.norm(weights)*np.linalg.norm(a)), "Column-span component survived projection")
    return a, b, changed, dict(full_cohort_ridge_strength=strength, scale=scale,
        early_action_limit=early_limit, whole_schedule_action_limit=full_limit,
        early_action_max=float(np.max(np.abs(action[:, :6]))), whole_schedule_action_max=float(np.max(np.abs(action))),
        head_column_orthogonality_norm=orthogonality, direction_l2=float(np.linalg.norm(a)))


def choice_residual(target, samples, native_rows, human_rows):
    n = len(samples)
    require(target["task"] == "3class" and n == target["images"] == 540
            and target["image_ids"] == list(range(n)), "All540 current choice images required")
    lookup = {(s["source_id"], float(s["noise_level"])): i for i,s in enumerate(samples)}
    require(len(lookup) == n and all(target["image_metadata"][str(i)] == [s["source_id"],s["noise_level"],s["label"]]
                                   for i,s in enumerate(samples)), "Feature/filtered-target join differs")
    human, counts, native = np.zeros(n), np.zeros(n, dtype=int), np.zeros(n)
    seen_human, seen_native = set(), set()
    for row in human_rows:
        require(row["task"] == "3class" and row["valid_choice"].lower() == "true", "Filtered choice row invalid")
        i = lookup[row["source_id"],float(row["noise_level"])]; key=(i,row["subject_id"])
        choice=int(row["choice_vision"])
        require(key not in seen_human and choice in (0,1,2) and int(row["true_label_vision"]) == samples[i]["label"], "Human image/person/class join differs")
        seen_human.add(key);counts[i]+=1;human[i]+=(choice==1)-(choice==2)
    require(len(seen_human) == target["observations"] == 10785 and np.all(counts>0), "Filtered full-cohort choice support differs")
    for row in native_rows:
        i,r=row["index"],row["repeat"];key=(i,r)
        require(key not in seen_native and i in range(n) and r in (0,1,2)
                and [row["source_id"],row["noise_level"],row["label"]] == target["image_metadata"][str(i)], "Native image/source/repeat join differs")
        choice=row["choice"]
        require((choice in (0,1,2) and not row["tie"] and not row["timeout"])
                or (choice == -1 and row["tie"] != row["timeout"]), "Native outcome invalid")
        seen_native.add(key);native[i]+=(choice==1)-(choice==2)
    require(len(seen_native)==n*3, "All actual native R3 paths required")
    return human/counts-native/3, dict(human_rows=int(counts.sum()), images=n,
        human_rows_per_image=[int(counts.min()),int(counts.max())], actual_native_paths=len(seen_native),
        C_mask_applied_to_choice=False, ties_and_timeouts_preserved_as_zero_Dog_Horse_contrast=True)


def intake(replay_path, prepared_path, history_path, protocol_path, deadline):
    from tools import audit_filtered_connector_replay as feature, route_filtered_wang_bayesian as route
    replay=read(replay_path)
    require(replay["status"] == "verified" and replay["source_sha256"] == pin(feature.__file__)["sha256"], "Exact verified connector replay source required")
    lineage=read(checked(replay["lineage"]));model=next(m for m in lineage["tasks"] if m["task"]=="3class")
    record=next(r for r in replay["tasks"] if r["task"]=="3class")
    require(feature.replay(model, checked(record["feature_plan"])) == record, "Full30-bin original sensory replay differs")
    phi=np.load(checked(record["feature_array"]),allow_pickle=False,mmap_mode="r")
    weights=np.load(checked(record["head"]),allow_pickle=False)
    prepared_pin,prepared=route._load(prepared_path);history_pin,history=route._load(history_path)
    require(history_pin["sha256"]==HISTORY_SHA, "Only original current working-head actual history admitted")
    state=route.frozen._target_state(prepared,"3class")
    auth=route._authenticate(prepared_pin,prepared,"3class",history_pin,state,cache={},deadline=deadline)
    working=[x for x in auth["actual"].values() if x["record"]["repeat_ids"]==[0,1,2]
             and x["record"]["class_gain_spec"]["class_log_gains"]==[0.,.05,-.05]]
    require(len(working)==1, "Exactly one actual working-head R3 record required")
    target=state[1];samples=read(checked(record["feature_plan"]))["features"]["samples"]
    with checked(target["input_pins"]["dataset"]).open(encoding="utf-8-sig",newline="") as stream:
        y,coverage=choice_residual(target,samples,working[0]["rebuilt"]["rows"],csv.DictReader(stream))
    sources=[s["source_id"] for s in samples]
    require(all(sum(s==g for s in sources)==5 for g in set(sources)), "Each source needs allfive noises")
    folds,fold_method=source_folds(sources,read(protocol_path) if protocol_path.is_file() else None)
    with ZipFile(checked(record["capsule"])) as z:
        with np.load(BytesIO(z.read("final_wang_frozen_inputs/evidence.npz")),allow_pickle=False) as array:
            frozen=array["input_evidence"].copy()
    return dict(phi=phi,weights=weights,y=y,sources=sources,folds=folds,fold_method=fold_method,
        coverage=coverage,record=record,model=model,target=target,frozen_evidence=frozen,
        working_native_bank=working[0]["record"]["native_bank"],working_endpoints=working[0]["record"]["endpoints"],
        cost_ancestry=auth["costs"],DT_offset_s=state[2]["DT_offset_s"])


def run(replay,prepared,history,protocol,output):
    from tools.monitor_intrinsic_filtered_wang import numerical_slot
    from tools.kaggle_parallel_vision import state_lock
    output=Path(output);require(not output.exists(), "Preserve prior diagnostic output")
    output.mkdir(parents=True)
    pins={name:pin(path) for name,path in dict(replay=replay,prepared=prepared,history=history).items()}
    pins["protocol"] = pin(protocol) if Path(protocol).is_file() else None
    registration=save(output/"prospective_method.json",dict(method=METHOD,input_pins=pins,source=pin(__file__),
        recorded_at=datetime.now(timezone.utc).isoformat(),actual_fits_started=False,accepted=False))
    wall,cpu=time.monotonic(),time.process_time()
    with numerical_slot(state_lock,ROOT.parent/"work/native_intrinsic_observer_coordination"), threadpool_limits(limits=1):
        data=intake(Path(replay),Path(prepared),Path(history),Path(protocol),wall+120)
        result,x,q=crossfit(data["phi"],data["weights"],data["y"],data["sources"],data["folds"],deadline=wall+120)
        final=None;domain=None
        if result["qualified"]:
            a,b,changed,bound=bounded_direction(data["phi"],data["weights"],x,q,data["y"])
            contrast=data["record"]["contrast"];u=np.exp([0.,.05,-.05])
            positive=np.maximum(changed,0.)
            proposed=(contrast*positive+(1-contrast)*positive.mean(axis=-1,keepdims=True))*u
            original=data["frozen_evidence"]*u
            hz=data["record"]["gain_hz"]
            require(np.isfinite(proposed).all() and np.min(proposed)>=0, "Full schedule evidence leaves native nonnegative finite domain")
            delta=np.abs(proposed-original)
            require(np.max(delta)<=bound["whole_schedule_action_limit"]*float(np.max(u))*(1+1e-9), "Rectification/contrast full schedule readback exceeds action bound")
            require(np.array_equal(np.zeros((1,data["weights"].shape[0]))@(data["weights"]+a[:,None]*b),np.zeros((1,3))), "Zero feature input no longer zero")
            domain=dict(all540_images_all30_bins_checked=True, early_max_change_Hz=float(np.max(delta[:,:6])*hz),
                whole_schedule_max_change_Hz=float(np.max(delta)*hz),minimum_proposed_rate_Hz=float(np.min(proposed)*hz),
                maximum_proposed_rate_Hz=float(np.max(proposed)*hz), zero_input_exact=True,
                static_q95=data["record"]["static_q95"],global_gain_fixed=data["model"]["gain"],
                contrast_fixed=contrast,working_post_contrast_log_gains_fixed=[0.,.05,-.05],
                physical_spike_or_control_validation_performed=False)
            final=save(output/"direction.json",dict(schema="prospective_shared_K3_rank_one_direction_v1",a=a.tolist(),b=b.tolist(),
                formula="W_new=W_frozen+a[:,None]*b[None,:]; existing rectification/contrast then fixed working class scaling",
                base_head=data["record"]["head"],basis=data["record"]["basis"],feature_array=data["record"]["feature_array"],
                native_evidence=data["record"]["original_evidence_sha256"],bound=bound,full_schedule_domain=domain,
                prospective_method=registration,native_performance_predicted=False,accepted=False))
    report=dict(schema="shared_K3_connector_source_grouped_diagnostic_v1",prospective_method=registration,input_pins=pins,
        recorded_at=datetime.now(timezone.utc).isoformat(),status="local_association_qualified" if result["qualified"] else "closed_negative_local_association",
        diagnostic=result,coverage=data["coverage"],fold_method=data["fold_method"],direction=final,full_schedule_domain=domain,
        working_native_bank=data["working_native_bank"],working_endpoints=data["working_endpoints"],cost_ancestry=data["cost_ancestry"],
        DT_slope=1.,DT_offset_s=data["DT_offset_s"],scope="filtered_DT3_C1_full_cohort_fit",
        limitations=["Conditional crossfitting of the NEW direction, not untouched full-pipeline validation: frozen human-trained head and native history already use this cohort.",
            "Response is pooled human minus actual-R3 Dog-Horse choice contrast per image; ties/timeouts contribute zero contrast, never disappear.",
            "Residual association is not a native response Jacobian, an accuracy/J improvement prediction, or causal timing evidence.",
            "Repeated seed/slot streams are shared across images; source folds are not independent neural datasets and no fold-based inferential confidence is claimed.",
            "Projection excludes existing head column span before rectification; nonlinear native effects and allfive guards require future actual native evaluation.",
            "Full schedule bound uses feature action, not a guarantee of neural control eligibility. No new native job or candidate acceptance is authorized."],
        cost=dict(process_CPU_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-wall,
            shared_native_CPU_slots=2,threads=1,ridge_folds=5,full_cohort_final_ridge_fits=int(result["qualified"])),
        native_paths_added=0,remote_submissions=0,accepted=False,goal_complete=False)
    return save(output/"diagnostic.json",report)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("replay","prepared","history","protocol","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(run(args.replay,args.prepared,args.history,args.protocol,args.output)))


if __name__ == "__main__":
    main()
