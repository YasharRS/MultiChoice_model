"""Independently verify the two descriptive Goal38 connector fits without refitting."""

from argparse import ArgumentParser
from collections import Counter
import csv
from hashlib import file_digest, sha256
import json
import math
import os
from pathlib import Path
import time

for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","BLIS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np

from tools.kaggle_parallel_vision import state_lock, write_json


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent/"work"/"pooled_human_fit_20261111_v38"
RESULT_SHA = "73523d52064b936a2f394a402bbf98ff99fe03b7416189d7b23c8329ada4b0b5"
PROTOCOL_SHA = "a66fc488cf004c2e5ac901cb6a610832ca799befbf8ab0bbff03d07472541518"
TRIALS_SHA = "590c2c6d5cca779476997af94557e560766297ae6a45e1f734850b3336c6ef45"
CHECKPOINTS = {
    "3class":"616ebd934558704b008775f0004190416cc52743733284bab47b030aded5a966",
    "4class":"295e4889600b15f6f86ed8dee88c305fce7e50600f6c3e4242073087acf0d54b",
}
SCOPE = "same_cohort_full_corpus_descriptive"
ALPHA = .01
STEP = .5
SIG = ("trial_id","subject_id","source_id","true_label_vision","choice_vision","noise_level",
       "decision_time_s","reaction_time_s","confidence_0_100","valid_choice","valid_DT","valid_RT","valid_C")


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def binding(path):
    path = Path(path).resolve(strict=True)
    with path.open("rb") as stream:
        return dict(path=str(path),sha256=file_digest(stream,"sha256").hexdigest())


def bound(ref):
    path = Path(ref["path"])
    require(binding(path) == ref,"Immutable dependency differs: "+path.name)
    return path


def read(path):
    return json.loads(Path(path).read_bytes())


def typed(row,key):
    text = row[key]
    if key.startswith("valid_"):
        require(text in ("True","False"),"Explicit endpoint validity required")
        return text == "True"
    if key in ("true_label_vision","choice_vision"):
        return int(text) if text else -1
    if key in ("noise_level","decision_time_s","reaction_time_s","confidence_0_100"):
        value = float(text) if text else math.nan
        return value if math.isfinite(value) else None
    return text


def own_counts(rows,samples,k,proof):
    indices = {(row["source_id"],row["noise_level"]):i for i,row in enumerate(samples)}
    require(len(indices) == len(samples),"Unique stimulus identities required")
    counts = np.zeros((len(samples),k),dtype=np.int64)
    observed,subjects = set(),set()
    flags = Counter()
    signatures = []
    for row in sorted(rows,key=lambda v:v["trial_id"]):
        values = tuple(typed(row,key) for key in SIG)
        signatures.append(values)
        trial,person,source,label,choice,noise,*_ = values
        i = indices[source,noise]
        key = person,i
        require(key not in observed and samples[i]["label"] == label
                and row["valid_choice"] == "True" and 0 <= choice < k,"Original source/subject/choice rows differ")
        observed.add(key)
        subjects.add(person)
        counts[i,choice] += 1
        flags.update({f:int(row[f] == "True") for f in SIG[-4:]})
    digest = sha256(json.dumps(signatures,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
    require(len(rows) == len(observed) == 20*len(samples) == proof["observations"]
            and len(subjects) == proof["participants"] == 20 and np.all(counts.sum(1) == 20)
            and digest == proof["full_corpus_signature"] and dict(flags) == proof["valid_endpoints"],
            "The full original corpus, endpoint validity, or trial signature differs")
    return counts/20.,digest,dict(flags)


def z_values(x,weights):
    return np.einsum("ntd,dk->ntk",x,weights,optimize=False)


def integrated(z,lengths):
    m = np.einsum("ntk,t->nk",np.maximum(z,0.),lengths,optimize=False)
    totals = m.sum(1)
    p = np.divide(m,totals[:,None],out=np.zeros_like(m),where=totals[:,None]>0.)
    return p,totals


def nonlinear(z,lengths,target):
    p,total = integrated(z,lengths)
    return float(np.mean(np.sum((p-target)**2,axis=1)+(total == 0.))),total


def linear_part(x,z,direction,lengths,target):
    p,total = integrated(z,lengths)
    active = z > 0.
    inv = np.divide(1.,total,out=np.zeros_like(total),where=total>0.)
    dz = z_values(x,direction)
    dm = np.einsum("ntk,t->nk",active*dz,lengths,optimize=False)
    Jd = (dm-p*dm.sum(1,keepdims=True))*inv[:,None]
    residual = p-target

    def adjoint(v):
        coeff = (v-np.sum(v*p,axis=1,keepdims=True))*(inv[:,None]/len(p))
        local = coeff[:,None,:]*active*lengths[None,:,None]
        return np.einsum("ntd,ntk->dk",x,local,optimize=False)

    change = float(np.mean(np.sum(Jd**2+2.*Jd*residual,axis=1)))
    return adjoint(Jd+residual),adjoint(residual),change


def scheduled(z,physical):
    raw = np.maximum(z,0.)
    c = physical["contrast"]
    protected = c*raw+(1.-c)*np.mean(raw,axis=-1,keepdims=True) if c != 1. else raw
    return protected*(40.*physical["gain"]/physical["q95"])


def archived_reference(ref,samples,means,physical):
    found,error = set(),0.
    with bound(ref).open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["repeat"] != 0:
                continue
            i = row["index"]
            require(type(i) is int and 0 <= i < len(samples) and i not in found
                    and all(row[k] == samples[i][k] for k in ("source_id","noise_level","label"))
                    and row["native_seed"] == 2026110201 and row["setting"]["gain"] == physical["gain"]
                    and row["setting"]["contrast"] == physical["contrast"] and row["setting"]["window_ms"] == 1000.,
                    "Archived protected native trajectory identity differs")
            error = max(error,float(np.max(abs(np.array(row["input_mean_hz"])-means[i]))))
            found.add(i)
    require(len(found) == len(samples) and error <= 1e-8,"Protected physical schedules differ")
    return error


def close(a,b,atol=1e-12):
    return math.isclose(a,b,abs_tol=atol,rel_tol=0.)




def verify_task(task,entry,reg,rows):
    k = int(task[0])
    spec = reg["inputs"][task]
    artifact = read(bound(entry["result"]))
    support = artifact["support"]
    worker = read(bound(spec["worker"]))
    frozen = worker["features"]
    samples = frozen["samples"]
    require(artifact["task"] == task and artifact["status"] == "accepted_descriptive_CPU_head"
            and entry["exit_code"] == 0 and support == reg["preflight"][task]
            and artifact["scope"] == SCOPE and artifact["exact_half_step"] == STEP
            and not artifact["held_pipeline_changed"] and artifact["new_native_paths"] == 0
            and not artifact["independently_validated_generalization"]
            and frozen["case_identity"]["checkpoint_sha256"] == CHECKPOINTS[task]
            and len(samples) == {3:540,4:720}[k],"Frozen task or fit scope differs")
    for name,ref in spec["frozen"].items():
        require(frozen[name] == ref,"Frozen feature identity differs")
        bound(ref)
    counts,signature,flags = own_counts(rows,samples,k,support)
    start_manifest = read(bound(spec["starting_manifest"]))
    physical = spec["physical"]
    require(start_manifest["identity"] == frozen["case_identity"]
            and physical["input_window_ms"] == [50.,1050.]
            and physical["gain"] == {3:16.,4:8.}[k]
            and physical["contrast"] == {3:.25,4:1.}[k],"Protected sensory operating point changed")
    if k == 3:
        start = start_manifest["contexts"]["source_0"]
        manifest_dir = Path(spec["starting_manifest"]["path"]).parent
        require(start["mapping_sha256"] == spec["starting_head"]["sha256"]
                and (manifest_dir/start["head_path"]).resolve() == bound(spec["starting_head"])
                and start["evidence_sha256"] == spec["starting_raw_evidence"]["sha256"]
                and start["source_frozen_RFF_mapping_sha256"] == frozen["fixed_visual_mapping"]["sha256"]
                and not start["held_responses_used_for_learning"]
                and start["positive_scale95"] == physical["q95"],"Protected K3 human-supervised prior differs")
    else:
        start = start_manifest["cases"]["causal-kernel"]
        require(start["mapping_sha256"] == frozen["fixed_visual_mapping"]["sha256"]
                and start["splits"]["test_noisy"]["sha256"] == spec["starting_raw_evidence"]["sha256"]
                and start["positive_scale95"] == physical["q95"] == frozen["baseline_scale95"],
                "Protected K4 visual-supervised prior differs")
    x = np.load(bound(frozen["phi"]),mmap_mode="r",allow_pickle=False)
    clean = np.load(bound(frozen["clean_phi"]),mmap_mode="r",allow_pickle=False)
    w0 = np.load(bound(spec["starting_head"]),allow_pickle=False)
    w1 = np.load(bound(artifact["head"]),allow_pickle=False)
    if k == 4:
        with np.load(bound(frozen["fixed_visual_mapping"]),allow_pickle=False) as bundle:
            require(np.array_equal(bundle["weights"],w0),"Visual mapping and protected K4 head differ")
    lengths = np.diff(np.rint(np.linspace(50.,1050.,31)/.1)*.1)/1000.
    labels = [r for r in read(bound(spec["clean_visual_samples"])) if r["noise_level"] == 0.]
    require(np.array_equal(lengths,frozen["lengths_s"]) and x.shape == (len(samples),30,256)
            and clean.shape == ({3:1122,4:1496}[k],30,256)
            and w1.shape == w0.shape == (256,k) and all(v.dtype == np.float64 for v in (x,clean,w1,w0))
            and np.isfinite(w1).all() and np.isfinite(w0).all() and len(labels) == len(clean)
            and set(Counter(r["label"] for r in labels).values()) == {len(clean)//k}
            and all(r["split"] == "train_augmented" and r["input"]["kind"] == "generated_visual_TRAIN" for r in labels)
            and {r["source_id"] for r in labels}.isdisjoint({r["source_id"] for r in samples}),"Frozen geometry or visual labels differ")
    onehot = np.eye(k)[[r["label"] for r in labels]]
    z0,z1 = z_values(x,w0),z_values(x,w1)
    v0,v1 = z_values(clean,w0),z_values(clean,w1)
    with np.load(bound(spec["starting_raw_evidence"]),allow_pickle=False) as archive:
        start_raw = archive["evidence"]
        require(np.array_equal(archive["source_ids"],[r["source_id"] for r in samples])
                and np.array_equal(archive["labels"],[r["label"] for r in samples])
                and np.array_equal(archive["noise"],[r["noise_level"] for r in samples]),
                "Archived protected input stimulus IDs differ")
    with np.load(bound(artifact["raw_evidence"]),allow_pickle=False) as archive:
        require(set(archive.files) == {"evidence","index"}
                and np.array_equal(archive["index"],np.arange(len(samples))),"Candidate stimulus-only payload differs")
        raw = archive["evidence"]
    prior_error = float(np.max(abs(np.maximum(z0,0.)-start_raw)))
    new_error = float(np.max(abs(np.maximum(z1,0.)-raw)))
    q95 = float(np.quantile(v0[v0>0.],.95))
    require(prior_error <= 1e-13 and new_error <= 1e-13
            and np.array_equal(z0>0.,start_raw>0.) and np.array_equal(z1>0.,raw>0.)
            and close(q95,physical["q95"],1e-13),"Physical prior, head, ReLU support or q95 differs")
    protected_means = np.einsum("ntk,t->nk",scheduled(start_raw,physical),lengths)
    archive_error = archived_reference(spec["native_reference"],samples,protected_means,physical)
    noisy_hz = float(scheduled(z1,physical).max())
    clean_hz = float(scheduled(v1,physical).max())
    require(close(noisy_hz,artifact["maximum_noisy_Hz"],1e-10) and close(clean_hz,artifact["maximum_clean_visual_Hz"],1e-10)
            and 0. <= min(noisy_hz,clean_hz) <= max(noisy_hz,clean_hz) <= 10000.
            and np.count_nonzero(z_values(np.zeros((1,30,256)),w1)) == 0,"Exact zero or physical Hz guard differs")

    h0,hm0 = nonlinear(z0,lengths,counts)
    h1,hm1 = nonlinear(z1,lengths,counts)
    c0,cm0 = nonlinear(v0,lengths,onehot)
    c1,cm1 = nonlinear(v1,lengths,onehot)
    ridge = ALPHA*float(np.sum((w1-w0)**2))
    added_zeros = [int(np.count_nonzero((a>0.)&(b==0.))) for a,b in ((hm0,hm1),(cm0,cm1))]
    initial,proposed = artifact["start"],artifact["proposed_half_step"]
    require(close(h0,initial["human_Brier"]) and close(h0,initial["human_regularized_Brier"])
            and close(h1,proposed["human_Brier"]) and close(ridge,proposed["regularizer"])
            and close(h1+ridge,proposed["human_regularized_Brier"])
            and close(c0,initial["clean_visual_Brier"]) and close(c1,proposed["clean_visual_Brier"])
            and c1 <= c0 and h1+ridge < h0-1e-12 and added_zeros == artifact["additional_zero_paths"] == [0,0]
            and all(artifact["guards"].values()),"Exact nonlinear objective or clean/zero guard differs")

    direction = (w1-w0)/STEP
    h,gh,h_change = linear_part(x,z0,direction,lengths,counts)
    v,gv,v_change = linear_part(clean,v0,direction,lengths,onehot)
    solver = artifact["solver"]
    dual,nu = solver["dual_multiplier"],solver["radial_multiplier"]
    radial = w0/np.linalg.norm(w0)
    stationarity = h+ALPHA*direction+dual*v+nu*radial
    rel = float(np.linalg.norm(stationarity)/max(np.linalg.norm(gh+dual*gv),1e-15))
    gauge = abs(float(np.sum(direction*radial)))
    complementarity = abs(dual*v_change)
    require(np.isfinite(rel) and rel <= 1e-8 and gauge <= 1e-8 and dual >= 0.
            and v_change <= 1e-11 and complementarity <= 1e-8
            and (dual>0.) == solver["constraint_active"]
            and close(v_change,solver["visual_quadratic_change"])
            and close(h_change+ALPHA*np.sum(direction**2),solver["human_quadratic_change"]),
            "Saved half-step fails independently reconstructed local KKT equations")
    return dict(task=task,observations=len(rows),stimuli=len(samples),valid_endpoints=flags,signature=signature,
        head=artifact["head"],evidence=artifact["raw_evidence"],starting_head=spec["starting_head"],
        checkpoint_sha256=CHECKPOINTS[task],fixed_RFF_basis=frozen["fixed_visual_mapping"],
        prior_raw_max_error=prior_error,candidate_raw_max_error=new_error,archived_mean_Hz_max_error=archive_error,
        original_q95=physical["q95"],independently_replayed_q95=q95,physical=physical,
        maximum_noisy_Hz=noisy_hz,maximum_clean_Hz=clean_hz,no_added_zero_paths=True,
        human_regularized_Brier_before=h0,human_regularized_Brier_after=h1+ridge,
        clean_visual_Brier_before=c0,clean_visual_Brier_after=c1,dual_multiplier=dual,
        local_visual_change=v_change,stationarity_relative_residual=rel,radial_residual=gauge,
        complementarity_residual=complementarity,producer_process_seconds=artifact["actual_process_seconds"])




def verify(result,output):
    started = time.process_time()
    source = binding(result)
    require(source["sha256"] == RESULT_SHA,"Exact Goal38 connector result required")
    comparison = read(result)
    reg = read(bound(comparison["registration"]))
    require(comparison["schema"] == "goal38_descriptive_connector_result_v1"
            and comparison["status"] == "terminal" and comparison["scope"] == SCOPE
            and comparison["accepted"] == list(CHECKPOINTS) and comparison["new_native_paths"] == 0
            and not comparison["held_pipeline_changed"] and not comparison["held_generalization_established"]
            and reg["status"] == "registered_before_one_step_fits" and reg["scope"] == SCOPE
            and reg["step"] == STEP and reg["alpha"] == ALPHA and reg["data_observations"] == 25200
            and reg["protocol"]["sha256"] == PROTOCOL_SHA and reg["trials"]["sha256"] == TRIALS_SHA,
            "The prospective descriptive-only contract changed")
    bound(reg["goal"])
    protocol = read(bound(reg["protocol"]))
    require(protocol["dataset"]["trials_sha256"] == TRIALS_SHA
            and Path(protocol["dataset"]["trials_path"]).resolve() == bound(reg["trials"]),
            "Original frozen human corpus differs")
    for ref in reg["sources"]:
        bound(ref)
    with bound(reg["trials"]).open(encoding="utf-8",newline="") as stream:
        rows = list(csv.DictReader(stream))
    require(len(rows) == len({row["trial_id"] for row in rows}) == 25200
            and Counter(row["task"] for row in rows) == {"3class":10800,"4class":14400},
            "Incomplete or duplicate original corpus")
    entries = {row["task"]:row for row in comparison["tasks"]}
    require(len(entries) == len(comparison["tasks"]) == 2 and set(entries) == set(CHECKPOINTS),
            "Two original task fits required")
    checks = [verify_task(task,entries[task],reg,[r for r in rows if r["task"] == task]) for task in CHECKPOINTS]
    output = output.resolve()
    require(output.is_relative_to(WORK) and output.parent.is_dir(),"Review must stay in descriptive work")
    with state_lock(output):
        require(not output.exists(),"Preserve original independent verification")
        receipt = dict(schema="goal38_descriptive_connectors_independent_v1",status="verified",
            scope=SCOPE,producer=source,registration=comparison["registration"],reviewer=binding(__file__),
            protocol=reg["protocol"],trials=reg["trials"],original_observations=25200,verified_heads=2,checks=checks,
            nonlinear_objective_and_local_KKT_independently_replayed=True,normalization_only_for_cpu_objective=True,
            full_corpus_observed=True,held_pipeline_changed=False,held_generalization_established=False,
            new_fits=0,new_native_paths=0,remote_actions=0,human_fit_accepted=False,goal_complete=False,
            actual_process_seconds=time.process_time()-started)
        write_json(output,receipt)
    return binding(output)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--result",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    print(json.dumps(verify(args.result,args.output)))


if __name__ == "__main__":
    main()

