"""Register and score the full-corpus descriptive Goal38 paired native transfer."""

from argparse import ArgumentParser
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","BLIS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from scipy.special import rel_entr
from threadpoolctl import threadpool_limits

from behavioral.pilot.observation import make_native
from behavioral.research.pooled_observation import fit_staged, make_target, score as fixed_score
from behavioral.research.pooled_protocol import read_rows
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import state_lock, write_json
from tools.protected_kinetic_api import bind, read, sha


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent/"work"
GOAL_WORK = WORK/"pooled_human_fit_20261111_v38"
V37 = ROOT/"research/HUMAN_FIT_GOAL_20261111_v37.json"
SCHEMA = "goal38_descriptive_native_score_registration_v1"
BANK_SCHEMA = "verified_goal38_descriptive_native_R0_v1"
SCOPE = "same_cohort_full_corpus_descriptive"
TASKS = ("3class","4class")
NORM_KEYS = dict(choice_jsd="choice_jsd",accuracy_mae="accuracy",DT_mean_mae_s="DT",RT_mean_mae_s="RT",C_mean_mae="C")
CHOICE_GUARDS = ("choice_jsd","accuracy_mae","max_response_bias","tie_fraction","timeout_fraction")
TOL = 1e-12
WATCHDOG = 30
REFERENCE_REVIEW = WORK/"goal38_descriptive_reference_independent_review_01"/"verification.json"
REFERENCE_REVIEW_SHA = "f668339c221cf79f40fbe5a4925ddaf8f9056374d23fff3daab4636ea7e05823"


def require(ok,message):
    if not ok:
        raise ValueError(message)


def checked(ref):
    path = Path(ref["path"]).resolve(strict=True)
    require(bind(path) == ref,"Bound dependency changed: "+path.name)
    return path


def new_path(path):
    path = path.resolve()
    require(path.is_relative_to(GOAL_WORK) and path.parent.is_dir() and not path.exists(),"Choose a fresh descriptive work path")
    return path


def fields(inputs_path,digest):
    require(sha(inputs_path) == digest,"Exact immutable input preparation required")
    inputs = read(inputs_path)
    fit = read(checked(inputs["fit"]))
    review = read(checked(inputs["independent_fit_review"]))
    plan = read(checked(fit["registration"]))
    goal = read(checked(inputs["goal"]))
    require(inputs["schema"] == "goal38_descriptive_native_inputs_v1" and inputs["status"] == "inputs_verified_not_submitted"
            and inputs["new_native_paths"] == 0 and inputs["held_pipeline_changed"] is False
            and review["status"] == "verified" and review["producer"] == inputs["fit"]
            and review["original_observations"] == 25200 and goal["revision"] == 38
            and goal["original_protocol"] == plan["protocol"] and set(inputs["tasks"]) == set(TASKS),
            "Exact full descriptive CPU inputs required")
    norm = read(V37)["source0_TRAIN_tolerances"]
    reference_proof = read(REFERENCE_REVIEW)
    require(sha(REFERENCE_REVIEW) == REFERENCE_REVIEW_SHA and reference_proof["status"] == "verified"
            and reference_proof["original_protocol"] == plan["protocol"]
            and reference_proof["original_trials"] == plan["trials"], "Independent matched reference calibration required")
    caps = {}
    for ref in reference_proof["producer_comparisons"]:
        report = read(checked(ref))
        reference_plan = read(checked(report["registration"]))
        for task in report["results"]:
            caps[task] = (reference_plan["max_nfev"],reference_plan["per_attempt_watchdog_seconds"])
    require(caps == {"3class":(400,30),"4class":(2000,30)}, "Original task-matched observation budgets differ")
    tasks = {}
    for task in TASKS:
        rec = inputs["tasks"][task]
        audit = read(checked(rec["input_review"]))
        native = read(checked(rec["plan"]))
        require(audit["status"] == "verified_offline" and audit["task"] == task
                and rec["paths"] == audit["paired_paths"] == int(task[0])*180
                and native["coverage"]["native_data_paths"] == rec["paths"]
                and audit["endpoints"] == plan["inputs"][task]["native_reference"],
                "Complete paired support or original reference differs")
        tasks[task] = dict(plan=rec["plan"],input_review=rec["input_review"],capsule=rec["manifest"],
            evidence=rec["evidence"],reference=audit["endpoints"],images=rec["paths"],
            balanced_report_indices=native["coverage"]["balanced_report_indices"],norms=norm[task],
            reference_fit=reference_proof["tasks"][task]["producer_report"],max_nfev=caps[task][0])
        require(reference_proof["tasks"][task]["endpoint"] == audit["endpoints"], "Reference fit belongs to different R0 paths")
        checked(tasks[task]["reference_fit"])
    return dict(scope=SCOPE,input_preparation=bind(inputs_path),fit=inputs["fit"],fit_review=inputs["independent_fit_review"],
        goal=inputs["goal"],norm_authority=bind(V37),protocol=plan["protocol"],trials=plan["trials"],tasks=tasks,
        reference_review=bind(REFERENCE_REVIEW),
        sources=[bind(Path(__file__)),bind(ROOT/"behavioral/research/pooled_observation.py"),
                 bind(ROOT/"behavioral/pilot/observation.py"),bind(ROOT/"behavioral/research/pooled_protocol.py")],
        parametric_observer=dict(kind="parametric",seconds_per_arm=WATCHDOG,scope="whole same cohort"),
        simple_readout="Fixed whole-window argmax of integrated actual candidate input rates. Zero is omission, exact tie stays tie. "
                       "Half final winner drive time is an offline elapsed proxy; runner-up gap uses mean input Hz. Same observer.",
        no_image="Per-noise response frequencies and DT/RT/confidence means averaged equally over classes on the same cohort.",
        comparison_rule="Separate original margins, protected paired choice guards and joint comparisons. "
                        "All-corpus primary; fixed balanced subset reported using the same calibrated parameters only.",
        original_held_pipeline_changed=False,new_native_paths=0)


def register(inputs,digest,output):
    output = new_path(output)
    with state_lock(output):
        require(not output.exists(),"Preserve first score registration")
        write_json(output,dict(schema=SCHEMA,status="registered_before_native_outcomes_read",
                               recorded_at=datetime.now(timezone.utc).isoformat(),**fields(inputs,digest)))
    return bind(output)


def endpoints(ref,task,expected):
    rows = {}
    with checked(ref).open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["repeat"] != 0:
                continue
            i = row["index"]
            require(row["task"] == task and row["split"] == "test_noisy" and i in expected and i not in rows,
                    "Unexpected or duplicated R0 endpoint")
            rows[i] = row
    require(set(rows) == expected,"Incomplete full descriptive endpoint support")
    return rows


def simple_rows(spec,base_rows):
    manifest = read(checked(spec["capsule"]))
    with np.load(checked(spec["evidence"]),allow_pickle=False) as archive:
        raw = archive["candidate_raw_evidence"]
        require(np.array_equal(archive["indices"],np.arange(len(base_rows))),"Simple-readout support differs")
    contrast = manifest["contrast"]
    gain = 40.*manifest["gain_multiplier"]/manifest["visual_scale95"]
    rates = (raw if contrast == 1. else contrast*raw+(1.-contrast)*raw.mean(axis=-1,keepdims=True))*gain
    ticks = np.rint(np.linspace(50.,1050.,31)/.1).astype(int)
    duration = np.diff(ticks)*.0001
    amounts = rates*duration[None,:,None]
    total = amounts.sum(axis=1)
    result = []
    for i in sorted(base_rows):
        row = base_rows[i]
        top = float(total[i].max())
        best = np.flatnonzero(total[i] == top)
        timeout,tie = top == 0.,top > 0. and len(best) > 1
        unique = not (tie or timeout)
        choice = int(best[0]) if unique else -1
        latency,gap = None,None
        if unique:
            accrual = np.cumsum(amounts[i,:,choice])
            j = int(np.searchsorted(accrual,top/2.,side="left"))
            prior = 0. if j == 0 else accrual[j-1]
            latency = (ticks[j]-ticks[0])*.0001+float((top/2.-prior)/rates[i,j,choice])
            gap = top-float(np.partition(total[i],-2)[-2])
        result.append(dict(task=row["task"],source_id=row["source_id"],label=row["label"],noise_level=row["noise_level"],
                           index=i,choice=choice,tie=tie,timeout=timeout,L_s=latency,gap_hz=gap))
    return result


def choice_only(target,matrix):
    h = target.matrix
    middle = (h+matrix)/2.
    idx = np.arange(len(h))
    label = np.array([g[1] for g in target.groups])
    return dict(choice_jsd=float(np.mean(np.sum(.5*(rel_entr(h,middle)+rel_entr(matrix,middle)),axis=1))/np.log(2)),
        accuracy_mae=float(np.mean(np.abs(h[idx,label]-matrix[idx,label]))),
        max_response_bias=float(np.max(np.abs((h-matrix).mean(axis=0)[:target.k]))),
        tie_fraction=float(matrix[:,target.k].mean()),timeout_fraction=float(matrix[:,target.k+1].mean()))


def no_image(target,training_target):
    by_noise = {}
    for level in sorted({g[0] for g in training_target.groups}):
        idx = [i for i,g in enumerate(training_target.groups) if g[0] == level]
        by_noise[level] = (training_target.matrix[idx].mean(0),
                           {k:float(v[idx].mean()) for k,v in training_target.means.items()})
    model = np.array([by_noise[g[0]][0] for g in target.groups])
    scores = choice_only(target,model)
    for name,key in (("DT","DT_mean_mae_s"),("RT","RT_mean_mae_s"),("C","C_mean_mae")):
        scores[key] = float(np.mean(np.abs(target.means[name]-[by_noise[g[0]][1][name] for g in target.groups])))
    return dict(status="computed",metrics=scores,response_matrix=model.tolist())


def joint(metrics,norms):
    if not all(metrics.get(k) is not None and np.isfinite(metrics[k]) for k in NORM_KEYS):
        return None
    scaled = {key:metrics[key]/norm for key,norm in ((k,norms[m]) for k,m in NORM_KEYS.items())}
    return float((.5*(scaled["choice_jsd"]+scaled["accuracy_mae"])+.5*(scaled["DT_mean_mae_s"]+scaled["RT_mean_mae_s"])
                  +scaled["C_mean_mae"])/3.)




def fitted_arm(target, rows, kind, spec, previous=None):
    native = make_native(rows,target.k)
    if previous is None:
        with reserve(WORK/"cpu_fit_slots",timeout=30),threadpool_limits(limits=1):
            fit = fit_staged(target,native,"parametric",deadline=time.monotonic()+WATCHDOG,max_nfev=spec["max_nfev"])
    else:
        fit = previous["fit"]
        require(fit["status"] == "converged","Protected observer did not converge")
    choice = choice_only(target,native.matrix)
    record = dict(status=fit["status"],choice_only=choice,response_matrix=native.matrix.tolist(),
                  observation_fit=fit, fit_scope=SCOPE, role=kind, native_paths=len(rows) if kind != "simple" else 0)
    if fit["status"] == "converged":
        means = fixed_score(target,native,fit)
        if previous is not None:
            require(all(abs(means[k]-previous["reference_metrics"][k]) <= 1e-10 for k in NORM_KEYS),
                    "Independent protected calibration replay differs")
        record["metrics"] = dict(choice,**{key:means[key] for key in ("DT_mean_mae_s","RT_mean_mae_s","C_mean_mae")})
        record["curves"] = means["curves"]
    return record


def subset_report(target,rows,sub_target,indices,arm):
    selected = [row for row in rows if row["index"] in indices]
    native = make_native(selected,target.k)
    result = dict(choice_only=choice_only(sub_target,native.matrix),stimuli=len(selected),fit_reused=True)
    fit = arm["observation_fit"]
    if fit["status"] == "converged":
        values = fixed_score(sub_target,native,fit)
        result["metrics"] = {key:values[key] for key in NORM_KEYS}
        result["curves"] = values["curves"]
    return result


def run(bank_path,bank_digest,registration,registration_digest,output):
    started = time.process_time()
    require(sha(bank_path) == bank_digest and sha(registration) == registration_digest,"Exact bank and score lock required")
    lock = read(registration)
    source = checked(lock["input_preparation"])
    expected = fields(source,lock["input_preparation"]["sha256"])
    require(lock["schema"] == SCHEMA and lock["status"] == "registered_before_native_outcomes_read"
            and all(lock[k] == v for k,v in expected.items()),"Prospective score contract differs")
    bank = read(bank_path)
    task = bank["task"]
    spec = lock["tasks"][task]
    require(bank["schema"] == BANK_SCHEMA and bank["status"] == "verified"
            and bank["input_preparation"] == lock["input_preparation"] and bank["plan"] == spec["plan"]
            and bank["input_review"] == spec["input_review"] and bank["original_held_pipeline_changed"] is False,
            "Verified exact native bank and same descriptive scope required")
    common = dict(schema="goal38_descriptive_native_score_v1",task=task,scope=SCOPE,bank=bind(bank_path),
        registration=bind(registration),prior_costs=[lock["fit_review"],lock["reference_review"]],source=bind(__file__),
        original_held_pipeline_changed=False,held_generalization_established=False,goal_complete=False)
    if not bank["readout_eligible"]:
        require(bank["native_data_paths"] == 0,"Ineligible nominal gate cannot score new native paths")
        result = dict(status="native_control_infeasible",new_observer_fits=0,descriptive_accepted=False)
    else:
        count = spec["images"]
        require(bank["native_data_paths"] == bank["paired_baseline_paths"] == count,"Complete exact R0 bank required")
        all_rows = read_rows(checked(lock["trials"]))
        require(len(all_rows) == 25200,"Original human corpus incomplete")
        human = [row for row in all_rows if row["task"] == task]
        k = int(task[0])
        norms = spec["norms"]
        target = make_target(human,k,norms=norms)
        candidate = endpoints(bank["candidate_endpoint"],task,set(range(count)))
        reference = endpoints(bank["protected_endpoint"],task,set(range(count)))
        require(reference == endpoints(spec["reference"],task,set(range(count))),"Protected paired reference differs")
        support = Counter((row["source_id"],row["noise_level"],row["true_label_vision"]) for row in human)
        require(len(human) == 20*count and len({row["subject_id"] for row in human}) == 20
                and len(support) == count and set(support.values()) == {20}
                and set(support) == {(r["source_id"],r["noise_level"],r["label"]) for r in reference.values()},
                "Original same-corpus alignment or multiplicity differs")
        for i,old in reference.items():
            row = candidate[i]
            require(row["paired_baseline_native_path"] == old["physical_native_path"]
                    and all(row[k] == old[k] for k in ("source_id","noise_level","label","slot","native_seed")),
                    "Native physical pairing differs")
        arms_rows = {"candidate":list(candidate.values()),"protected_R0":list(reference.values()),
                     "simple":simple_rows(spec,candidate)}
        arms = {}
        for key,rows in arms_rows.items():
            prior = read(checked(spec["reference_fit"])) if key == "protected_R0" else None
            try:
                arms[key] = fitted_arm(target,rows,key,spec,previous=prior)
            except (ValueError,RuntimeError,TimeoutError) as error:
                if key == "protected_R0":
                    raise
                native = make_native(rows,k)
                arms[key] = dict(status="invalid_preserved",error_type=type(error).__name__,error=str(error),
                                 choice_only=choice_only(target,native.matrix),observation_fit={"status":"invalid_preserved"})
            print(json.dumps(dict(task=task,arm=key,status=arms[key]["status"])),flush=True)
        arms["noise_only"] = no_image(target,target)
        for arm in arms.values():
            arm["joint_with_original_choice_accuracy_weights"] = joint(arm.get("metrics",{}),norms)
        new,old = arms["candidate"],arms["protected_R0"]
        guards = {key:new["choice_only"][key] <= old["choice_only"][key]+TOL for key in CHOICE_GUARDS}
        limits = {key:(new["metrics"][key] <= norms[norm] if "metrics" in new else None) for key,norm in NORM_KEYS.items()}
        primary = new["joint_with_original_choice_accuracy_weights"]
        gains = {key:(primary is not None and arm["joint_with_original_choice_accuracy_weights"] is not None
                      and primary < arm["joint_with_original_choice_accuracy_weights"]-TOL)
                 for key,arm in arms.items() if key != "candidate"}
        subset = set(spec["balanced_report_indices"])
        identities = {(reference[i]["source_id"],reference[i]["noise_level"],reference[i]["label"]) for i in subset}
        sub_target = make_target([row for row in human if (row["source_id"],row["noise_level"],row["true_label_vision"]) in identities],k,norms=norms)
        balanced = {key:subset_report(target,rows,sub_target,subset,arms[key]) for key,rows in arms_rows.items()}
        balanced["noise_only"] = no_image(sub_target,target)
        changed = sum(any(candidate[i][key] != reference[i][key] for key in ("choice","tie","timeout")) for i in candidate)
        result = dict(status="scored_descriptive" if primary is not None else "invalid_observer_preserved",
            original_observations=len(human),native_paths_per_arm=count,changed_choice_states=changed,arms=arms,
            margins=norms,candidate_within_original_margins=limits,protected_R0_nonworse_choice=guards,
            joint_better_than=gains,balanced_report_only=balanced,balanced_stimuli=len(subset),new_observer_fits=2,
            descriptive_accepted=all(limits.values()) and all(guards.values()) and all(gains.values()))
    output = new_path(output)
    with state_lock(output):
        require(not output.exists(),"Preserve first score")
        write_json(output,dict(common,actual_process_seconds=time.process_time()-started,**result))
    return bind(output)


def main():
    parser = ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action",required=True)
    reg = actions.add_parser("register")
    reg.add_argument("--inputs",type=Path,required=True)
    reg.add_argument("--inputs-sha256",required=True)
    reg.add_argument("--output",type=Path,required=True)
    score = actions.add_parser("run")
    for name in ("bank","registration","output"):
        score.add_argument("--"+name,type=Path,required=True)
    score.add_argument("--bank-sha256",required=True)
    score.add_argument("--registration-sha256",required=True)
    args = parser.parse_args()
    result = (register(args.inputs,args.inputs_sha256,args.output) if args.action == "register"
              else run(args.bank,args.bank_sha256,args.registration,args.registration_sha256,args.output))
    print(json.dumps(result))


if __name__ == "__main__":
    main()

