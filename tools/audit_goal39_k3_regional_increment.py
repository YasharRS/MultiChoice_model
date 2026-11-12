"""Compare matched K3 RFF and additive RFF/region probes on original ownTRAIN."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time

from tools import audit_goal39_image_choice_localization as probe
from tools import audit_goal39_raw_regional_signal as regional
from tools import goal39_k3_archive as archive
import numpy as np
from scipy.linalg import solve

from bridge.frozen_case_data import load_case
from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


TASK = "3class"
SCHEMA = "goal39_k3_incremental_regional_choice_v1"


def register(output):
    state = read(probe.ROOT/"research/GOAL39_EXECUTION_20261112.json")
    references = state["references"]
    for reference in references.values():
        checked(reference)
    raw_report = read(checked(references["raw_regional_signal_01"]))
    raw_registration = read(checked(raw_report["registration"]))
    stage_report = read(checked(references["image_choice_localization_01"]))
    stage_registration = read(checked(stage_report["registration"]))
    require(stage_registration["adapters"][TASK] == bind(archive.__file__),
            "Original K3 adapter differs")
    return save_new(output, dict(schema=SCHEMA, status="locked_before_incremental_scores", source=bind(__file__),
        inputs=references, manifest=raw_registration["manifests"][TASK], adapter=bind(archive.__file__),
        probe=bind(probe.__file__), raw_features_source=bind(regional.__file__),
        arms=["class_noise", "RFF", "raw_regional", "equal_additive_RFF_and_raw_regional"],
        calculation="Use the existing three ownTRAIN source folds, same ridge penalty and three temporal summaries. "
                    "Average equally the two training-standardized, dimension-normalized linear kernels.",
        primary="Incremental error-weighted conditional wrong-alternative Brier gain over RFF.",
        safeguard="Record both endpoint scores, all three source-fold gains and class/noise cells. A positive gain "
                  "across the three folds with pooled difficulty nonworse supports an actual connector qualification.",
        shuffle="Refit both arms using 499 identical whole-source target shuffles. This is a reference for "
                "the joint image-response exchangeability null, not a test of conditional independence given RFF.",
        reused_cohort=True, held_outcomes_allowed=False, recorded_at=now()))


def normalized_kernels(x, train, valid, baseline, train_cells):
    train_center = x[train] - train_cells @ x[train]
    valid_center = x[valid] - baseline @ x[train]
    scale = np.sqrt(np.mean(train_center ** 2, axis=0))
    active = scale > 1e-12
    train_center = train_center[:, active] / scale[active]
    valid_center = valid_center[:, active] / scale[active]
    width = max(1, int(active.sum()))
    return train_center @ train_center.T / width, valid_center @ train_center.T / width


def matched_predictions(rff, raw, y, labels, cells, inner):
    names = ("class_noise", "RFF", "raw_regional", "equal_additive_RFF_and_raw_regional")
    output = {name: np.empty_like(y) for name in names}
    for train, valid, baseline, rff_operator in probe.prediction_operators(rff, labels, cells, inner):
        y_train = y[:, train]
        prior = baseline @ y_train
        output["class_noise"][:, valid] = prior
        output["RFF"][:, valid] = probe.probabilities(rff_operator @ y_train, prior)
        train_cells = (cells[train,None] == cells[None,train]).astype(float)
        train_cells /= train_cells.sum(1, keepdims=True)
        rff_kernel = normalized_kernels(rff, train, valid, baseline, train_cells)
        raw_kernel = normalized_kernels(raw, train, valid, baseline, train_cells)
        mixed_kernel = tuple((a+b)*.5 for a,b in zip(rff_kernel,raw_kernel,strict=True))
        for name,(gram,cross) in zip(names[2:],(raw_kernel,mixed_kernel),strict=True):
            gram = gram.copy()
            gram.flat[::len(train)+1] += probe.RIDGE
            transfer = solve(gram, cross.T, assume_a="pos").T
            operator = baseline + transfer - transfer @ train_cells
            output[name][:, valid] = probe.probabilities(operator @ y_train, prior)
    return output


def compare(rff, raw, y, labels, cells, inner):
    predictions = matched_predictions(rff,raw,y,labels,cells,inner)
    losses = {name:probe.losses(p,y,labels) for name,p in predictions.items()}
    reference = losses["RFF"]
    candidate = losses["equal_additive_RFF_and_raw_regional"]
    wrong = reference[2]
    result = {}
    for i,key in enumerate(probe.COMPONENTS):
        weights = np.ones_like(wrong) if i==0 else wrong
        denominator = weights.sum(1)
        require((denominator > 0.).all(), "Original wrong responses must remain present")
        delta = reference[i]-candidate[i]
        gains = delta.sum(1)/denominator
        scope = []
        for strata, groups in ((inner,"inner_fold"),(cells,"class_noise")):
            for group in np.unique(strata):
                mask = strata==group
                total = weights[0,mask].sum()
                scope.append(dict(scope=groups, group=int(group), images=int(mask.sum()),
                                  gain=float(delta[0,mask].sum()/total) if total else None))
        result[key] = dict(incremental_gain=float(gains[0]),
            shuffle_tail_fraction=float((1+np.count_nonzero(gains[1:]>=gains[0]))/len(gains)),
            shuffle_q95=float(np.quantile(gains[1:],.95)),
            observed_losses={name:float(row[i][0].sum()/denominator[0]) for name,row in losses.items()},
            scopes=scope)
    return result


def run(registration,digest,output):
    lock=read(registration)
    require(bind(registration)["sha256"]==digest and lock["source"]==bind(__file__)
            and lock["status"]=="locked_before_incremental_scores" and lock["schema"]==SCHEMA
            and lock["adapter"]==bind(archive.__file__) and lock["probe"]==bind(probe.__file__)
            and lock["raw_features_source"]==bind(regional.__file__), "Exact registered analysis required")
    for ref in lock["inputs"].values():
        checked(ref)
    start=process_time()
    with reserve(probe.WORK/"cpu_fit_slots", timeout=30):
        data=archive.load()
        features,target,labels,cells,inner,blocks=probe.prepare(data,3,420)
        raw=load_case(checked(lock["manifest"]),"trained","test_noisy","regional_sum")
        require(raw["provenance"]["checkpoint_sha256"]==regional.MANIFESTS[TASK][1],
                "Wrong visual checkpoint")
        for index,source,label,noise in zip(data["ids"],data["sources"],data["labels"],data["noise"],strict=True):
            row=raw["rows"][index]
            require((row["row_index"],row["source_id"],row["label"],row["noise_level"])==(index,source,label,noise),
                    "Raw regional archive is misaligned")
        x=regional.raw_epochs(raw["matrices"]["times"],data["ids"],data["lengths"])
        results=compare(features["Conv3_RFF"],x,target[probe.permutations(blocks,len(target))],labels,cells,inner)
    earlier=read(checked(lock["inputs"]["image_choice_localization_01"]))["tasks"][TASK]["stages"]["Conv3_RFF"]
    earlier_raw=read(checked(lock["inputs"]["raw_regional_signal_01"]))["tasks"][TASK]["outcomes"]
    for name, score in results.items():
        for a,b in ((score["observed_losses"]["RFF"],earlier[name]["probe_loss"]),
                    (score["observed_losses"]["raw_regional"],earlier_raw[name]["probe_loss"]),
                    (score["observed_losses"]["class_noise"],earlier[name]["baseline_loss"])):
            require(abs(a-b)<1e-12,"Existing matched diagnostic did not reproduce")
    primary=results["wrong_alternative"]
    folds=[r["gain"] for r in primary["scopes"] if r["scope"]=="inner_fold"]
    support=(primary["incremental_gain"]>0. and primary["shuffle_tail_fraction"]<=.05
             and all(x is not None and x>0. for x in folds)
             and results["difficulty"]["incremental_gain"]>=-1e-12)
    return save_new(output,dict(schema=SCHEMA,status="ownTRAIN_incremental_probe_complete",
        registration=bind(registration),task=TASK,images=420,human_rows=8400,metrics=results,
        supports_connector_qualification=support,held_outcomes_read=False,new_native_paths=0,
        process_seconds=process_time()-start,recorded_at=now()))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="action",required=True)
    lock=sub.add_parser("register")
    run_parser=sub.add_parser("run")
    run_parser.add_argument("--registration",type=Path,required=True)
    run_parser.add_argument("--sha256",required=True)
    for command in (lock,run_parser):
        command.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    print(register(args.output) if args.action=="register" else run(args.registration,args.sha256,args.output))
