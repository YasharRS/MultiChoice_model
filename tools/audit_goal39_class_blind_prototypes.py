"""Test class prototypes with a single class-blind temperature on original ownTRAIN."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time
from types import SimpleNamespace

from tools import audit_goal39_image_choice_localization as probe
import numpy as np
from scipy.special import softmax

from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.score_goal38_descriptive_native import choice_only
from tools.validate_goal38_reporting_folds import checked, require


SCHEMA = "goal39_class_blind_prototype_choice_v1"
TEMPERATURE_BOUND = 25.
TEMPERATURE_L2 = 1e-4
BISECTION_STEPS = 36
REPRESENTATIONS = ("CLIP", "Conv3_RFF")


def register(output):
    old = probe.OUT/"class_blind_prototypes_registration_01.json"
    old_source = probe.OUT/"class_blind_prototypes_source_01.py"
    require(read(old)["source"]["sha256"] == bind(old_source)["sha256"],"Preserve the original pre-outcome lock and source")
    current = read(probe.ROOT/"research/GOAL39_EXECUTION_20261112.json")
    ref = current["references"]["frozen_clip_choice_01"]
    diagnostic = read(checked(ref))
    require(diagnostic["status"] == "ownTRAIN_clip_diagnostic_complete" and not diagnostic["held_outcomes_read"],
            "Exact outcome-blind feature archive required")
    lock = read(checked(diagnostic["registration"]))
    return save_new(output,dict(schema=SCHEMA,status="locked_before_prototype_scoring",
        source=bind(__file__),probe=bind(probe.__file__),prior=ref,semantic_registration=diagnostic["registration"],
        supersedes=bind(old),superseded_source=bind(old_source),
        repair="Keep class/noise means for the conditional image diagnostic. The original behavioral comparison uses the noise-only control without true class. No fit, diagnostic loss or shuffle changes.",
        adapters={task:spec["adapter"] for task,spec in lock["tasks"].items()},
        representations=list(REPRESENTATIONS),temperature_bound=TEMPERATURE_BOUND,temperature_l2=TEMPERATURE_L2,
        procedure="Learn one cosine centroid per class from only complementary inner source groups. "
                  "Subtract the complementary grand mean before unit normalization. Fit one nonnegative "
                  "temperature using complementary human full-choice multinomial cross-entropy with fixed "
                  "ridge. At inference every option score uses only image features and saved class centroids.",
        comparisons="Same source folds and 499 class/source-fold restricted whole-profile shuffles. "
                    "Primary conditional wrong-choice Brier, secondary difficulty Brier, Holm over both "
                    "endpoints and two tasks and two representations. Separate descriptive choice JSD/accuracy.",
        native_transfer="Only a robust Conv3 prototype is evidence for testing a protected shared connector. "
                        "A probability forecast has no native omissions, latencies, or confidence and cannot "
                        "be promoted as a native model.",held_outcomes_allowed=False,recorded_at=now()))


def normalize(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)


def scores(x, labels, train, valid):
    origin = x[train].mean(0)
    train_x,valid_x = (normalize(x[ids]-origin) for ids in (train,valid))
    centroids = np.stack([train_x[labels[train]==label].mean(0) for label in np.unique(labels)])
    require(np.all(np.linalg.norm(centroids,axis=1)>1e-12),"Degenerate class prototype")
    centres = normalize(centroids)
    return train_x@centres.T,valid_x@centres.T


def temperatures(similarity,target):
    observed = np.einsum("ik,nik->n",similarity,target)/len(similarity)
    low,high = np.zeros(len(target)),np.full(len(target),TEMPERATURE_BOUND)
    for _ in range(BISECTION_STEPS):
        midpoint = (low+high)/2.
        p = softmax(similarity[None,:,:]*midpoint[:,None,None],axis=2)
        expected = np.einsum("nik,ik->n",p,similarity)/len(similarity)
        below = expected-observed+TEMPERATURE_L2*midpoint < 0.
        low = np.where(below,midpoint,low)
        high = np.where(below,high,midpoint)
    return (low+high)/2.


def control(y,cells,train,valid):
    matrix = (cells[valid,None] == cells[None,train]).astype(float)
    require((matrix.sum(1)>0).all(),"Missing matched source cell")
    matrix /= matrix.sum(1,keepdims=True)
    return matrix@y[:,train]


def predict(x,y,labels,cells,inner):
    base,noise_only,result = (np.empty_like(y) for _ in range(3))
    observed_temperatures = []
    for fold in range(3):
        train,valid = np.flatnonzero(inner!=fold),np.flatnonzero(inner==fold)
        train_score,valid_score = scores(x,labels,train,valid)
        beta = temperatures(train_score,y[:,train])
        observed_temperatures.append(float(beta[0]))
        base[:,valid] = control(y,cells,train,valid)
        noise_only[:,valid] = control(y,cells%len(probe.LEVELS),train,valid)
        result[:,valid] = softmax(valid_score[None,:,:]*beta[:,None,None],axis=2)
    return base,noise_only,result,observed_temperatures


def cell_matrix(rows,cells):
    return np.stack([rows[cells==cell].mean(0) for cell in np.unique(cells)])


def choice_summary(y,cells,arms):
    target = SimpleNamespace(matrix=cell_matrix(y,cells),k=y.shape[1]-2,
                            groups=[(probe.LEVELS[int(c)%5],int(c)//5) for c in np.unique(cells)])
    return {name:choice_only(target,cell_matrix(p,cells)) for name,p in arms.items()}


def compare(x,y,labels,cells,inner,native):
    baseline,noise_only,prediction,betas = predict(x,y,labels,cells,inner)
    reference = probe.losses(baseline,y,labels)
    candidate = probe.losses(prediction,y,labels)
    result = {}
    for index,name in enumerate(probe.COMPONENTS):
        weight = reference[2] if index else np.ones_like(reference[2])
        denom = weight.sum(1)
        require((denom>0).all(),"Original wrong-choice support is missing")
        delta = reference[index]-candidate[index]
        gains = delta.sum(1)/denom
        fold_gains = []
        for fold in range(3):
            mask = inner==fold
            fold_gains.append(float(delta[0,mask].sum()/weight[0,mask].sum()))
        result[name] = dict(gain=float(gains[0]),control_Brier=float(reference[index][0].sum()/denom[0]),
            candidate_Brier=float(candidate[index][0].sum()/denom[0]),fold_gains=fold_gains,
            shuffle_tail_fraction=float((1+(gains[1:]>=gains[0]).sum())/len(gains)))
    pad = lambda a: np.pad(a,((0,0),(0,2)))
    result["descriptive_choice_metrics"] = choice_summary(pad(y[0]),cells,
        {"class_noise_diagnostic":pad(baseline[0]),"no_image_noise_only":pad(noise_only[0]),
         "prototype":pad(prediction[0]),"protected_native":native})
    result["temperatures"] = betas
    return result


def run(registration,digest,output):
    lock = read(registration)
    require(bind(registration)["sha256"]==digest and lock["schema"]==SCHEMA and lock["source"]==bind(__file__)
            and lock["status"]=="locked_before_prototype_scoring" and lock["probe"]==bind(probe.__file__),
            "Exact prospective lock required")
    previous = read(checked(lock["prior"]))
    require(previous["registration"]==lock["semantic_registration"],"Bound CLIP registration differs")
    start = process_time()
    results = {}
    with reserve(probe.WORK/"cpu_fit_slots",timeout=30):
        for task,(name,n) in probe.TASKS.items():
            module = probe.importlib.import_module(name)
            require(bind(module.__file__)==lock["adapters"][task],"Original archive adapter differs")
            data = module.load()
            stages,target,labels,cells,inner,blocks = probe.prepare(data,int(task[0]),n)
            manifest = read(checked(previous["tasks"][task]["feature_manifest"]))
            require(manifest["human_outcomes_read"] is False,"Frozen features cannot depend on outcomes")
            with np.load(checked(manifest["data"]),allow_pickle=False) as a:
                require(all(np.array_equal(a[key],data[src]) for key,src in
                    (("indices","ids"),("sources","sources"),("labels","labels"),("noise","noise"))),
                    "Original source IDs and encoded image order differ")
                clip = a["features"]
            shuffled = probe.permutations(blocks,n)
            y = target[shuffled]
            native = data["native"][:,:int(task[0])+2]
            require(np.allclose(native.sum(1),1.,atol=1e-12,rtol=0.),"Protected response counts differ")
            metrics = {rep:compare(x,y,labels,cells,inner,native) for rep,x in
                       zip(REPRESENTATIONS,(clip,stages["Conv3_RFF"]),strict=True)}
            for report in metrics.values():
                for key in probe.COMPONENTS:
                    require(abs(report[key]["control_Brier"]-
                        previous["tasks"][task]["metrics"][key]["baseline_loss"])<1e-12,"Original control did not reproduce")
            results[task] = dict(images=n,human_rows=20*n,metrics=metrics)
            print(task,"prototype diagnostic complete",flush=True)
    tests = sorted((r[key]["shuffle_tail_fraction"],task,rep,key) for task,t in results.items()
                   for rep,r in t["metrics"].items() for key in probe.COMPONENTS)
    corrected = 0.
    for index,(p,task,rep,key) in enumerate(tests):
        corrected = max(corrected,min(1.,p*(len(tests)-index)))
        row = results[task]["metrics"][rep][key]
        row["holm_p"] = corrected
        row["supported_positive_gain"] = bool(row["gain"]>0 and corrected<=.05)
    for task,row in results.items():
        r = row["metrics"]["Conv3_RFF"]
        alt = r["wrong_alternative"]
        choice = r["descriptive_choice_metrics"]
        row["supports_native_connector_qualification"] = (
            alt["supported_positive_gain"] and all(x>0 for x in alt["fold_gains"])
            and r["difficulty"]["gain"]>=0
            and all(choice["prototype"][name]<min(choice["no_image_noise_only"][name],choice["protected_native"][name])
                    for name in ("choice_jsd","accuracy_mae"))
            and choice["prototype"]["max_response_bias"]<=choice["protected_native"]["max_response_bias"])
    return save_new(output,dict(schema=SCHEMA,status="ownTRAIN_class_blind_prototype_complete",
        registration=bind(registration),tasks=results,held_outcomes_read=False,new_native_paths=0,
        model_promoted=False,process_seconds=process_time()-start,recorded_at=now()))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="action",required=True)
    lock=sub.add_parser("register")
    score=sub.add_parser("run")
    score.add_argument("--registration",type=Path,required=True)
    score.add_argument("--sha256",required=True)
    for cmd in (lock,score):
        cmd.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    print(register(args.output) if args.action=="register" else run(args.registration,args.sha256,args.output))
