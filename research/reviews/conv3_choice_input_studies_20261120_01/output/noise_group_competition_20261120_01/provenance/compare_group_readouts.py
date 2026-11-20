"""Compare known-noise routing, concurrent noise groups, and zero-bias refits.

All scores are descriptive choice-only fits on the requested 540/720 images.
Previously approved outputs are read-only. No Wang/SNN simulation is performed.
"""
import os
for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):os.environ[name]="1"
import csv
from hashlib import file_digest
from pathlib import Path
import json
import sys
import time

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp,softmax

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
PREVIOUS=ROOT/"output/human_choice_conv3_20261120_01"
OUT=ROOT/"output/noise_group_competition_20261120_01"
sys.path.insert(0,str(ROOT/"work/human_choice_conv3_20261120_01"))
from run_choice_search import metrics

L2=.001
FRACTION=.05


def read(path):return json.loads(Path(path).read_bytes())


def digest(path):
    with Path(path).open("rb") as stream:return file_digest(stream,"sha256").hexdigest()


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2)+"\n",encoding="utf-8")


def csv_write(path,rows):
    fields=list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fields);writer.writeheader();writer.writerows(rows)


def fit_without_bias(binary,target,groups):
    n,k=target.shape
    x=[np.ascontiguousarray(binary[:,group],dtype=float) for group in groups]
    offsets=np.cumsum([0]+[len(group) for group in groups])
    null=[matrix.T@(target[:,c]-1/k)/n for c,matrix in enumerate(x)]
    penalty=np.array([FRACTION*max(float(g.max(initial=0.)),1e-8) for g in null])
    def objective(value):
        scores=np.column_stack([matrix@value[offsets[c]:offsets[c+1]] for c,matrix in enumerate(x)])
        difference=softmax(scores,axis=1)-target
        loss=float(np.mean(logsumexp(scores,axis=1)-(scores*target).sum(1)))
        gradient=np.empty_like(value)
        for c,matrix in enumerate(x):
            weights=value[offsets[c]:offsets[c+1]]
            loss+=penalty[c]*weights.sum()+.5*L2*(weights@weights)
            gradient[offsets[c]:offsets[c+1]]=matrix.T@difference[:,c]/n+penalty[c]+L2*weights
        return loss,gradient
    fitted=minimize(objective,np.zeros(int(offsets[-1])),jac=True,method="L-BFGS-B",
        bounds=[(0.,None)]*int(offsets[-1]),options=dict(ftol=1e-14,gtol=1e-8,maxiter=5000,maxls=50,maxcor=25))
    value=fitted.x.copy();value[value<1e-7]=0.
    loss,gradient=objective(value)
    projected=np.where(value>1e-7,abs(gradient),np.maximum(-gradient,0.))
    residual=float(projected.max(initial=0.))
    if residual>1e-5:raise RuntimeError(f"Zero-bias fit failed KKT check: {residual}")
    heads=[]
    for c,group in enumerate(groups):
        w=value[offsets[c]:offsets[c+1]];use=w>0
        heads.append(dict(ids=np.asarray(group)[use],weights=w[use]))
    scores=np.column_stack([binary[:,head["ids"]]@head["weights"] for head in heads])
    return dict(heads=heads,probability=softmax(scores,axis=1),scores=scores,
        KKT_residual=residual,optimizer_iterations=int(fitted.nit),objective=float(loss),penalties=penalty.tolist())


def check_gradient():
    rng=np.random.default_rng(20261120)
    binary=rng.integers(0,2,(60,12)).astype(bool)
    target=softmax(binary[:,:3]*1.3,axis=1)
    groups=[np.arange(0,5),np.arange(3,9),np.arange(7,12)]
    fit=fit_without_bias(binary,target,groups)
    assert fit["KKT_residual"]<=1e-5
    blank=np.zeros((2,12),bool)
    score=np.column_stack([blank[:,h["ids"]]@h["weights"] for h in fit["heads"]])
    np.testing.assert_allclose(softmax(score,axis=1),1/3,atol=1e-12,rtol=0)


def analyze(task):
    started=time.monotonic();folder=OUT/task;folder.mkdir(parents=True,exist_ok=True)
    source=PREVIOUS/task/"full_match"
    provenance=read(PREVIOUS/task/"input_provenance.json")
    assert digest(provenance["activity"])==provenance["activity_sha256"]
    with np.load(provenance["activity"],allow_pickle=False) as z:
        first=z["first_bin"];checkpoint=z["checkpoint_sha256"].item();activation=z["activation_sha256"].item()
    binary=first>0
    with np.load(source/"all_image_weighted_inputs.npz",allow_pickle=False) as z:
        classes=z["classes"].tolist();noise=z["noise"];target=z["human_choice_fraction"];labels=z["labels"]
        original=z["human_choice_probability"];source_id=z["source_id"]
    with np.load(source/"choice_pool_weights.npz",allow_pickle=False) as z:
        levels=z["levels"];groups=[z[f"{name}_neuron_ids_0"] for name in classes]
        weights=[z[f"{name}_weights_by_noise"] for name in classes]
        biases=np.stack([z[f"{name}_bias_by_noise"] for name in classes],axis=1)
    n,k=target.shape
    neural=np.stack([np.column_stack([binary[:,group]@weights[c][li] for c,group in enumerate(groups)]) for li in range(5)])
    scores=neural+biases[:,None,:]
    nominal=np.searchsorted(levels,noise)
    gated=softmax(scores[nominal,np.arange(n)],axis=1)
    np.testing.assert_allclose(gated,original,atol=1e-10,rtol=0)
    probability_by_expert=softmax(scores,axis=2)
    maximum=probability_by_expert.max(0);maximum/=maximum.sum(1,keepdims=True)
    arms=dict(current_gated_with_bias=gated,
        current_gated_drop_bias_no_refit=softmax(neural[nominal,np.arange(n)],axis=1),
        all_groups_mean_input_with_bias=softmax(scores.mean(0),axis=1),
        all_groups_mean_input_without_bias=softmax(neural.mean(0),axis=1),
        all_groups_uniform_probability_mixture=probability_by_expert.mean(0),
        all_groups_max_probability_competition=maximum)
    joint=fit_without_bias(binary,target,groups)
    arms["all_groups_joint_refit_without_bias"]=joint["probability"]
    routed_zero=np.zeros_like(target);routed_records=[]
    for li,level in enumerate(levels):
        use=noise==level
        selected=[group[weights[c][li]>0] for c,group in enumerate(groups)]
        fitted=fit_without_bias(binary[use],target[use],selected)
        routed_zero[use]=fitted["probability"]
        routed_records.append(dict(noise=float(level),KKT_residual=fitted["KKT_residual"],
            heads=[dict(ids=h["ids"].tolist(),weights=h["weights"].tolist()) for h in fitted["heads"]]))
    arms["gated_joint_refit_without_bias"]=routed_zero
    results={}
    for name,p in arms.items():
        score=metrics(p,target,labels,noise,classes)
        score["choice_probability_Pearson_r"]=float(np.corrcoef(p.ravel(),target.ravel())[0,1])
        residual_p=p.copy();residual_y=target.copy()
        for level in levels:
            for c in range(k):
                use=(noise==level)&(labels==c)
                residual_p[use]-=p[use].mean(0);residual_y[use]-=target[use].mean(0)
        score["within_class_noise_choice_probability_r"]=float(np.corrcoef(residual_p.ravel(),residual_y.ravel())[0,1])
        results[name]=score
    bias_rows=[]
    for li,level in enumerate(levels):
        blank=softmax(biases[li])
        for c,name in enumerate(classes):
            bias_rows.append(dict(task=task,noise_percent=round(100*level),option=name,
                exported_bias=float(biases[li,c]),choice_probability_with_no_neuron_events=float(blank[c])))
    csv_write(folder/"original_learned_biases.csv",bias_rows)
    pooled_weights={"classes":np.array(classes),"checkpoint_sha256":np.array(checkpoint),
        "activation_sha256":np.array(activation),"geometry":np.array([30,400,15,15]),
        "bias_is_zero":np.array(True),"nominal_noise_required":np.array(False)}
    heads=[]
    weighted_events=np.zeros((n,30,k))
    for c,(name,head) in enumerate(zip(classes,joint["heads"])):
        pooled_weights[f"{name}_neuron_ids_0"]=head["ids"]
        pooled_weights[f"{name}_weights"]=head["weights"]
        heads.append(dict(option=name,neuron_count=len(head["ids"]),neuron_ids_0=head["ids"].tolist(),weights=head["weights"].tolist()))
        for b in range(1,31):weighted_events[:,b-1,c]=(first[:,head["ids"]]==b)@head["weights"]
    np.testing.assert_allclose(weighted_events.sum(1),joint["scores"],atol=1e-10,rtol=0)
    np.testing.assert_allclose(softmax(np.zeros((2,k)),axis=1),1/k,atol=1e-12,rtol=0)
    np.savez_compressed(folder/"pooled_zero_bias_weights.npz",**pooled_weights)
    np.savez_compressed(folder/"all_image_comparison.npz",classes=np.array(classes),noise=noise,labels=labels,
        source_id=source_id,human_choice_fraction=target,**arms)
    np.savez_compressed(folder/"pooled_zero_bias_input.npz",weighted_first_event_by_bin=weighted_events,
        nonnegative_final_input=joint["scores"],human_choice_probability=joint["probability"],
        zero_input_probability=np.full(k,1/k),units="Dimensionless event affinity; no native Wang current or simulation.")
    write(folder/"pooled_zero_bias_pools.json",heads)
    write(folder/"gated_zero_bias_refit.json",routed_records)
    report=dict(status="complete_verified",task=task,images=n,classes=classes,
        source_weights=str(source/"choice_pool_weights.npz"),source_weights_sha256=digest(source/"choice_pool_weights.npz"),
        source_activity=provenance["activity"],source_activity_sha256=provenance["activity_sha256"],
        target_source=str(source/"all_image_weighted_inputs.npz"),target_source_sha256=digest(source/"all_image_weighted_inputs.npz"),
        metrics=results,pooled_refit=dict(bias=0,requires_nominal_noise=False,heads=heads,
            KKT_residual=joint["KKT_residual"],fraction=FRACTION,l2=L2,
            candidates="Union of previously selected per-noise neurons for each option; no new full-layer reselection."),
        scopes="Full-data descriptive choice-only comparison using every requested image. No validation requirement, no DT/RT/confidence target, no SNN/Wang run.",
        bias_origin="Added by the earlier statistical readout: initialized from choice priors and jointly optimized with weights; not extracted from conv3 or original Wang. Export adds a common score shift for nonnegative storage.",
        aggregation="Frozen all-group mean inputs average the five expert scores. Probability-mixture and maximum comparisons are reported separately. A physical neuron in several old groups contributes according to the declared combined weights; shared refits contain each physical ID once per option.",
        blank_check="Shared zero-bias model gives zero pool inputs and uniform choices for all-zero Conv3 events.",
        prior_files_unchanged=True,elapsed_s=time.monotonic()-started,code_sha256=digest(__file__))
    write(folder/"report.json",report)
    print(json.dumps(dict(task=task,status="complete_verified",elapsed_s=report["elapsed_s"],
        comparison={name:dict(agreement=m["hard_choice_agreement_with_humans"],Brier=m["image_probability_Brier"],r=m["choice_probability_Pearson_r"]) for name,m in results.items()})),flush=True)
    return report


def main():
    OUT.mkdir(exist_ok=True);check_gradient()
    reports={task:analyze(task) for task in ("3class","4class")}
    table=[]
    for task,report in reports.items():
        for mode,score in report["metrics"].items():
            table.append(dict(task=task,mode=mode,choice_agreement_percent=100*score["hard_choice_agreement_with_humans"],
                choice_probability_Pearson_r=score["choice_probability_Pearson_r"],
                within_class_noise_choice_probability_r=score["within_class_noise_choice_probability_r"],
                choice_Brier=score["image_probability_Brier"],choice_cross_entropy_nats=score["image_cross_entropy_nats"],
                mean_class_noise_JSD_bits=score["class_noise_mean_JSD_bits"]))
    csv_write(OUT/"comparison.csv",table)
    write(OUT/"analysis_receipt.json",dict(status="complete_verified",tasks={task:dict(images=report["images"],
        new_bias=0,pooled_model_needs_noise=False,KKT_residual=report["pooled_refit"]["KKT_residual"]) for task,report in reports.items()},
        prior_files_unchanged=True,only_human_choices_used=True,code_sha256=digest(__file__)))


if __name__=="__main__":main()
