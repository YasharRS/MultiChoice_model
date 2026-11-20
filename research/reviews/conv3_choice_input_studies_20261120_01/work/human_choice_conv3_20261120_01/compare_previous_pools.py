"""Control for choice-head learning by fitting the same positive head on old pools."""
from argparse import ArgumentParser
import os
for variable in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[variable]="1"
import numpy as np
from choice_optimizer import fit,fit_path
from run_choice_search import OUT,POOL_SOURCE,LEVELS,load,read,write,metrics,mean_people,json_fit


def restricted_candidates(binary,target,groups):
    """Old visual-selected supports, held fixed, with the same choice optimizer."""
    n,k=target.shape;prior=target.mean(0)
    ids=[];design=[];null=[]
    for c,neurons in enumerate(groups):
        neurons=np.sort(np.asarray(neurons,int))
        response=binary[:,neurons]
        varied=(response.sum(0)>0)&(response.sum(0)<n)
        neurons=neurons[varied];response=response[:,varied]
        _,unique=np.unique(np.packbits(response.T,axis=1),axis=0,return_index=True)
        neurons=neurons[np.sort(unique)]
        x=np.ascontiguousarray(binary[:,neurons],dtype=float)
        ids.append(neurons);design.append(x)
        null.append(max(float((x.T@(target[:,c]-prior[c])/n).max(initial=0.)),1e-8))
    return dict(ids=ids,design=design,target=target,prior=prior,null_gradient=np.array(null),
        all_spatial_neurons_scanned=sum(len(a) for a in ids),distinct_activity_patterns=sum(len(a) for a in ids))


def predict_models(data,models,mask,fraction):
    from choice_optimizer import predict
    ids=np.flatnonzero(mask);probability=np.empty((len(ids),len(data["classes"])))
    for level in LEVELS:
        local=np.flatnonzero(data["noise"][ids]==level)
        probability[local]=predict(models[level][fraction],data["binary"][ids[local]])[0]
    return probability


def run(task):
    folder=OUT/task;result=read(folder/"result.json");data=load(task)
    selections=read(folder/"nested_selections.json")
    old_held=read(POOL_SOURCE/task/"held_object_models.json")
    old_full=read(POOL_SOURCE/task/"per_noise_pools.json")
    n,k=data["target"].shape
    predicted=np.full((n,20,k),np.nan);records=[]
    for record in selections:
        of,pf=record["object_fold"],record["participant_fold"]
        train=data["object_fold"]!=of;held=~train
        pt=data["person_fold"]!=pf;pv=~pt
        target=mean_people(data["panel"],data["valid"],pt);fraction=record["selected_lambda_fraction"]
        models={}
        for level in LEVELS:
            groups=[next(row["neuron_ids_0"] for row in old_held if row["fold"]==of and row["noise"]==level and row["class_name"]==name) for name in data["classes"]]
            use=train&(data["noise"]==level)
            prepared=restricted_candidates(data["binary"][use],target[use],groups)
            models[level]={fraction:fit(prepared,fraction)}
        p=predict_models(data,models,held,fraction)
        predicted[np.ix_(held,pv)]=p[:,None,:]
        records.append(dict(object_fold=of,participant_fold=pf,fraction=fraction,
            model={str(level):json_fit(models[level][fraction]) for level in LEVELS}))
    assert np.isfinite(predicted).all()
    pooled=np.sum(predicted*data["valid"][:,:,None],axis=1)/data["valid"].sum(1)[:,None]
    held_metrics=metrics(pooled,data["target"],data["labels"],data["noise"],data["classes"])
    full_models={}
    for level in LEVELS:
        groups=[next(row["neuron_ids_0"] for row in old_full if row["noise"]==level and row["class_name"]==name) for name in data["classes"]]
        use=data["noise"]==level
        full_models[level]=fit_path(restricted_candidates(data["binary"][use],data["target"][use],groups))
    fraction=result["full_refit"]["chosen_lambda_fraction"]
    p=predict_models(data,full_models,np.ones(n,bool),fraction)
    full_metrics=metrics(p,data["target"],data["labels"],data["noise"],data["classes"])
    alternatives={str(f):metrics(predict_models(data,full_models,np.ones(n,bool),f),data["target"],data["labels"],data["noise"],data["classes"])
                  for f in next(iter(full_models.values()))}
    np.savez_compressed(folder/"previous_pool_matched_predictions.npz",held_probability=pooled,full_probability=p)
    write(folder/"previous_pool_matched_control.json",dict(status="complete_verified",task=task,
        method="Previous visually selective per-noise supports; same nonnegative multinomial head, same L2 and regularization-fraction selections as the new human-choice search.",
        validation="Outer old supports were previously selected on TRAIN objects only; human coefficients use TRAIN participants and objects only. Regularization fractions shared with new search, not separately optimized for the old control.",
        candidate_selectivity="Old visually selective supports retained; no new human-selectivity prefilter applied to this restricted control.",
        interpretation="Separates effects of changing the neuron set from merely learning human-choice weights, under the declared matched hyperparameter recipe.",
        held_metrics=held_metrics,full_metrics=full_metrics,all_full_candidate_metrics=alternatives,
        lowest_full_data_choice_loss_fraction=min(alternatives,key=lambda f:alternatives[f]["image_cross_entropy_nats"]),
        held_models=records,full_models={str(level):{str(f):json_fit(model) for f,model in models.items()} for level,models in full_models.items()}))
    print(task,"matched previous-pool control complete",held_metrics["image_cross_entropy_nats"],flush=True)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__);parser.add_argument("--task",choices=("3class","4class"),required=True)
    run(parser.parse_args().task)
