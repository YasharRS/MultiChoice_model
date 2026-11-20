"""Export the lowest all-image choice-loss candidate, alongside the validated refit."""
import numpy as np
from run_choice_search import OUT,ACTIVITY,LEVELS,read,write,csv_write,coordinates,metrics
from apply_choice_pools import apply_choice_pools


def export(task):
    folder=OUT/task;result=read(folder/"result.json");provenance=read(folder/"input_provenance.json")
    destination=folder/"full_match";destination.mkdir(exist_ok=True)
    selected=result["full_refit"]["full_data_best_empirical_candidate"]
    models=read(folder/"full_models.json")
    with np.load(folder/"all_image_weighted_inputs.npz",allow_pickle=False) as z:
        classes=z["classes"].tolist();noise=z["noise"];labels=z["labels"]
        target=z["human_choice_fraction"];source_id=z["source_id"]
    with np.load(ACTIVITY/f"conv3_first_bin_{task}.npz",allow_pickle=False) as z:
        first=z["first_bin"];checkpoint=z["checkpoint_sha256"].item();activation=z["activation_sha256"].item()
    k=len(classes);entries=[];rows=[];arrays={};union_records=[]
    held=read(folder/"held_models.json")
    for c,name in enumerate(classes):
        union=np.unique(np.concatenate([np.asarray(models[str(level)][selected]["heads"][c]["ids"],int) for level in LEVELS]))
        coefficient=np.zeros((5,len(union)));bias=np.zeros(5)
        for ni,level in enumerate(LEVELS):
            model=models[str(level)][selected];head=model["heads"][c]
            for neuron,value in zip(head["ids"],head["weights"]):coefficient[ni,np.searchsorted(union,neuron)]=value
            bias[ni]=model["bias"][c]-min(model["bias"])
            use=noise==level;binary=first[use]>0
            conditional=target[use].T@binary/target[use].sum(0)[:,None]
            visual=np.stack([binary[labels[use]==other].mean(0) for other in range(k)])
            entries.append(dict(class_name=name,class_id=c,noise=level,neuron_count=len(head["ids"]),
                neuron_ids_0=head["ids"],weights=head["weights"],nonnegative_bias=float(bias[ni]),
                lambda_fraction=float(selected),optimizer_global_KKT_residual=model["max_KKT_residual"]))
            for rank,(neuron,value) in enumerate(zip(head["ids"],head["weights"]),1):
                human_margin=float(conditional[c,neuron]-np.delete(conditional[:,neuron],c).max())
                assert human_margin>1e-12
                rows.append(dict(task=task,human_option=name,noise_percent=round(100*level),weight_rank=rank,
                    **coordinates(neuron),weight=float(value),human_choice_selectivity_margin=human_margin,
                    visual_class_selectivity_margin=float(visual[c,neuron]-np.delete(visual[:,neuron],c).max()),
                    frequency_in_validation_selected_held_fits=float(np.mean([neuron in row["fit"]["heads"][c]["ids"] for row in held if row["noise"]==level])),
                    **{f"event_probability_given_human_{option}":float(conditional[index,neuron]) for index,option in enumerate(classes)}))
        arrays[f"{name}_neuron_ids_0"]=union;arrays[f"{name}_weights_by_noise"]=coefficient;arrays[f"{name}_bias_by_noise"]=bias
        union_records.append(dict(human_option=name,neuron_count=len(union),neuron_ids_0=union.tolist(),
            neurons=[dict(**coordinates(neuron),noise_levels=[entry["noise"] for entry in entries if entry["class_name"]==name and int(neuron) in entry["neuron_ids_0"]]) for neuron in union]))
    weights_path=destination/"choice_pool_weights.npz"
    np.savez_compressed(weights_path,classes=np.array(classes),levels=np.array(LEVELS),checkpoint_sha256=checkpoint,
        activation_sha256=activation,geometry=np.array([30,400,15,15]),**arrays)
    applied=apply_choice_pools(first,weights_path,noise,checkpoint_sha256=checkpoint,activation_sha256=activation)
    score=metrics(applied["human_choice_probability"],target,labels,noise,classes)
    for key in ("image_cross_entropy_nats","image_probability_Brier","class_noise_mean_JSD_bits","hard_choice_agreement_with_humans"):
        np.testing.assert_allclose(score[key],result["full_refit"]["all_full_data_candidates"][selected][key],atol=1e-10,rtol=0)
    np.savez_compressed(destination/"all_image_weighted_inputs.npz",index=np.arange(len(first)),labels=labels,
        source_id=source_id,human_choice_fraction=target,**applied)
    write(destination/"per_noise_pools.json",entries);write(destination/"class_unions.json",union_records)
    csv_write(destination/"selected_neurons.csv",rows)
    write(destination/"result.json",dict(status="complete_verified",task=task,lambda_fraction=float(selected),
        objective="Lowest all-image human-choice cross entropy among the predeclared tested regularization fractions.",
        interpretation="Best tested empirical match on all requested images; descriptive fit, with same-fraction held recipe scores reported separately. The validation-selected refit remains in the parent directory.",
        full_data_metrics=score,fixed_fraction_held_metrics=result["held_results"][f"lambda_{float(selected):g}"],
        union_neuron_counts={item["human_option"]:item["neuron_count"] for item in union_records},
        neuron_counts_by_noise={name:[row["neuron_count"] for row in entries if row["class_name"]==name] for name in classes}))
    write(folder/"model_index.json",dict(requested_all_image_best_tested_match=dict(weights="full_match/choice_pool_weights.npz",pools="full_match/per_noise_pools.json",neurons="full_match/selected_neurons.csv"),
        validation_selected_all_image_refit=dict(weights="choice_pool_weights.npz",pools="per_noise_pools.json",neurons="selected_neurons.csv"),
        identical_regularization=float(selected)==result["full_refit"]["chosen_lambda_fraction"]))
    return score
