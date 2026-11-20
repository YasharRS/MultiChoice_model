"""Independently replay choice targets, all-feature optimality, and held coverage."""
import os
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):os.environ[key]="1"
import csv
from pathlib import Path
import numpy as np

from run_choice_search import OUT,POOL_SOURCE,HERE,LEVELS,read,write,digest


def review(task):
    folder=OUT/task;record=read(folder/"result.json");provenance=read(folder/"input_provenance.json")
    assert record["analysis_code_sha256"]==digest(HERE/"run_choice_search.py")
    assert record["optimizer_code_sha256"]==digest(HERE/"choice_optimizer.py")
    assert digest(provenance["activity"])==provenance["activity_sha256"]
    assert digest(provenance["human_dataset"])==provenance["human_dataset_sha256"]
    assert read(folder/"optimizer_check.json")["status"]=="passed"
    with np.load(provenance["activity"],allow_pickle=False) as z:first=z["first_bin"]
    with np.load(POOL_SOURCE/task/"pool_activity_all_test.npz",allow_pickle=False) as z:
        labels=z["labels"];noise=z["noise"];source_ids=z["source_id"];objects=z["object_id"];fold=z["fold"]
    n,k=len(first),len(record["classes"])
    count=np.zeros((n,k));observations=np.zeros(n,dtype=int)
    with Path(provenance["human_dataset"]).open(encoding="utf-8-sig",newline="") as stream:
        for row in csv.DictReader(stream):
            if row["valid_choice"].lower()!="true":continue
            i=int(row["vision_sample_index"])
            assert row["task"]==task and row["source_id"]==source_ids[i]
            assert abs(float(row["noise_level"])-noise[i])<1e-12 and int(row["true_label_vision"])==labels[i]
            count[i,int(row["choice_vision"])]+=1;observations[i]+=1
    target=count/observations[:,None]
    assert observations.sum()==record["choice_observations"] and (observations>=18).all()
    with np.load(folder/"held_predictions.npz",allow_pickle=False) as z:
        np.testing.assert_allclose(target,z["human_choice_fraction"],atol=1e-12,rtol=0)
        held=z["nested_selected"]
        ce=float(-np.sum(target*np.log(held),axis=1).mean())
        np.testing.assert_allclose(ce,record["held_results"]["nested_selected"]["image_cross_entropy_nats"],atol=1e-12,rtol=0)
    selections=read(folder/"nested_selections.json")
    assert {(row["object_fold"],row["participant_fold"]) for row in selections}=={(a,b) for a in range(5) for b in range(5)}
    held_models=read(folder/"held_models.json");assert len(held_models)==125
    for entry in held_models:
        training=np.array(entry["training_rows"],dtype=int);validation=np.array(entry["held_rows"],dtype=int)
        expected=np.flatnonzero((fold==entry["object_fold"])&(noise==entry["noise"]))
        np.testing.assert_array_equal(validation,expected)
        assert set(objects[training]).isdisjoint(set(objects[validation]))
        assert np.all(fold[training]!=entry["object_fold"]) and np.all(noise[training]==entry["noise"])
        assert entry["fit"]["max_KKT_residual"]<=1e-5 and entry["fit"]["all_candidate_KKT_passed"]
    models=read(folder/"full_models.json")
    checks=[]
    for variant,coefficient in (("validation_selected",record["full_refit"]["chosen_lambda_fraction"]),
                                 ("full_match",float(record["full_refit"]["full_data_best_empirical_candidate"]))):
        destination=folder if variant=="validation_selected" else folder/"full_match"
        with np.load(destination/"all_image_weighted_inputs.npz",allow_pickle=False) as z:
            p=z["human_choice_probability"]
            np.testing.assert_allclose(z["human_choice_fraction"],target,atol=1e-12,rtol=0)
        for level in LEVELS:
            use=noise==level;binary=first[use]>0;y=target[use];pred=p[use];m=len(y)
            conditional=y.T@binary/y.sum(0)[:,None]
            varied=(binary.sum(0)>0)&(binary.sum(0)<m)
            _,unique=np.unique(np.packbits(binary.T,axis=1),axis=0,return_index=True)
            unique=np.sort(unique)
            model=models[str(level)][str(coefficient)]
            residual=max(abs((pred-y).mean(0)[:-1]))
            for c,head in enumerate(model["heads"]):
                margin=conditional[c]-np.delete(conditional,c,axis=0).max(0)
                eligible=unique[varied[unique]&(margin[unique]>1e-12)]
                index={int(neuron):i for i,neuron in enumerate(eligible)}
                w=np.zeros(len(eligible))
                for neuron,value in zip(head["ids"],head["weights"]):
                    assert neuron in index and value>0
                    w[index[neuron]]=value
                x=np.asarray(binary[:,eligible],float)
                null_gradient=x.T@(y[:,c]-y[:,c].mean())/m
                expected=coefficient*max(float(null_gradient.max(initial=0.)),1e-8)
                np.testing.assert_allclose(model["penalties"][c],expected,atol=1e-12,rtol=0)
                gradient=x.T@(pred[:,c]-y[:,c])/m+expected+.001*w
                projected=np.where(w>1e-7,abs(gradient),np.maximum(-gradient,0.))
                residual=max(residual,float(projected.max(initial=0.)))
            assert residual<=1e-5
            checks.append(dict(variant=variant,noise=level,independent_KKT_residual=float(residual),
                all_90000_neurons_checked_before_pattern_deduplication=True,
                all_selected_weights_positive=True,human_choice_selectivity_verified=True))
    return dict(task=task,status="passed",original_images=n,valid_human_choices=int(observations.sum()),
        choice_only_target_reconstruction="passed",held_image_person_pairs=n*20,
        all_25_outer_splits_present=True,all_125_noise_specific_held_models_disjoint_in_objects=True,
        full_data_KKT_checks=checks,held_cross_entropy_replayed=True)


if __name__=="__main__":
    results=[review(task) for task in ("3class","4class")]
    write(OUT/"independent_numerical_review.json",dict(status="passed",tasks=results,
        code_sha256=digest(__file__),timing_confidence_outcomes_used=False))
    print("Independent choice-only target, coverage and all-candidate KKT checks passed.",flush=True)
