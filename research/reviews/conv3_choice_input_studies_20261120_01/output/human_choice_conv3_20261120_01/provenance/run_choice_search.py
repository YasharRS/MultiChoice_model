"""Use all 540/720 image responses to refit human-choice selective Conv3 pools.

No DT, RT, confidence, or correctness outcomes enter training/model selection.
Final all-data refits and crossed held-object/participant performance are distinct.
"""
from argparse import ArgumentParser
import csv
from hashlib import file_digest,sha256
import json
import os
for variable in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[variable]="1"
from pathlib import Path
import time

import numpy as np
from scipy.special import rel_entr,softmax

from choice_optimizer import FRACTIONS,L2,KKT_TOL,candidates,fit,fit_path,predict,synthetic_check

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/"output/human_choice_conv3_20261120_01"
POOL_SOURCE=ROOT/"output/conv3_noise_specific_test_20261120_01"
ACTIVITY=ROOT/"work/joint_conv3_wang_20261114_v3"
LEVELS=(.68,.74,.80,.86,.92)


def read(path):return json.loads(Path(path).read_bytes())


def digest(path):
    with Path(path).open("rb") as stream:return file_digest(stream,"sha256").hexdigest()


def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    partial=path.with_suffix(path.suffix+".partial")
    partial.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2)+"\n",encoding="utf-8")
    partial.replace(path)


def csv_write(path,rows):
    keys=list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,keys);writer.writeheader();writer.writerows(rows)


def json_fit(model):
    return {key:([dict(ids=head["ids"].tolist(),weights=head["weights"].tolist()) for head in value]
                 if key=="heads" else value.tolist() if isinstance(value,np.ndarray) else value)
            for key,value in model.items()}


def cross_entropy(predicted,actual):
    return float(-np.sum(actual*np.log(np.maximum(predicted,1e-12)),axis=1).mean())


def jsd(p,q):
    middle=(p+q)/2
    return float((rel_entr(p,middle).sum()+rel_entr(q,middle).sum())/(2*np.log(2)))


def load(task):
    folder=POOL_SOURCE/task
    provenance=read(folder/"input_provenance.json")
    source=ACTIVITY/f"conv3_first_bin_{task}.npz"
    assert digest(source)==provenance["first_bin_cache_sha256"]
    with np.load(source,allow_pickle=False) as cache:
        first=cache["first_bin"]
        assert first.shape==({"3class":540,"4class":720}[task],90000) and first.dtype==np.uint8
        assert cache["checkpoint_sha256"].item()==provenance["checkpoint"]["checkpoint_sha256"]
        assert cache["activation_sha256"].item()==provenance["checkpoint"]["activation_sha256"]
    with np.load(folder/"pool_activity_all_test.npz",allow_pickle=False) as archive:
        labels=archive["labels"];noise=archive["noise"];objects=archive["object_id"]
        source_id=archive["source_id"];object_fold=archive["fold"];classes=archive["classes"].tolist()
    n,k=len(first),len(classes)
    manifest_path=ROOT/"output/behavioral_DT3_C1_20261118_01/dataset_manifest.json"
    manifest=read(manifest_path);spec=manifest["datasets"][task];human_path=Path(spec["path"])
    assert digest(human_path)==spec["sha256"]
    # Choice and identity fields only. Timing/confidence columns are not read.
    records=[];people=set()
    with human_path.open(encoding="utf-8-sig",newline="") as stream:
        for row in csv.DictReader(stream):
            if row["valid_choice"].lower()!="true":continue
            i=int(row["vision_sample_index"]);choice=int(row["choice_vision"])
            assert row["task"]==task and row["source_id"]==source_id[i]
            assert int(row["true_label_vision"])==labels[i] and abs(float(row["noise_level"])-noise[i])<1e-12
            assert 0<=choice<k
            records.append((i,row["subject_id"],choice));people.add(row["subject_id"])
    people=sorted(people);assert len(people)==20
    which={person:i for i,person in enumerate(people)}
    choice=np.full((n,20),-1,dtype=np.int8)
    for i,person,pick in records:
        who=which[person];assert choice[i,who]<0;choice[i,who]=pick
    valid=choice>=0
    assert valid.any(1).all() and valid.sum()==manifest["tasks"][task]["retained_rows"]
    panel=np.zeros((n,20,k))
    for c in range(k):panel[:,:,c]=choice==c
    person_fold=np.empty(20,dtype=int)
    ordered=sorted(range(20),key=lambda p:sha256(("human-choice-conv3-v1|"+people[p]).encode()).digest())
    for f,members in enumerate(np.array_split(ordered,5)):person_fold[members]=f
    target=mean_people(panel,valid,np.ones(20,bool))
    provenance=dict(activity=str(source),activity_sha256=digest(source),checkpoint=provenance["checkpoint"],
        activity_previous_proof=provenance,human_dataset=str(human_path),human_dataset_sha256=spec["sha256"],
        dataset_manifest=str(manifest_path),dataset_manifest_sha256=digest(manifest_path),
        human_fields_used=["valid_choice","vision_sample_index","task","source_id","true_label_vision","noise_level","subject_id","choice_vision"],
        target="Available-person choice proportions for each exact noisy image",timing_confidence_and_correctness_targets_used=False)
    return dict(task=task,first=first,binary=first>0,labels=labels,noise=noise,objects=objects,
        object_fold=object_fold,source_id=source_id,classes=classes,panel=panel,valid=valid,
        person_fold=person_fold,target=target,provenance=provenance,observations=len(records))


def mean_people(panel,valid,people):
    count=valid[:,people].sum(1)
    assert (count>0).all()
    return panel[:,people].sum(1)/count[:,None]


def metrics(probability,target,labels,noise,classes):
    k=len(classes);n=len(labels)
    assert probability.shape==target.shape and np.isfinite(probability).all() and (probability>=0).all()
    np.testing.assert_allclose(probability.sum(1),1.,atol=1e-10,rtol=0)
    ce=cross_entropy(probability,target)
    entropy=float(-np.sum(target*np.log(np.maximum(target,1e-12)),axis=1).mean())
    leader=probability.argmax(1)
    agreement=float(target[np.arange(n),leader].mean())
    cells=[]
    for level in LEVELS:
        for c,name in enumerate(classes):
            use=(noise==level)&(labels==c)
            p,h=probability[use].mean(0),target[use].mean(0)
            cells.append(dict(class_name=name,noise_percent=round(level*100),images=int(use.sum()),
                JSD_bits=jsd(p,h),human_accuracy=float(h[c]),predicted_correct_probability=float(p[c]),
                accuracy_error_pp=float(100*abs(p[c]-h[c])),
                hard_agreement_with_humans=float(target[use,leader[use]].mean()),
                cross_entropy_nats=cross_entropy(probability[use],target[use]),
                Brier=float(np.square(probability[use]-target[use]).sum(1).mean()),
                human_choice=h.tolist(),predicted_choice=p.tolist()))
    return dict(image_cross_entropy_nats=ce,image_human_entropy_nats=entropy,image_KL_nats=ce-entropy,
        image_probability_Brier=float(np.square(probability-target).sum(1).mean()),
        class_noise_mean_JSD_bits=float(np.mean([c["JSD_bits"] for c in cells])),
        class_noise_accuracy_MAE_pp=float(np.mean([c["accuracy_error_pp"] for c in cells])),
        hard_choice_agreement_with_humans=agreement,
        agreement_with_human_modal_option=float(np.mean(leader==target.argmax(1))),
        predicted_correct_probability=float(probability[np.arange(n),labels].mean()),
        human_accuracy=float(target[np.arange(n),labels].mean()),
        empirical_best_hard_agreement=float(target.max(1).mean()),cells=cells)


def train_noise_models(data,train,target,fraction=None):
    models={}
    for level in LEVELS:
        ids=np.flatnonzero(train&(data["noise"]==level))
        prep=candidates(data["binary"][ids],target[ids])
        models[level]=fit_path(prep) if fraction is None else {fraction:fit(prep,fraction)}
    return models


def predict_noise_models(data,models,ids,fraction):
    result=np.empty((len(ids),len(data["classes"])))
    for level in LEVELS:
        local=np.flatnonzero(data["noise"][ids]==level)
        result[local]=predict(models[level][fraction],data["binary"][ids[local]])[0]
    return result


def nested_fit(data,folder):
    n,k=data["target"].shape
    arms=["nested_selected","known_noise_prior"]+[f"lambda_{fraction:g}" for fraction in FRACTIONS]
    predicted={name:np.full((n,20,k),np.nan) for name in arms}
    selections=[];support_log=[]
    checkpoint=HERE/f"{data['task']}_nested_checkpoint.npz"
    checkpoint_meta=HERE/f"{data['task']}_nested_checkpoint.json"
    identity=dict(analysis_code_sha256=digest(__file__),optimizer_code_sha256=digest(HERE/"choice_optimizer.py"),
        activity_sha256=data["provenance"]["activity_sha256"],human_sha256=data["provenance"]["human_dataset_sha256"])
    if checkpoint.exists() and checkpoint_meta.exists():
        saved=read(checkpoint_meta)
        assert saved["identity"]==identity,"Checkpoint source identity changed; use a new run directory."
        selections=saved["selections"];support_log=saved["support_log"]
        with np.load(checkpoint,allow_pickle=False) as archive:
            assert int(archive["completed"])>=len(selections)
            predicted={name:archive[name] for name in arms}
    for outer_object in range(5):
        for outer_person in range(5):
            if outer_object*5+outer_person<len(selections):continue
            outer_train=data["object_fold"]!=outer_object
            outer_valid=~outer_train
            people_train=data["person_fold"]!=outer_person
            people_valid=~people_train
            inner_objects=[i for i in range(5) if i!=outer_object]
            inner_people=[i for i in range(5) if i!=outer_person]
            sums={fraction:0. for fraction in FRACTIONS};counts=0
            for inner in range(3):
                io=inner_objects[inner];ip=inner_people[(inner+outer_object)%4]
                train=outer_train&(data["object_fold"]!=io)
                valid=(data["object_fold"]==io)
                assert set(data["objects"][train]).isdisjoint(set(data["objects"][valid]))
                pt=people_train&(data["person_fold"]!=ip);pv=data["person_fold"]==ip
                y_train=mean_people(data["panel"],data["valid"],pt)
                y_valid=mean_people(data["panel"],data["valid"],pv)
                models=train_noise_models(data,train,y_train)
                ids=np.flatnonzero(valid)
                for fraction in FRACTIONS:
                    p=predict_noise_models(data,models,ids,fraction)
                    sums[fraction]+=len(ids)*cross_entropy(p,y_valid[ids])
                counts+=len(ids)
            scores={fraction:sums[fraction]/counts for fraction in FRACTIONS}
            chosen=min(FRACTIONS,key=lambda f:(round(scores[f],10),-f))
            target=mean_people(data["panel"],data["valid"],people_train)
            all_models=train_noise_models(data,outer_train,target)
            ids=np.flatnonzero(outer_valid)
            assert set(data["objects"][outer_train]).isdisjoint(set(data["objects"][outer_valid]))
            for fraction in FRACTIONS:
                p=predict_noise_models(data,all_models,ids,fraction)
                predicted[f"lambda_{fraction:g}"][np.ix_(outer_valid,people_valid)]=p[:,None,:]
                if fraction==chosen:predicted["nested_selected"][np.ix_(outer_valid,people_valid)]=p[:,None,:]
            for level in LEVELS:
                keep=(data["noise"]==level)&outer_valid
                prior=target[outer_train&(data["noise"]==level)].mean(0)
                predicted["known_noise_prior"][np.ix_(keep,people_valid)]=prior[None,None,:]
                support_log.append(dict(object_fold=outer_object,participant_fold=outer_person,noise=level,
                    training_rows=np.flatnonzero(outer_train&(data["noise"]==level)).tolist(),
                    held_rows=np.flatnonzero(keep).tolist(),fit=json_fit(all_models[level][chosen])))
            record=dict(object_fold=outer_object,participant_fold=outer_person,selected_lambda_fraction=chosen,
                inner_choice_cross_entropy_nats={str(key):value for key,value in scores.items()},
                training_images=int(outer_train.sum()),held_images=int(outer_valid.sum()),training_participants=int(people_train.sum()),held_participants=int(people_valid.sum()))
            selections.append(record)
            temporary=checkpoint.with_suffix(".npz.partial")
            with temporary.open("wb") as stream:np.savez_compressed(stream,completed=len(selections),**predicted)
            temporary.replace(checkpoint)
            write(checkpoint_meta,dict(identity=identity,selections=selections,support_log=support_log))
            serial={key:value for key,value in record.items() if key!="inner_choice_cross_entropy_nats"}
            progress=dict(task=data["task"],stage="nested_choice_only_search",completed=len(selections),total=25,last=serial)
            write(HERE/f"progress_{data['task']}.json",progress)
            write(folder/"nested_selection.partial.json",selections)
            print(json.dumps(progress),flush=True)
    assert all(np.isfinite(p).all() for p in predicted.values())
    pooled={name:np.sum(p*data["valid"][:,:,None],axis=1)/data["valid"].sum(1)[:,None] for name,p in predicted.items()}
    result={name:metrics(p,data["target"],data["labels"],data["noise"],data["classes"]) for name,p in pooled.items()}
    for name,p in predicted.items():
        result[name]["held_trial_cross_entropy_nats"]=float((-np.sum(data["panel"]*np.log(np.maximum(p,1e-12)),axis=2)[data["valid"]]).mean())
    write(folder/"nested_selections.json",selections)
    write(folder/"held_models.json",support_log)
    np.savez_compressed(HERE/f"{data['task']}_private_predictions.npz",panel=data["panel"],valid=data["valid"],**predicted)
    return result,selections,support_log,pooled


def coordinates(neuron):
    return dict(neuron_id_0=int(neuron),neuron_id_1=int(neuron)+1,channel_0=int(neuron)//225,
                row_0=int(neuron)%225//15,column_0=int(neuron)%15,
                channel_1=int(neuron)//225+1,row_1=int(neuron)%225//15+1,column_1=int(neuron)%15+1)


def full_refit(data,folder,selections,support_log):
    aggregate={fraction:np.mean([row["inner_choice_cross_entropy_nats"][str(fraction)] for row in selections]) for fraction in FRACTIONS}
    chosen=min(FRACTIONS,key=lambda f:(round(aggregate[f],10),-f))
    n,k=data["target"].shape
    models=train_noise_models(data,np.ones(n,bool),data["target"])
    probabilities={fraction:predict_noise_models(data,models,np.arange(n),fraction) for fraction in FRACTIONS}
    grid={str(fraction):metrics(p,data["target"],data["labels"],data["noise"],data["classes"]) for fraction,p in probabilities.items()}
    entries=[];neuron_rows=[];class_sets={name:[] for name in data["classes"]}
    weighted_first_events=np.zeros((n,30,k));raw_score=np.zeros((n,k))
    for level in LEVELS:
        ids=np.flatnonzero(data["noise"]==level);binary=data["binary"][ids]
        prep=candidates(binary,data["target"][ids]);model=models[level][chosen]
        visual_mean=np.stack([binary[data["labels"][ids]==c].mean(0) for c in range(k)])
        bias=model["bias"]-min(model["bias"])
        for c,name in enumerate(data["classes"]):
            head=model["heads"][c];selected=head["ids"];weight=head["weights"]
            class_sets[name].append(selected)
            input_fractions=prep["conditional_event_means"][:,selected]
            human_margin=input_fractions[c]-np.delete(input_fractions,c,axis=0).max(0)
            assert (human_margin>1e-12).all() and (weight>0).all()
            entry=dict(noise=level,class_name=name,class_id=c,neuron_count=len(selected),
                neuron_ids_0=selected.tolist(),weights=weight.tolist(),nonnegative_bias=float(bias[c]),
                chosen_lambda_fraction=chosen,head_penalty=float(model["penalties"][c]),
                optimizer_global_KKT_residual=model["max_KKT_residual"],
                every_selected_neuron_positive_human_choice_selectivity=True)
            entries.append(entry)
            for rank,(neuron,w,margin) in enumerate(zip(selected,weight,human_margin),1):
                conditional=prep["conditional_event_means"][:,neuron]
                visual_margin=float(visual_mean[c,neuron]-np.delete(visual_mean[:,neuron],c).max())
                frequency=np.mean([int(neuron) in log["fit"]["heads"][c]["ids"] for log in support_log if log["noise"]==level])
                neuron_rows.append(dict(task=data["task"],human_option=name,noise_percent=round(level*100),weight_rank=rank,
                    **coordinates(neuron),weight=float(w),human_choice_selectivity_margin=float(margin),
                    visual_class_selectivity_margin=visual_margin,visually_selective_to_same_class=visual_margin>0,
                    held_fit_selection_frequency=float(frequency),
                    **{f"event_probability_given_human_{label}":float(value) for label,value in zip(data["classes"],conditional)}))
            for b in range(1,31):
                weighted_first_events[ids,b-1,c]=(data["first"][np.ix_(ids,selected)]==b)@weight
            raw_score[ids,c]=bias[c]+weighted_first_events[ids,:,c].sum(1)
    np.testing.assert_allclose(softmax(raw_score,axis=1),probabilities[chosen],rtol=0,atol=1e-10)
    np.savez_compressed(folder/"all_image_weighted_inputs.npz",index=np.arange(n),classes=np.array(data["classes"]),
        labels=data["labels"],noise=data["noise"],source_id=data["source_id"],weighted_first_event_by_bin=weighted_first_events,
        nonnegative_final_input=raw_score,human_choice_probability=probabilities[chosen],
        human_choice_fraction=data["target"],
        units="Weighted first-event affinity and softmax choice probability; no Hz/current/time calibration.")
    unions=[];arrays={}
    for c,name in enumerate(data["classes"]):
        union=np.unique(np.concatenate(class_sets[name]))
        weights=np.zeros((5,len(union)));bias=[]
        for j,level in enumerate(LEVELS):
            entry=next(row for row in entries if row["class_name"]==name and row["noise"]==level)
            for neuron,value in zip(entry["neuron_ids_0"],entry["weights"]):weights[j,np.searchsorted(union,neuron)]=value
            bias.append(entry["nonnegative_bias"])
        arrays[f"{name}_neuron_ids_0"]=union;arrays[f"{name}_weights_by_noise"]=weights;arrays[f"{name}_bias_by_noise"]=np.array(bias)
        unions.append(dict(human_option=name,neuron_count=len(union),neuron_ids_0=union.tolist(),
            neurons=[dict(**coordinates(neuron),noise_levels=[row["noise"] for row in entries if row["class_name"]==name and int(neuron) in row["neuron_ids_0"]]) for neuron in union]))
    np.savez_compressed(folder/"choice_pool_weights.npz",classes=np.array(data["classes"]),levels=np.array(LEVELS),
        checkpoint_sha256=data["provenance"]["checkpoint"]["checkpoint_sha256"],
        activation_sha256=data["provenance"]["checkpoint"]["activation_sha256"],geometry=np.array([30,400,15,15]),**arrays)
    write(folder/"per_noise_pools.json",entries);write(folder/"class_unions.json",unions)
    csv_write(folder/"selected_neurons.csv",neuron_rows)
    write(folder/"full_models.json",{str(level):{str(fraction):json_fit(model) for fraction,model in groups.items()} for level,groups in models.items()})
    return dict(chosen_lambda_fraction=chosen,mean_inner_choice_cross_entropy_nats={str(f):v for f,v in aggregate.items()},
        chosen_full_data_metrics=grid[str(chosen)],all_full_data_candidates=grid,
        neuron_counts_by_noise={name:[row["neuron_count"] for row in entries if row["class_name"]==name] for name in data["classes"]},
        union_neuron_counts={row["human_option"]:row["neuron_count"] for row in unions},
        full_data_best_empirical_candidate=min(grid,key=lambda f:grid[f]["image_cross_entropy_nats"]),
        interpretation="All 540/720 images and all available human choices refit the released pools. Penalty selected by mean inner-validation choice loss; full-data fit is descriptive.")


def bootstrap(data,pooled):
    rng=np.random.default_rng(20301120+len(data["classes"]))
    units={unit:np.flatnonzero(data["objects"]==unit) for unit in np.unique(data["objects"])}
    strata=[[unit for unit in units if unit.split("/")[0]==name] for name in data["classes"]]
    actual=data["target"];proposed=pooled["nested_selected"];baseline=pooled["known_noise_prior"]
    loss=-np.sum(actual*np.log(np.maximum(proposed,1e-12)),axis=1)
    reference=-np.sum(actual*np.log(np.maximum(baseline,1e-12)),axis=1)
    draws=[]
    for _ in range(1000):
        ids=np.concatenate([units[str(obj)] for group in strata for obj in rng.choice(group,len(group),replace=True)])
        draws.append(float(np.mean(reference[ids]-loss[ids])))
    return dict(draws=1000,held_cross_entropy_improvement_over_noise_prior_95_percent=np.percentile(draws,[2.5,97.5]).tolist(),
        method="Paired physical-object bootstrap within class on saved crossed predictions; conditional on fitted models and cohort, no refitting.")


def protocol():
    return dict(schema="human_choice_supervised_conv3_pool_search_v1",date="2026-11-20",
        objective="Only human choices: minimize held soft-label multinomial cross entropy, including all valid wrong and uncommon choices.",
        all_images=dict(three_class=540,four_class=720),noise_levels=list(LEVELS),spatial_neurons_per_image=90000,
        features="Binary first-event presence over all 30 Conv3 ordered bins; no DT/RT/confidence features or targets.",
        human_selectivity="P(neuron event|human chose c) must exceed P(event|human chose every rival), estimated with fractional human choice counts on TRAIN images/people only.",
        candidates="Scan all 90000 spatial neurons; discard constant responses and exact TRAIN-pattern duplicates; retain deterministic lowest-ID representative.",
        model="Per-noise nonnegative weighted neuron pools plus class bias; softmax maps competing pool inputs to choice probabilities. Biases shifted by one common constant so exported inputs are nonnegative.",
        optimizer="Convex soft-label multinomial elastic net; exact analytic gradients; growing active set; all eligible features checked against KKT after optimization.",
        l2_penalty=L2,l1_fraction_grid=list(FRACTIONS),l1_scale="Each option's maximum positive null gradient, learned on TRAIN choices only",KKT_tolerance=KKT_TOL,
        full_refit="Refit all noise-specific pools on all available choices for all requested images. Choose regularization by mean inner-validation CE over outer splits; retain all tested full-data alternatives separately.",
        validation="5 original physical-object folds crossed with 5 participant groups: every image/participant receives held predictions. Three further object/participant splits per outer split choose regularization; reselect neurons in every inner and outer fit.",
        selection_tie_break="For equal inner cross entropy at 1e-10 resolution, use stronger regularization.",
        labels="True object classes are used only for fold stratification, metadata matching and evaluation; they are not choice targets or runtime inputs.",
        runtime="Input: first-event bins, pinned visual-model identity, and nominal noise. No human responses or true image labels at inference.",
        data_policy="Use current immutable DT3+C1 choice-valid rows; no new exclusions or DT/RT/confidence objective. Historical cleaning masks remain as previously approved.",
        interpretation="Choice-supervised pools and their probability readout; no claim of a global optimum over all unrestricted neuron combinations or native Wang behavior.",
        frozen_visual_history="The frozen SNN saw other views of these physical objects; validation holds objects from pool selection and human-choice fitting only.",
        pairing="Task/source/noise/index metadata exactly matched; exact random-noise pixel identity of historical human presentations remains unestablished.",
        no_SNN_training=True,new_Wang_simulations=0,protected_prior_results_unchanged=True)


def run(task):
    started=time.monotonic();folder=OUT/task;folder.mkdir(parents=True,exist_ok=True)
    write(folder/"protocol.json",protocol());write(folder/"optimizer_check.json",synthetic_check())
    data=load(task);write(folder/"input_provenance.json",data["provenance"])
    held,selections,models,pooled=nested_fit(data,folder)
    full=full_refit(data,folder,selections,models)
    uncertainty=bootstrap(data,pooled)
    np.savez_compressed(folder/"held_predictions.npz",index=np.arange(len(data["target"])),classes=np.array(data["classes"]),
        labels=data["labels"],noise=data["noise"],source_id=data["source_id"],object_fold=data["object_fold"],
        human_choice_fraction=data["target"],**pooled)
    result=dict(schema=protocol()["schema"],status="complete_verified",task=task,classes=data["classes"],images=len(data["target"]),
        participants=20,choice_observations=data["observations"],criterion="Human choice cross entropy only",full_refit=full,
        held_results=held,uncertainty=uncertainty,elapsed_s=time.monotonic()-started,
        analysis_code_sha256=digest(__file__),optimizer_code_sha256=digest(HERE/"choice_optimizer.py"))
    write(folder/"result.json",result)
    print(json.dumps(dict(task=task,status="complete_verified",elapsed_s=result["elapsed_s"],full=full["chosen_full_data_metrics"]["image_cross_entropy_nats"],
        held=held["nested_selected"]["image_cross_entropy_nats"],prior=held["known_noise_prior"]["image_cross_entropy_nats"],
        union_sizes=full["union_neuron_counts"])),flush=True)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__);parser.add_argument("--task",choices=("3class","4class"),required=True)
    run(parser.parse_args().task)
