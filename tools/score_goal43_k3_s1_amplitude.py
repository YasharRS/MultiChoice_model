"""Screen the fixed exact K3 S1 amplitude block using original ownTRAIN groups."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter, process_time

from tools import score_goal43_k3_potential_source0 as paired

import numpy as np

from tools.compare_goal38_sensory_reporting import save_new
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


prior = paired.original
SCHEMA = "goal43_K3_S1_amplitude_ownTRAIN_v1"
BANK_SCHEMA = "goal43_S1_amplitude_bank_v1"
CUE_AXIS = ["amplitude","count"]
FEATURE_WIDTH = 54
DESIGN = dict(
    scope="Protected t11, original source_0 ownTRAIN only: 420 exact presented JPEGs and original 8400 pooled choices.",
    contrasts="Matched raw Conv3 plus either S1 pre-latency amplitude or S1 first-event count on identical event positions. "
              "Both fixed blocks have 3 epochs × 2 polarities × 9 regions. Exact t11 delivered Hz, frozen raw Conv3 "
              "and original privileged class/noise baselines are retained.",
    grouped="Retain the original three complementary source folds, every source's five-noise profile, "
            "fixed ridge1 and 499 seed-zero whole-profile shuffles. Equal-width S1 blocks use the existing "
            "ownTRAIN-only centering/RMS and equally weighted normalized kernels.",
    protections="Reuse every original paired-score qualification guard, including easy 68/74%, pooled difficulty, "
                "all source groups and Cow92 wrong-option Brier and conditional Dog error. No guards are selected "
                "after looking at feature values or choices.",
    no_image="Also report the diagnostic noise-only response forecast, fit from the other source groups and all "
             "true classes at that noise. It uses no image or class feature and remains separate from the "
             "pre-existing stricter class/noise comparison.",
    inference="An eligible result only justifies a separately scoped spike-compatible causal connector assay. "
              "S1 amplitudes and predicted probabilities do not enter Wang. No held outcomes, raw human rows, "
              "new neural paths or model promotion.",
)


def plan():
    return dict(schema=SCHEMA,status="locked_before_bank_features_or_ownTRAIN_scoring",task=prior.TASK,context=prior.CONTEXT,
        design=DESIGN,inputs=prior.inputs(),sources=[bind(__file__),bind(paired.__file__),*prior.sources()],
        original_epochs=prior.EPOCHS,cue_axis=CUE_AXIS,feature_width=FEATURE_WIDTH,feature_manifest_schema=BANK_SCHEMA,
        ownTRAIN_images=prior.N,ownTRAIN_observations=prior.N*prior.PEOPLE,
        human_targets_opened=False,held_outcomes_allowed=False,new_native_paths=0)


def register(output):
    return save_new(paired.fresh(output),dict(**plan(),recorded_at=now()))


def read_bank(bank_ref,ids):
    bank = read(checked(bank_ref))
    require(bank["schema"] == BANK_SCHEMA and bank["status"] == "verified_target_free_S1_feature_bank"
            and bank["epochs"] == prior.EPOCHS and bank["cue_axis"] == CUE_AXIS
            and bank["ownTRAIN_targets_opened"] is False and bank["held_outcomes_opened"] is False,
            "Expected the independently verified target-free fixed S1 feature bank")
    checked(bank["registration"])
    task = bank["tasks"][prior.TASK]
    require(task["images"] == prior.N,"Original K3 ownTRAIN coverage required")
    with np.load(checked(task["data"]),allow_pickle=False) as data:
        require(set(data.files) == {"ids","cues"},"Unexpected S1 archive members")
        feature_ids,cues = data["ids"],data["cues"]
    require(feature_ids.dtype == np.int32 and feature_ids.shape == (prior.N,)
            and np.all(feature_ids[:-1] < feature_ids[1:]),"Invalid canonical S1 image order")
    np.testing.assert_array_equal(feature_ids,ids)
    require(cues.shape == (prior.N,2,FEATURE_WIDTH) and cues.dtype == np.float64
            and np.isfinite(cues).all() and np.all(cues >= 0.)
            and np.all((np.ptp(cues,axis=0) > 1e-12).any(axis=1)),
            "Both fixed S1 feature arms must be finite, nonnegative and nonconstant")
    return cues,bank["registration"]


def noise_only_prediction(target,noise,groups):
    prediction = np.empty_like(target)
    for group in np.unique(groups):
        for level in np.unique(noise):
            use = noise == level
            train = use & (groups != group)
            valid = use & (groups == group)
            require(train.any() and valid.any(),"Original no-image ownTRAIN group/noise support differs")
            prediction[valid] = target[train].mean(axis=0)
    np.testing.assert_allclose(prediction.sum(axis=1),1.,rtol=0.,atol=1e-12)
    return prediction


def no_image_score(target,labels,noise,groups):
    prediction = noise_only_prediction(target,noise,groups)
    difficulty,alternative,wrong = prior.probe.losses(prediction[None],target[None],labels)

    def summary(rows):
        mass = float(wrong[0,rows].sum())
        require(mass > 0.,"Original no-image diagnostic wrong-response support differs")
        return dict(difficulty=float(difficulty[0,rows].mean()),wrong_alternative=float(alternative[0,rows].sum()/mass),
                    images=int(rows.sum()),observed_wrong_mass=mass)

    cow,high,dog = prior.FOCAL
    focal = (labels == cow) & (noise == high)
    rival_mass = prediction[focal,1:].sum(1)
    rival_share = np.divide(prediction[focal,dog],rival_mass,out=np.full_like(rival_mass,.5),where=rival_mass > 1e-12)
    expected = float(np.average(rival_share,weights=wrong[0,focal]))
    human = float(target[focal,dog].sum()/wrong[0,focal].sum())
    return dict(pooled=summary(np.ones(len(labels),dtype=bool)),
        folds=[summary(groups == group) for group in range(3)],
        easy={str(level):summary(noise == level) for level in prior.EASY},
        focal=dict(**summary(focal),human_dog_conditional_share=human,predicted_dog_conditional_share=expected,
                   dog_absolute_error=abs(expected-human)))


def score(raw,cues,hz,targets,labels,noise,cells,groups):
    scores,primary,guards = paired.paired_scores(raw,cues,hz,targets,labels,noise,cells,groups)
    scores["raw_Conv3_plus_S1_amplitude"] = scores.pop("raw_Conv3_plus_early_voltage")
    scores["raw_Conv3_plus_S1_count"] = scores.pop("raw_Conv3_plus_matched_early_spikes")
    scores["no_image_noise_only"] = no_image_score(targets[0],labels,noise,groups)
    return scores,{k.replace("matched_spike","matched_count"):v for k,v in primary.items()},{
        k.replace("matched_spike","matched_count"):v for k,v in guards.items()}


def run(registration,digest,bank,bank_digest,output):
    cpu,wall = process_time(),perf_counter()
    output = paired.fresh(output)
    lock_ref = prior.fixed(registration,digest)
    lock = read(checked(lock_ref))
    require({k:v for k,v in lock.items() if k!="recorded_at"} == plan(),"Locked S1 K3 source or design differs")
    bank_ref = prior.fixed(bank,bank_digest)
    refs = lock["inputs"]
    with prior.reserve(prior.WORK/"cpu_fit_slots",timeout=60), prior.threadpool_limits(limits=1):
        samples,ids,folds = prior.scope_metadata(refs)
        labels,noise,cells,groups,shuffled = prior.group_rows(samples,ids)
        np.testing.assert_array_equal(np.bincount(cells),np.full(15,28))
        cues,feature_registration = read_bank(bank_ref,ids)
        hz,lengths = prior.baseline_features(refs["frozen_t11_rates"],samples,ids)
        raw,_ = prior.raw_conv3(refs["frozen_raw_Conv3"],samples,ids,lengths)
        pretarget = save_new(paired.fresh(output.with_name(output.stem+"_pretarget.json")),dict(
            schema=SCHEMA,status="sealed_before_ownTRAIN_targets",registration=lock_ref,bank=bank_ref,
            feature_registration=feature_registration,feature_hashes={k:prior.seal_array(v) for k,v in dict(
                cues=cues,raw_Conv3=raw,t11_Hz=hz,indices=ids,noise=noise,source_folds=groups,
                shuffled_profiles=shuffled).items()},human_targets_opened=False,held_outcomes_opened=False,recorded_at=now()))
        target = prior.own_train_targets(refs["sealed_ownTRAIN_counts"],ids,groups,folds)[shuffled]
        scores,primary,guards = score(raw,cues,hz,target,labels,noise,cells,groups)
    return save_new(output,dict(schema=SCHEMA,status="verified_grouped_ownTRAIN_S1_cue_screen",
        registration=lock_ref,pretarget=pretarget,bank=bank_ref,scores=scores,primary=primary,protections=guards,
        qualifies_separate_spike_compatible_connector_probe=all(guards.values()),
        ownTRAIN_images=prior.N,ownTRAIN_observations=prior.N*prior.PEOPLE,raw_subject_rows_opened=False,
        held_outcomes_opened=False,new_native_paths=0,model_promoted=False,human_fit_accepted=False,
        process_seconds=process_time()-cpu,wall_seconds=perf_counter()-wall,recorded_at=now()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action",required=True)
    create,execute = actions.add_parser("register"),actions.add_parser("run")
    for action in (create,execute):
        action.add_argument("--output",type=Path,required=True)
    for field in ("registration","bank"):
        execute.add_argument("--"+field,type=Path,required=True)
    for field in ("digest","bank-digest"):
        execute.add_argument("--"+field,required=True)
    arguments = vars(parser.parse_args())
    if arguments.pop("action") == "register":
        print(register(arguments["output"]))
    else:
        print(run(**arguments))
