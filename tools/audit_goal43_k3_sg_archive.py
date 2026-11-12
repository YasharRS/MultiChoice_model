"""Compare the existing visual-TRAIN SG Conv3 archive with protected K3 ownTRAIN controls."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter, process_time

# Import the original scorer before NumPy so the numerical thread limit is set.
from tools import audit_goal42_k3_conv2_increment as original

import numpy as np
from scipy import sparse
from threadpoolctl import threadpool_limits

from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


WORK = original.WORK
OUT = WORK / "pooled_human_fit_20261112_v43"
ARCHIVE = WORK / "kaggle_parallel_vision/20261031t201300z-paired-learning-cache-v1/verified_01/comparison.json"
TRAINING = WORK / "kaggle_parallel_vision/20261031t201300z-sg-stdp-3c-v1/learning_review_01/comparison.json"
PIXELS = WORK / "pooled_human_fit_20261112_v39/k3_presented_images_01/manifest.json"
PREVIOUS = original.OUT / "k3_conv2_increment_01.json"
SG = "sg"
CONTROLS = ("raw_Conv3", "t11_sensory_Hz", "class_noise")
CHECKPOINT = "e58ba44ca1b2ee3c1392416b7c32b42b74f9bc89118a813cb487d1d80d56d584"
SCHEMA = "goal43_K3_exact_archived_SG_ownTRAIN_rival_diagnostic_v1"
DESIGN = dict(
    scope="420 exact original source_0 ownTRAIN stimuli, 84 sources, 8,400 aggregate responses, no outer held outcomes.",
    candidate="Only archived e58ba44c SG, fixed 3x3 regional Conv3 first-event counts in the original three cumulative duration-weighted epochs.",
    controls="Protected trained raw Conv3, protected exact t11 delivered Hz, and original inner-TRAIN class/noise. The t11 head used source_0 behavior and is a descriptive control, outside the primary shuffle contrast.",
    regression="Same dimension-normalized fixed ridge1, inner-TRAIN-only centering/RMS and three original inner source groups. Freeze features and groups before ownTRAIN targets.",
    primary="One paired conditional wrong-alternative Brier gain, SG versus protected raw Conv3. Same 499 seed-zero shuffles of complete five-noise source profiles within class and inner group. Tail at most .05.",
    guards="Strict rival gains pooled and in all three groups, pooled difficulty nonworse, both easy-noise endpoints nonworse, and Cow92 wrong-alternative Brier and Dog conditional absolute error improve, each against all three controls.",
    interpretation="Archived visual representation comparison. SG uses a different checkpoint and training history. It does not isolate a learning-rule effect, fit a connector or Wang, establish a biological equivalence, or authorize promotion.",
)


def fresh(path):
    path = Path(path).resolve()
    require(path.parent == OUT.resolve() and not path.exists(), "Use a fresh Goal43 report")
    return path


def lock_payload():
    refs = original.inputs()
    cache = original.fixed(ARCHIVE, "45eb41b3bee7a1d0540d78f01287eaafff3634228ed5ad927bf14ec774eef0ed")
    train = original.fixed(TRAINING, "d021520e3cbba6920623dab567b3844bfda24bfd18808703b7a42fec3023c21f")
    pixels = original.fixed(PIXELS, "caeedc99b5378e8d398840e38d6479074eed69355f55f3d28692aef4d27f5100")
    previous = original.fixed(PREVIOUS, "f58e1c6fa9c4bc6d8a730850fdc064a086f32008ab63600317ee502ce6f9a8a6")
    data, learning, prior = (read(checked(ref)) for ref in (cache, train, previous))
    sg = data["cases"][SG]
    arm = learning["arms"][SG]
    weight = original.fixed(Path(arm["checkpoint_path"]), CHECKPOINT)
    metadata = original.fixed(Path(arm["metadata_path"]), sg["checkpoint_metadata_sha256"])
    require(data["status"] == "verified" and data["version"] == 1 and data["task"] == original.TASK
            and data["every_case_saw_identical_pixels"] and data["source_split_disjoint"]
            and data["all_original_TEST_pixels_and_features_match"] and not data["human_data_used"]
            and sg["checkpoint_sha256"] == arm["checkpoint_sha256"] == CHECKPOINT
            and sg["parameter_sha256"] == arm["parameter_sha256"] and sg["profile"] == "gray_background"
            and sg["model_settings"] == dict(conv1_t=5., conv2_t=5., conv3_t=10.)
            and learning["status"] == "verified_artifacts_and_physical_inference" and arm["trained"] and arm["epoch"] == 1
            and learning["frozen_Conv1_2"] and learning["thresholds_unchanged"]
            and not learning["raw_human_data_used"] and not learning["test_nomination"]
            and prior["status"] == "diagnostic_complete" and not prior["held_outcomes_opened"],
            "Exact visual-TRAIN SG archive and original comparator proofs required")
    feature_freeze = prior["feature_freeze"]
    checked(feature_freeze)
    return dict(schema=SCHEMA, status="locked_before_ownTRAIN_targets", design=DESIGN, inputs=refs,
                archive=cache, training=train, checkpoint=weight, checkpoint_metadata=metadata,
                presented_JPEGs=pixels, previous_comparator=previous, previous_feature_freeze=feature_freeze,
                sources=[bind(__file__), *original.sources()], epochs=original.EPOCHS,
                ridge=original.probe.RIDGE, permutations=original.probe.PERMUTATIONS, seed=original.probe.SEED,
                held_outcomes_allowed=False, raw_subject_rows_allowed=False, new_native_paths=0)


def archived_sg(ref, pixel_ref, samples, protected, ids, lengths):
    cache, pixels = read(checked(ref)), read(checked(pixel_ref))
    source = cache["splits"]["test_noisy"]
    sample_ref = dict(path=source["samples_path"], sha256=source["samples_sha256"])
    saved = read(checked(sample_ref))
    matches = {row["index"]:row for row in pixels["rows"]}
    positions = {int(index):i for i,index in enumerate(ids)}
    require(len(saved) == len(protected) == source["n"] == 540 and set(matches) == set(positions),
            "Original JPEG coverage differs")
    result = np.empty((len(ids), 3*400*9), dtype=np.float64)
    seen, receipts = set(), []
    for chunk in cache["chunks"]:
        rows_ref = dict(path=chunk["rows_path"], sha256=chunk["rows_sha256"])
        rows = read(checked(rows_ref))
        selected = [(offset, row["row_index"]) for offset,row in enumerate(rows)
                    if row["split"] == "test_noisy" and row["row_index"] in positions]
        if not selected:
            continue
        for offset,index in selected:
            row = rows[offset]
            require(index not in seen and all(row[k] == saved[index][k] == protected[index][k] == samples[index][k]
                                              == matches[index][k] for k in original.FIELDS)
                    and row["input"] == saved[index]["input"] == protected[index]["input"]
                    and row["input"]["kind"] == "original_TEST_file"
                    and row["input"]["image_sha256"] == matches[index]["sha256"], "SG original JPEG identity differs")
            seen.add(index)
        artifact = dict(path=chunk["array_path"], sha256=chunk["sha256"])
        offsets, indices = zip(*selected, strict=True)
        with np.load(checked(artifact), allow_pickle=False) as z:
            raw = z["sg__regional_sum"]
            require(raw.dtype == np.uint8 and raw.shape == (len(rows), 30, 400, 3, 3),
                    "Unexpected archived SG regional Conv3 geometry")
            selected_counts = raw[list(offsets)]
        require(np.all(selected_counts.sum(axis=1, dtype=np.uint16) <= 25), "Repeated or invalid first-event counts")
        sparse_counts = sparse.csr_matrix(selected_counts.reshape(-1, 400*9), dtype=np.float64)
        result[[positions[i] for i in indices]] = original.regional.raw_epochs(sparse_counts, np.arange(len(indices)), lengths)
        receipts.append(dict(rows=rows_ref, artifact=artifact, images=len(indices)))
    require(seen == set(positions) and np.isfinite(result).all(), "Incomplete frozen SG ownTRAIN scope")
    return result, dict(samples=sample_ref, chunks=receipts, exact_JPEG_matches=len(seen))


def crossfit(features, target, labels, cells, inner):
    predictions = {name:np.empty_like(target) for name in (SG,*CONTROLS)}
    for arm, block in features.items():
        for train, valid, baseline, operator in original.probe.prediction_operators(block, labels, cells, inner):
            class_noise = baseline @ target[:, train]
            predictions["class_noise"][:, valid] = class_noise
            predictions[arm][:, valid] = original.probe.probabilities(operator @ target[:, train], class_noise)
    return predictions


def guards(scores, tail):
    candidate = scores[SG]
    controls = [scores[arm] for arm in CONTROLS]
    return dict(
        paired_shuffle_tail_at_most_05=tail <= .05,
        pooled_and_all_folds_rivals_improve=all(
            candidate["pooled"]["wrong_alternative"] < c["pooled"]["wrong_alternative"]
            and all(a["wrong_alternative"] < b["wrong_alternative"] for a,b in zip(candidate["folds"],c["folds"],strict=True))
            for c in controls),
        pooled_difficulty_nonworse=all(candidate["pooled"]["difficulty"] <= c["pooled"]["difficulty"]+original.TOLERANCE
                                       for c in controls),
        easy_difficulty_and_rivals_nonworse=all(candidate["easy"][noise][metric] <= c["easy"][noise][metric]+original.TOLERANCE
            for c in controls for noise in candidate["easy"] for metric in original.probe.COMPONENTS),
        cow92_rival_brier_and_dog_error_improve=all(candidate["focal"][metric] < c["focal"][metric]
            for c in controls for metric in ("wrong_alternative", "dog_absolute_error")),
    )


def evaluate(predictions, target, labels, noise, cells, inner):
    observed = target[0]
    masks = {"pooled":np.ones(len(labels),dtype=bool), "focal":(labels == 0)&(noise == .92)}
    losses = {k:original.probe.losses(p,target,labels) for k,p in predictions.items()}
    wrong = losses[SG][2]
    require(np.all(wrong.sum(axis=1)>0.), "Conditional wrong-response support absent")
    focus = masks["focal"]
    dog_observed = float(observed[focus,1].sum()/wrong[0,focus].sum())
    result = {}
    for arm, p in predictions.items():
        difficulty, alternative, _ = losses[arm]

        def summarize(mask):
            mass = wrong[0,mask].sum()
            require(mass>0., "Registered group lacks observed wrong responses")
            return dict(difficulty=float(difficulty[0,mask].mean()), wrong_alternative=float(alternative[0,mask].sum()/mass),
                        images=int(mask.sum()), observed_wrong_mass=float(mass))

        dog, horse = p[0,focus,1], p[0,focus,2]
        dog_conditional = np.divide(dog,dog+horse,out=np.full_like(dog,.5),where=dog+horse>1e-12)
        dog_predicted = float(np.average(dog_conditional,weights=wrong[0,focus]))
        result[arm] = dict(pooled=summarize(masks["pooled"]), folds=[summarize(inner==fold) for fold in range(3)],
            easy={str(level):summarize(noise==level) for level in original.EASY},
            cells=[dict(label=int(c)//5, noise=original.probe.LEVELS[int(c)%5], **summarize(cells==c)) for c in np.unique(cells)],
            focal=dict(**summarize(focus), human_dog_conditional_share=dog_observed, predicted_dog_conditional_share=dog_predicted,
                       dog_absolute_error=abs(dog_predicted-dog_observed)))
    delta = (losses["raw_Conv3"][1]-losses[SG][1]).sum(axis=1)/wrong.sum(axis=1)
    tail = float((1+np.count_nonzero(delta[1:]>=delta[0]))/len(delta))
    return result,dict(observed_paired_gain=float(delta[0]),shuffled_gain_95th=float(np.quantile(delta[1:],.95)),paired_shuffle_tail=tail),guards(result,tail)


def verify_original_scores(scores, previous):
    for arm in CONTROLS:
        left,right = scores[arm], previous[arm]
        checks = [(left["pooled"],right["pooled"]),(left["focal"],right["focal"]),
                  *zip(left["folds"],right["folds"],strict=True),*zip(left["cells"],right["cells"],strict=True),
                  *((left["easy"][k],right["easy"][k]) for k in left["easy"])]
        for a,b in checks:
            for endpoint in original.probe.COMPONENTS:
                np.testing.assert_allclose(a[endpoint],b[endpoint],atol=1e-12,rtol=0.)
        np.testing.assert_allclose(left["focal"]["dog_absolute_error"],right["focal"]["dog_absolute_error"],atol=1e-12,rtol=0.)


def run(registration, digest, output):
    cpu, wall = process_time(),perf_counter()
    output = fresh(output)
    pretarget = fresh(output.with_name(output.stem+"_pretarget.json"))
    lock_ref = original.fixed(registration,digest)
    lock = read(checked(lock_ref))
    require({k:v for k,v in lock.items() if k!="recorded_at"} == lock_payload(), "Fixed prospective SG diagnostic differs")
    refs = lock["inputs"]
    with reserve(WORK/"cpu_fit_slots",timeout=60),threadpool_limits(limits=1):
        samples,ids,inner_folds = original.scope_metadata(refs)
        label,noise,cells,inner,shuffled = original.group_rows(samples,ids)
        require(np.array_equal(np.bincount(cells),np.full(15,28)), "Original class/noise cells differ")
        hz,lengths = original.baseline_features(refs["frozen_t11_rates"],samples,ids)
        trained,protected = original.raw_conv3(refs["frozen_raw_Conv3"],samples,ids,lengths)
        sg,proof = archived_sg(lock["archive"],lock["presented_JPEGs"],samples,protected,ids,lengths)
        feature_hashes = {k:original.seal_array(a) for k,a in ((SG,sg),("Conv3",trained),("t11_Hz",hz),("source_folds",inner),("shuffle_indices",shuffled))}
        previous = read(checked(lock["previous_feature_freeze"]))
        require(all(previous["feature_hashes"][k] == feature_hashes[k] for k in ("Conv3","t11_Hz","source_folds","shuffle_indices")),
                "Original controls or shuffles changed before scoring")
        np.testing.assert_array_equal(previous["ownTRAIN_indices"],ids)
        frozen = save_new(pretarget,dict(registration=lock_ref,feature_hashes=feature_hashes,SG_archive_proof=proof,
            original_control_and_group_hashes_exact=True,ownTRAIN_indices=ids.tolist(),targets_opened=False,recorded_at=now()))
        target = original.own_train_targets(refs["sealed_ownTRAIN_counts"],ids,inner,inner_folds)[shuffled]
        p = crossfit({SG:sg,"raw_Conv3":trained,"t11_sensory_Hz":hz},target,label,cells,inner)
        scores,primary,protection = evaluate(p,target,label,noise,cells,inner)
        verify_original_scores(scores,read(checked(lock["previous_comparator"]))["scores"])
    return save_new(output,dict(schema=SCHEMA,status="diagnostic_complete",registration=lock_ref,pretarget=frozen,
        ownTRAIN_images=len(ids),ownTRAIN_observations=len(ids)*20,scores=scores,primary=primary,protections=protection,
        original_comparator_replay_tolerance=1e-12,qualifies_separate_spike_compatible_connector_probe=all(protection.values()),
        new_feature_extractions=0,new_native_paths=0,new_connector_or_Wang_fits=0,held_outcomes_opened=False,
        raw_human_rows_opened=False,model_promoted=False,human_fit_accepted=False,
        process_seconds=process_time()-cpu,wall_seconds=perf_counter()-wall,recorded_at=now()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode",required=True)
    modes.add_parser("register").add_argument("--output",type=Path,required=True)
    assay = modes.add_parser("run")
    for key in ("registration","output"):
        assay.add_argument("--"+key,type=Path,required=True)
    assay.add_argument("--sha256",required=True)
    args = parser.parse_args()
    print(save_new(fresh(args.output),dict(**lock_payload(),recorded_at=now())) if args.mode == "register" else
          run(args.registration,args.sha256,args.output))
