"""Probe outcome-blind frozen CLIP embeddings on exact presented ownTRAIN pixels."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from time import monotonic, process_time

from tools import audit_goal39_image_choice_localization as probe
from tools import audit_goal39_raw_regional_signal as raw
import numpy as np

from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


SCHEMA = "goal39_frozen_clip_wrong_choice_probe_v1"
MODEL_SHA256 = "e6d1bd7789aa45192b3bf90570a789b478bae1b74ebcce7eddd908e83a2b7c31"
DATASET = "yasharrs/eth-animal"
VERSION = 32
CHECKPOINT_URL = "https://huggingface.co/timm/vit_base_patch32_clip_224.openai/tree/a6f597a30f7b82c51704746581f9a4e41421e878"


def register(checkpoint,output):
    goal = read(probe.ROOT / "research/GOAL39_EXECUTION_20261112.json")
    prior = goal["references"]["image_choice_localization_01"]
    previous = read(checked(prior))
    require(previous["held_outcomes_read"] is False, "Require original ownTRAIN-only stage audit")
    previous_lock = read(checked(previous["registration"]))
    weight_ref = bind(checkpoint)
    require(weight_ref["sha256"] == MODEL_SHA256, "Unrecognized frozen public CLIP checkpoint")
    task_inputs = {}
    for task,(module,n) in probe.TASKS.items():
        k = task[0]
        proof = probe.WORK / f"iterative_human_fit/20261031t201300z/frozen_case_analysis_{task}/verified/comparison.json"
        reference = bind(proof)
        require(reference["sha256"] == raw.MANIFESTS[task][0], "Exact original sensory stimulus proof changed")
        split = read(proof)["splits"]["test_noisy"]
        samples = dict(path=split["samples_path"],sha256=split["samples_sha256"])
        checked(samples)
        task_inputs[task] = dict(
            source_proof=reference,samples=samples,images=n,
            pixel_manifest=str((probe.OUT/f"k{k}_presented_images_01/manifest.json").resolve()),
            adapter=previous_lock["adapters"][task],adapter_module=module)
    return save_new(output,dict(schema=SCHEMA,status="locked_before_feature_extraction_and_scoring",
        source=bind(__file__),encoder=bind(probe.ROOT/"tools/goal39_clip_vision.py"),
        probe=bind(probe.__file__),model=weight_ref,model_source=CHECKPOINT_URL,
        original_stage_audit=prior,tasks=task_inputs,protocol="original source_0 ownTRAIN",
        representation="Only the 512-dimensional normalized projected visual embedding of one frozen "
                       "public OpenAI CLIP ViT-B/32 encoder. No text prompts, target tuning, or head choice.",
        primary="Wrong-alternative Brier versus class/noise-only means, with grouped shuffles.",
        secondary="Difficulty Brier versus class/noise-only means. Holm correction over the four task-endpoint "
                  "pairs. Reference RFF is from the original identical groups.",
        scope="Research diagnostic. External CLIP pretraining may overlap source image content; "
              "this probe does not replace or qualify the protected SNN or Wang.",
        held_outcomes_allowed=False,recorded_at=now()))


def read_lock(path,digest):
    lock = read(path)
    require(bind(path)["sha256"] == digest and lock["source"] == bind(__file__)
            and lock["schema"] == SCHEMA and lock["status"] == "locked_before_feature_extraction_and_scoring"
            and lock["probe"] == bind(probe.__file__) and lock["held_outcomes_allowed"] is False,
            "Exact prospectively locked CLIP diagnostic required")
    checked(lock["encoder"])
    return lock


def validated_pixels(spec):
    manifest_path = Path(spec["pixel_manifest"])
    manifest = read(manifest_path)
    require(manifest["status"] == "original_JPEGs_verified" and manifest["dataset"] == DATASET
            and manifest["version"] == VERSION and manifest["sample_manifest"] == spec["samples"],
            "Only original hash-verified version 32 stimuli are accepted")
    expected = read(checked(spec["samples"]))
    rows = sorted(manifest["rows"],key=lambda x:x["index"])
    require(len(rows) == len({row["index"] for row in rows}) == spec["images"], "Duplicate or missing stimulus")
    for row in rows:
        index = row["index"]
        require(type(index) is int and 0 <= index < len(expected), "Invalid original stimulus index")
        src = expected[index]
        require(src["row_index"] == index and all(src[key] == row[key] for key in ("source_id","label","noise_level"))
                and src["input"]["image_sha256"] == row["sha256"], "Stimulus identity changed")
        path = (manifest_path.parent/row["path"]).resolve(strict=True)
        require(path.is_relative_to(manifest_path.parent.resolve()), "Image path outside verified archive")
        payload = path.read_bytes()
        require(sha256(payload).hexdigest() == row["sha256"], "Original JPEG bytes changed")
        yield row,payload


def extract(registration,digest,task,output):
    lock = read_lock(registration,digest)
    spec = lock["tasks"][task]
    from tools import goal39_clip_vision as encoder

    require(lock["encoder"] == bind(encoder.__file__) and encoder.MODEL_SHA256 == MODEL_SHA256,
            "Original frozen vision helper required")
    started,wall = process_time(),monotonic()
    pixels = list(validated_pixels(spec))
    rows,payloads = zip(*pixels,strict=True)
    with reserve(probe.WORK/"cpu_fit_slots",timeout=30):
        values = encoder.encode(payloads,checked(lock["model"]),batch_size=8,threads=2)
    require(values.shape == (spec["images"],512) and np.isfinite(values).all()
            and np.allclose(np.linalg.norm(values,axis=1),1.,atol=2e-6,rtol=0.),
            "Feature geometry or L2 normalization changed")
    output.mkdir(parents=True,exist_ok=False)
    data_path = output/"features.npz"
    np.savez_compressed(data_path,features=values,indices=np.array([r["index"] for r in rows]),
                        sources=np.array([r["source_id"] for r in rows]),labels=np.array([r["label"] for r in rows]),
                        noise=np.array([r["noise_level"] for r in rows]))
    return save_new(output/"features_manifest.json",dict(schema=SCHEMA,status="outcome_blind_features_verified",
        registration=bind(registration),task=task,images=len(rows),data=bind(data_path),
        pixel_manifest=bind(spec["pixel_manifest"]),encoder=lock["encoder"],model=lock["model"],
        human_outcomes_read=False,process_seconds=process_time()-started,wall_seconds=monotonic()-wall,
        recorded_at=now()))


def score(registration,digest,k3,k4,output):
    lock = read_lock(registration,digest)
    original = read(checked(lock["original_stage_audit"]))
    results = {}
    for task,manifest in zip(probe.TASKS,(k3,k4),strict=True):
        spec = lock["tasks"][task]
        recorded = read(manifest)
        require(recorded["schema"] == SCHEMA and recorded["status"] == "outcome_blind_features_verified"
                and recorded["registration"] == bind(registration) and recorded["task"] == task
                and recorded["human_outcomes_read"] is False and recorded["pixel_manifest"] == bind(spec["pixel_manifest"]),
                "Exact outcome-blind feature archive required")
        adapter = probe.importlib.import_module(spec["adapter_module"])
        require(bind(adapter.__file__) == spec["adapter"], "Locked original target adapter differs")
        data = adapter.load()
        _,target,labels,cell,inner,blocks = probe.prepare(data,int(task[0]),spec["images"])
        with np.load(checked(recorded["data"]),allow_pickle=False) as a:
            require(all(np.array_equal(a[key],data[src]) for key,src in (
                ("indices","ids"),("sources","sources"),("labels","labels"),("noise","noise"))),
                "Embeddings do not match the original ownTRAIN images")
            embeddings = a["features"]
        y = target[probe.permutations(blocks,len(target))]
        comparisons = probe.evaluate_stage(embeddings,y,labels,cell,inner)
        for name,report in comparisons.items():
            prior = original["tasks"][task]["stages"]["Conv3_RFF"][name]
            require(abs(report["baseline_loss"]-prior["baseline_loss"])<1e-12,"Original control did not reproduce")
            report["matched_RFF_probe_loss"] = prior["probe_loss"]
        results[task] = dict(images=spec["images"],human_rows=20*spec["images"],feature_manifest=bind(manifest),
                             metrics=comparisons)
    all_tests = sorted((v["permutation_tail_fraction"],task,name) for task,row in results.items()
                       for name,v in row["metrics"].items())
    running = 0.
    for index,(p,task,name) in enumerate(all_tests):
        running = max(running,min(1.,p*(len(all_tests)-index)))
        test = results[task]["metrics"][name]
        test["holm_p"] = running
        test["supported_positive_gain"] = bool(test["gain"] > 0 and running <= .05)
    return save_new(output,dict(schema=SCHEMA,status="ownTRAIN_clip_diagnostic_complete",
        registration=bind(registration),tasks=results,held_outcomes_read=False,new_native_paths=0,
        model_promoted=False,recorded_at=now()))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    actions=parser.add_subparsers(dest="action",required=True)
    reg=actions.add_parser("register")
    reg.add_argument("--checkpoint",type=Path,required=True)
    features=actions.add_parser("extract")
    features.add_argument("--task",choices=probe.TASKS,required=True)
    compare=actions.add_parser("score")
    compare.add_argument("--k3",type=Path,required=True)
    compare.add_argument("--k4",type=Path,required=True)
    for cmd in (features,compare):
        cmd.add_argument("--registration",type=Path,required=True)
        cmd.add_argument("--sha256",required=True)
    for cmd in (reg,features,compare):
        cmd.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if args.action=="register":
        print(register(args.checkpoint,args.output))
    elif args.action=="extract":
        print(extract(args.registration,args.sha256,args.task,args.output))
    else:
        print(score(args.registration,args.sha256,args.k3,args.k4,args.output))
