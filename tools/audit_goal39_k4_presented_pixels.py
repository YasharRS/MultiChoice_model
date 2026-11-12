"""Test human wrong-option signal in the exact presented K4 images."""
from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from time import process_time

from tools import audit_goal39_image_choice_localization as probe
from tools import audit_goal39_raw_regional_signal as raw
from tools import goal39_k4_archive as archive
import numpy as np
from PIL import Image

from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


TASK = "4class"
SCHEMA = "goal39_k4_presented_pixel_choice_signal_v1"
DATASET = "yasharrs/eth-animal"
VERSION = 32
PIXEL_MANIFEST = probe.OUT / "k4_presented_images_01/manifest.json"
SIDE = 64
CELL = 8
ANGLES = 8


def register(output):
    state = read(probe.ROOT/"research/GOAL39_EXECUTION_20261112.json")
    refs = {key:state["references"][key] for key in (
        "image_choice_localization_01", "human_image_signal_01", "k4_regional_geometry_01")}
    for ref in refs.values():
        checked(ref)
    path = probe.WORK/"iterative_human_fit/20261031t201300z/frozen_case_analysis_4class/verified/comparison.json"
    source = bind(path)
    require(source["sha256"] == raw.MANIFESTS[TASK][0], "Protected frozen source proof changed")
    source_data = read(path)
    samples = source_data["splits"]["test_noisy"]
    bound_samples = dict(path=samples["samples_path"],sha256=samples["samples_sha256"])
    checked(bound_samples)
    return save_new(output,dict(schema=SCHEMA,status="locked_before_presented_pixel_scoring",
        source=bind(__file__),references=refs,probe=bind(probe.__file__),adapter=bind(archive.__file__),
        source_proof=source,samples=bound_samples,expected_manifest=str(PIXEL_MANIFEST.resolve()),
        dataset=DATASET,version=VERSION,task=TASK,expected_ownTRAIN_images=560,
        features="Decode original JPEG luminance. Aspect-preserving area resize into a 64x64 canvas. "
                 "Use eight unsigned gradient bins in 8x8 spatial cells with angular interpolation, "
                 "normalized per cell, plus per-cell luminance mean and RMS gradient.",
        comparison="Run the fixed class-conditioned source-fold ridge and 499 grouped outcome shuffles. "
                   "The primary endpoint is wrong-alternative Brier versus class/noise control. "
                   "Difficulty is a secondary endpoint with Holm correction across both tests.",
        inference="Diagnostic benchmark of available pixel information using this fixed descriptor and "
                  "observed source groups. A negative result does not rule out other representations.",
        held_outcomes_allowed=False,recorded_at=now()))


def pixel_features(payload):
    with Image.open(BytesIO(payload)) as image:
        require(image.format=="JPEG" and min(image.size)>0,"Original stimulus must decode as JPEG")
        gray=image.convert("L")
        fill=float(np.median(np.asarray(gray)))/255.
        ratio=SIDE/max(gray.size)
        size=tuple(max(1,round(d*ratio)) for d in gray.size)
        resized=np.asarray(gray.resize(size,Image.Resampling.BOX),dtype=float)/255.
    canvas=np.full((SIDE,SIDE),fill)
    top,left=(SIDE-size[1])//2,(SIDE-size[0])//2
    canvas[top:top+size[1],left:left+size[0]]=resized
    gy,gx=np.gradient(canvas)
    amplitude=np.hypot(gx,gy)
    angle=np.mod(np.arctan2(gy,gx),np.pi)*ANGLES/np.pi
    bins=np.floor(angle).astype(int)
    frac=angle-bins
    n_cells=SIDE//CELL
    location=np.repeat(np.repeat(np.arange(n_cells*n_cells).reshape(n_cells,n_cells),CELL,axis=0),CELL,axis=1)
    hist=np.zeros(n_cells*n_cells*ANGLES)
    for offset,weight in ((0,1-frac),(1,frac)):
        index=location*ANGLES+(bins+offset)%ANGLES
        hist+=np.bincount(index.ravel(),(amplitude*weight).ravel(),minlength=hist.size)
    hist=hist.reshape(-1,ANGLES)
    hist/=np.maximum(np.linalg.norm(hist,axis=1,keepdims=True),1e-8)
    intensity=canvas.reshape(n_cells,CELL,n_cells,CELL).mean(axis=(1,3))
    magnitude=np.sqrt((amplitude**2).reshape(n_cells,CELL,n_cells,CELL).mean(axis=(1,3)))
    return np.r_[hist.ravel(),intensity.ravel(),magnitude.ravel()]


def validated_inputs(manifest_path,lock,data):
    manifest=read(manifest_path)
    require(manifest["status"]=="original_JPEGs_verified" and manifest["dataset"]==DATASET
            and manifest["version"]==VERSION and manifest["sample_manifest"]==lock["samples"],
            "Expected verified exact original stimulus archive")
    expected=read(checked(lock["samples"]))
    rows={item["index"]:item for item in manifest["rows"]}
    require(len(manifest["rows"])==len(rows)==len(data["ids"])==560 and set(rows)==set(data["ids"]),
            "All and only original ownTRAIN presented images are required")
    vectors=[]
    for i,index in enumerate(data["ids"]):
        item=rows[index]
        source=expected[index]
        identity=item["source_id"],item["label"],item["noise_level"]
        require((source["source_id"],source["label"],source["noise_level"])==identity==
                (data["sources"][i],data["labels"][i],data["noise"][i]) and
                source["input"]["image_sha256"]==item["sha256"],"Image identity changed")
        path=(manifest_path.parent/item["path"]).resolve(strict=True)
        require(path.is_relative_to(manifest_path.parent.resolve()),"Keep verified JPEGs inside the image archive")
        payload=path.read_bytes()
        require(sha256(payload).hexdigest()==item["sha256"],"Presented stimulus bytes changed")
        vectors.append(pixel_features(payload))
    return np.asarray(vectors)


def run(registration,digest,manifest_path,output):
    lock=read(registration)
    require(bind(registration)["sha256"]==digest and lock["source"]==bind(__file__)
            and lock["schema"]==SCHEMA and lock["status"]=="locked_before_presented_pixel_scoring"
            and lock["probe"]==bind(probe.__file__) and lock["adapter"]==bind(archive.__file__)
            and str(manifest_path.resolve())==lock["expected_manifest"],"Exact prospectively locked pixel check required")
    for ref in (lock["source_proof"],*lock["references"].values()):
        checked(ref)
    start=process_time()
    with reserve(probe.WORK/"cpu_fit_slots",timeout=30):
        data=archive.load()
        _,target,labels,cell,inner,blocks=probe.prepare(data,4,560)
        features=validated_inputs(manifest_path,lock,data)
        require(features.shape==(560,640) and np.isfinite(features).all(),"Pixel features must be finite and complete")
        y=target[probe.permutations(blocks,len(target))]
        results=probe.evaluate_stage(features,y,labels,cell,inner)
    earlier=read(checked(lock["references"]["image_choice_localization_01"]))["tasks"][TASK]["stages"]["Conv3_RFF"]
    corrected=0.
    for index,(key,report) in enumerate(sorted(results.items(),key=lambda x:x[1]["permutation_tail_fraction"])):
        require(abs(report["baseline_loss"]-earlier[key]["baseline_loss"])<1e-12,
                "Original class/noise baseline did not reproduce")
        corrected=max(corrected,min(1.,report["permutation_tail_fraction"]*(2-index)))
        report["holm_p"]=corrected
        report["supported_positive_gain"]=bool(report["gain"]>0. and corrected<=.05)
    return save_new(output,dict(schema=SCHEMA,status="ownTRAIN_exact_presented_pixel_probe_complete",
        registration=bind(registration),pixel_manifest=bind(manifest_path),images=560,human_rows=11200,
        metrics=results,held_outcomes_read=False,new_native_paths=0,process_seconds=process_time()-start,recorded_at=now()))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="action",required=True)
    lock=sub.add_parser("register")
    scoring=sub.add_parser("run")
    scoring.add_argument("--registration",type=Path,required=True)
    scoring.add_argument("--sha256",required=True)
    scoring.add_argument("--manifest",type=Path,required=True)
    for action in (lock,scoring):
        action.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    print(register(args.output) if args.action=="register"
          else run(args.registration,args.sha256,args.manifest,args.output))
