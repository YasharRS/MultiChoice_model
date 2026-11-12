"""Prepare the exact K3 source_0 early-potential bank after the seven-row CUDA proof."""

from argparse import ArgumentParser
import base64
from hashlib import sha256
from inspect import getsource
import json
import re
from shutil import disk_usage
import zlib

import numpy as np

from tools import build_goal43_k3_potential_canary as canary
from tools.kaggle_parallel_vision import prepare_job
from tools.protected_kinetic_api import bind, read
from tools.review_goal40_k4_lower_layer_cuda_canary import array_identity
from tools.validate_goal38_reporting_folds import checked, require


prior = canary.prior
PREFIX = "goal43-k3-potential-source0-"
NAME = "vision-g43-k3-pot-source0"
STAGE = "research_goal43_k3_potential_source0"
SCHEMA = "goal43_K3_t11_CUDA_early_potential_source0_v1"
REPORT_ROOT = "goal43_k3_potential_source0/"
CANARY_RUN = "goal43-k3-potential-canary-20261112t083547z"
CANARY_REVIEW = prior.WORK / "kaggle_parallel_vision" / CANARY_RUN / "independent_terminal_review_01.json"
CANARY_SHA = "150129317a7919f9653ba30408d14750255a8cff03c83c302f50bc9ec5470d6b"
N = prior.IMAGES
GATE = canary.N
DESIGN = dict(
    scope="Original protocol_01 source_0 ownTRAIN only: 420 original JPEGs, 84 sources and five noise levels.",
    clock=canary.DESIGN["clock"],
    subthreshold=canary.DESIGN["subthreshold"],
    matched_event=canary.DESIGN["matched_event"],
    gate="Replay the seven independently archived CUDA cue pairs and their global/regional Conv3 first-spike hashes "
         "bit-exactly before forwarding another image. The same physical model and frozen preprocessing apply to all 420.",
    output="One sorted array of canonical IDs and matched (2,400) early diagnostic pairs. No targets or full maps.",
    interpretation="This extraction only establishes exact target-free feature availability. It does not fit or compare "
                   "behavior, simulate Wang, expand the dataset or accept any model.",
)


def fixture_from_archive():
    small, raw, vendor, original = canary.fixture_from_archive()
    review = prior.archived.sealed(CANARY_REVIEW, CANARY_SHA)
    approved = read(checked(review))
    require(approved["status"] == "verified_exact_target_free_K3_canary" and approved["version"] == 1
            and approved["exact_parity_rows"] == GATE and approved["protected_checkpoint"] == prior.CHECKPOINT_SHA
            and approved["anchor_indices"] == small["gate_indices"] and approved["focal_indices"] == small["focal_indices"]
            and approved["variation"]["focal_nonflat"] and approved["focal_availability"] == "above_locked_floor"
            and not approved["human_outcomes_opened"] and not approved["held_outcomes_opened"],
            "Require the independently verified nonflat seven-image exact CUDA gate")
    with np.load(checked(approved["artifacts"]["cue_bank"]),allow_pickle=False) as data:
        require(set(data.files) == {"indices","early_cues"}, "Unexpected canary array members")
        ids,features = data["indices"],data["early_cues"]
    first = small["rows"]
    require(ids.shape == (GATE,) and ids.dtype == np.int32
            and ids.tolist() == [row["index"] for row in first]
            and canary.feature_spread(features,small["variation_floor"],np) == approved["variation"],
            "Exact seven original cue hashes cannot be reconstructed")
    full = read(checked(read(checked(original["prior_cold"]))["fixture"]))
    by_id = {row["index"]:row for row in full["rows"]}
    require(len(by_id) == len(full["rows"]) == N and all(by_id[row["index"]] == row for row in first)
            and full["model"] == small["model"]
            and full["sample_order_sha256"] == small["sample_order_sha256"],
            "Exact source_0 archived image and spike coverage differs")
    remaining = [by_id[i] for i in sorted(set(by_id)-set(ids.tolist()))]
    expected_cues = [array_identity(pair) for pair in features]
    runtime = {name:approved["runtime"][name] for name in prior.shared.RUNTIME_FIELDS}
    require(runtime == small["runtime_gate"], "Previous CUDA numerical runtime differs")
    fixture = dict(schema=SCHEMA, model=small["model"], rows=first+remaining,
                   gate_indices=ids.tolist(), anchor_indices=small["gate_indices"], focal_indices=small["focal_indices"],
                   expected_early_cues=expected_cues, sample_order_sha256=small["sample_order_sha256"],
                   overlap_ticks=small["overlap_ticks"], feature_axis=small["feature_axis"],
                   runtime_gate=runtime,vendored_spyketorch=small["vendored_spyketorch"])
    return fixture,raw,vendor,dict(**original,canary_review=review,canary_cues=approved["artifacts"]["cue_bank"],
                                   canary_report=approved["artifacts"]["report"])


def worker_source():
    source = canary.worker_source()
    change = canary.cues.exact_replace
    source = change(source,getsource(canary.feature_spread),"")
    changes = (
        (canary.REPORT_ROOT.rstrip("/"),REPORT_ROOT.rstrip("/")),
        ("goal43_k3_exact_t11_canary_source","goal43_k3_exact_t11_source0_source"),
        ("images_planned=7","images_planned=420"),
        ('    require(len(FIXTURE["rows"]) == 7 and [x["index"] for x in FIXTURE["rows"][:5]] == FIXTURE["gate_indices"]\n'
         '            and [x["index"] for x in FIXTURE["rows"][5:]] == FIXTURE["focal_indices"], "Unexpected canary scope")',
         '    require(len(FIXTURE["rows"]) == 420 and len(FIXTURE["expected_early_cues"]) == 7\n'
         '            and [x["index"] for x in FIXTURE["rows"][:7]] == FIXTURE["gate_indices"]\n'
         '            and FIXTURE["gate_indices"] == FIXTURE["anchor_indices"] + FIXTURE["focal_indices"]\n'
         '            and len({x["index"] for x in FIXTURE["rows"]}) == 420, "Unexpected source_0 scope")'),
        ('        if report["forwards_completed"] >= 5:', '        if report["forwards_completed"] >= 7:'),
        ('        with pending.open("xb") as handle:\n'
         '            np.savez_compressed(handle, indices=np.asarray(batch_indices, dtype=np.int32),\n'
         '                                early_cues=np.stack(batch_arrays))',
         '        ids = np.asarray(batch_indices, dtype=np.int32)\n'
         '        order = np.argsort(ids)\n'
         '        ids = ids[order]\n'
         '        with pending.open("xb") as handle:\n'
         '            np.savez_compressed(handle, ids=ids, early_cues=np.stack(batch_arrays)[order])'),
        ('indices=batch_indices.copy(), n=len(batch_arrays)', 'indices=ids.tolist(), n=len(batch_arrays)'),
        ('        if not exact:\n            flush_chunk()', 
         '        if report["forwards_completed"] <= 7:\n'
         '            row["exact_cue_replay"] = row.get("early_cues") == FIXTURE["expected_early_cues"][report["forwards_completed"]-1]\n'
         '            require(row["exact_cue_replay"], f"Early cue replay mismatch for canary {index}")\n'
         '        if not exact:\n            flush_chunk()'),
        ('        if report["forwards_completed"] == 5:', '        if report["forwards_completed"] == 7:'),
        ('and all(row["exact_conv3"] for row in report["rows"]), "Five-image parity gate failed")',
         'and all(row["exact_conv3"] and row["exact_cue_replay"] for row in report["rows"]), "Seven-image replay failed")'),
        ('status="verified_exact_cuda_canary"','status="verified_exact_cuda_cue_replay"'),
        ('forwards_completed=5, indices=FIXTURE["gate_indices"]', 'forwards_completed=7, indices=FIXTURE["gate_indices"]'),
        ('            print("VISION_K3_POTENTIAL gate=5/5 exact", flush=True)',
         '            print("VISION_K3_POTENTIAL cue_replay=7/7 exact", flush=True)'),
        ('        if len(batch_arrays) == JOB["chunk_size"]:\n            flush_chunk()\n            save()\n'
         '            print("VISION_K3_POTENTIAL finished 7/7 forwards", flush=True)',
         '        if report["forwards_completed"] % 20 == 0:\n'
         '            save()\n'
         '            print(f"VISION_K3_POTENTIAL done={report[\'forwards_completed\']} total=420", flush=True)'),
        ('                [row["index"] for row in FIXTURE["rows"]], "Exact source_0 output coverage differs")',
         '                sorted(row["index"] for row in FIXTURE["rows"]), "Exact source_0 output coverage differs")'),
        ('    with np.load(root / "early_cues.npz", allow_pickle=False) as output:\n'
         '        report["variation"] = feature_spread(output["early_cues"], FIXTURE["variation_floor"], np)\n',
         ''),
        ('    report["automatic_full_extraction"] = False', '    report["automatic_expansion"] = False'),
        ('report["forwards_completed"] == 7 and all(row["exact_conv3"] for row in report["rows"])',
         'report["forwards_completed"] == 420 and all(row["exact_conv3"] for row in report["rows"])'),
        ('"verified_exact_cuda_early_cue_feasibility" if report["all_rows_bit_exact"]',
         '"verified_exact_cuda_source0_early_cues" if report["all_rows_bit_exact"]'),
        ('except Exception as error:\n    report.update', 'except Exception as error:\n'
         '    if "flush_chunk" in globals() and batch_arrays:\n'
         '        flush_chunk()\n'
         '    report.update'),
        ("CUDA Conv3 hashes did not reproduce the complete K3 feasibility set",
         "CUDA Conv3 hashes did not reproduce the complete K3 source_0 bank"),
    )
    for before,after in changes:
        source = change(source,before,after)
    return source


def build(run_id):
    require(re.fullmatch(PREFIX+r"\d{8}t\d{6}z",run_id), "Use a fresh K3 source_0 potential run ID")
    dist = prior.ROOT/"dist/kaggle_parallel_vision"/run_id
    work = prior.WORK/"kaggle_parallel_vision"/run_id
    free = disk_usage(prior.WORK).free
    require(not dist.exists() and not work.exists() and free >= canary.SAVE_RESERVE+canary.PACKAGE_FORECAST+canary.PUBLISHED_FORECAST,
            "Expected fresh paths and room for full artifact preservation")
    fixture,raw,vendor,proof = fixture_from_archive()
    fixture_bytes = prior.canonical(fixture)
    digest = sha256(fixture_bytes).hexdigest()
    packed = base64.b64encode(zlib.compress(fixture_bytes,level=9)).decode()
    require(zlib.decompress(base64.b64decode(packed,validate=True)) == fixture_bytes, "Portable fixture changed")
    work.mkdir(parents=True)
    cold = prior.archived.check_source(raw,vendor,work)
    dist.mkdir(parents=True)
    (dist/"source.zip").write_bytes(raw)
    (dist/"vendor.zip").write_bytes(vendor)
    fixture_ref = prior.archived.json_write(dist/"fixture.json",fixture)
    directory = dist/NAME
    directory.mkdir()
    account = canary.ACCOUNT
    ref = f"{account}/{NAME}-{run_id.removeprefix(PREFIX)}"
    job = dict(job=NAME,account=account,profile=account,tasks=[prior.TASK],profiles=["gray_background"],
               run_id=run_id,round_id=run_id,stage=STAGE,operation="extract",directory=str(directory),
               family="Exact frozen K3 source_0 early Conv3 voltage and first events",kernel_slug=ref,expected_version_number=1,
               expected_input_versions=prior.DATA_PINS,expected_checkpoint_sha256={prior.TASK:prior.CHECKPOINT_SHA},
               exact_trained_kernel_input=prior.TRAINED_KERNEL,fixture_sha256=digest,bundle_sha256=prior.SOURCE_SHA,
               bundle_path=str(dist/"source.zip"),vendor_sha256=prior.VENDOR_SHA,chunk_size=N,
               requested_machine_shape="NvidiaTeslaT4",gpu_required=True,wall_seconds=900,save_reserve_seconds=60,
               snn_training=False,human_data_uploaded=False,human_fit_accepted=False)
    code = ("JOB="+repr(job)+"\nFIXTURE_ZLIB="+repr(packed)+"\nSOURCE="+repr(base64.b64encode(raw).decode())
            +"\nVENDOR="+repr(base64.b64encode(vendor).decode())+"\n"+worker_source())
    compile(code,"<exact-K3-prethreshold-source0>","exec")
    notebook = directory/"extract.ipynb"
    note = prior.archived.json_write(notebook,dict(cells=[
        dict(cell_type="markdown",id="k3-potential-scope",metadata={},source=DESIGN["scope"]),
        dict(cell_type="code",id="k3-potential-run",execution_count=None,metadata={},outputs=[],source=code)],
        metadata=dict(kernelspec=dict(display_name="Python 3",language="python",name="python3")),
        nbformat=4,nbformat_minor=5))
    require(notebook.stat().st_size < 950000,"Notebook exceeds previously verified upload bound")
    job["notebook_sha256"] = note["sha256"]
    metadata = dict(id=ref,title=ref.split("/")[1],code_file=notebook.name,language="python",kernel_type="notebook",
                    is_private=True,enable_gpu=True,enable_tpu=False,enable_internet=False,machine_shape="NvidiaTeslaT4",
                    docker_image=prior.DOCKER,docker_image_pinning_type="original",
                    dataset_sources=[f"{pin['owner']}/{name}" for name,pin in prior.DATA_PINS.items()],
                    kernel_sources=[prior.TRAINED_KERNEL],competition_sources=[])
    meta = prior.archived.json_write(directory/"kernel-metadata.json",metadata)
    prior.archived.json_write(directory/"job-spec.json",job)
    prepared,_,fingerprint = prepare_job(job)
    require(prepared == metadata,"Offline Kaggle request metadata differs")
    jobs = prior.archived.json_write(dist/"jobs_manifest.json",dict(schema="parallel_vision_jobs_v1",stage=STAGE,
        run_id=run_id,round_id=run_id,jobs=[job],raw_human_upload=False))
    state = prior.archived.json_write(work/"deployment.json",dict(schema="parallel_vision_deployment_v1",run_id=run_id,
        jobs_manifest=jobs["path"],jobs={NAME:dict(job=NAME,ref=ref,account=account,profile=account,status="PREPARED_NOT_SUBMITTED")}))
    return prior.archived.json_write(work/"cold_source_preflight.json",dict(schema=SCHEMA,
        status="offline_prepared_not_submitted",run_id=run_id,design=DESIGN,builder=bind(__file__),jobs=jobs,
        deployment=state,notebook=note,metadata=meta,source_fingerprint=fingerprint,fixture=fixture_ref,
        canonical_fixture_sha256=digest,original=proof,fixture_rows=N,gate_rows=GATE,focal_rows=canary.FOCAL,
        expected_output_chunks=1,notebook_bytes=notebook.stat().st_size,local_free_bytes=free,
        save_reserve_bytes=canary.SAVE_RESERVE,package_forecast_bytes=canary.PACKAGE_FORECAST,
        published_output_forecast_bytes=canary.PUBLISHED_FORECAST,isolated_imports=cold,code_compiles=True,
        human_outcomes_opened=False,held_outcomes_opened=False,human_data_uploaded=False,local_forwards=0,
        neural_decision_runs=0,dataset_or_notebook_uploads=0,gpu_submitted=False))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-id",required=True)
    print(json.dumps(build(parser.parse_args().run_id),indent=2))
