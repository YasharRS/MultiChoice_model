"""Archive matched S1 count and amplitude summaries from original ownTRAIN JPEGs."""

from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from time import perf_counter, process_time
from zipfile import ZipFile

import numpy as np

from tools import audit_goal39_frozen_clip_choice_signal as images
from tools import audit_goal39_raw_regional_signal as regional
from tools import audit_latency_encoder_information as prior
from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


OUT = images.probe.WORK / "pooled_human_fit_20261112_v43"
SCHEMA = "goal43_S1_amplitude_bank_v1"
EPOCHS = ((0, 5), (5, 15), (15, 30))
PIXEL_SHA = {"3class": "caeedc99b5378e8d398840e38d6479074eed69355f55f3d28692aef4d27f5100",
             "4class": "5604a5ca9a4c2f456e2c8dc640bea79c929701881f5efdd7ad6ec64e45c56162"}
DESIGN = dict(
    question="Does the normalized S1 DoG magnitude retained at the exact rank-coded first-event positions "
             "provide an incremental cue to human wrong alternatives beyond the same event counts?",
    input="All exact original v32 JPEGs in the original source_0 ownTRAIN contexts. Use the frozen gray-background "
          "S1 transform and vendored preprocessing. No new noise, labels as features, SNN training or Wang runs.",
    representation="For each of the three fixed ordinal-bin epochs [0,5),[5,15),[15,30), and each polarity and "
                   "equal spatial third on each axis, compute either count or sum of post-normalization "
                   "DoG magnitude on the identical first-event positions. No unencoded tail, future bins, spatial or "
                   "polarity reassignment. Both arrays are 54-dimensional; flatten epoch, polarity, row, column.",
    interpretation="An upstream diagnostic with frozen preprocessing on the local CPU. No claim of archived GPU "
                   "forward parity or validated sensory current. A separate grouped assay decides whether an "
                   "amplitude-aware sensory intervention is worth qualifying.",
)


def fresh(path):
    path = path.resolve()
    require(path.parent == OUT.resolve() and not path.exists(), "Use a fresh Goal43 output")
    return path


def plan():
    dependencies = prior.sources()
    synthetic_path = images.probe.WORK / "pooled_human_fit_20261104_v30/latency_encoder_information_01/report.json"
    synthetic = bind(synthetic_path)
    old = read(checked(synthetic))
    require(synthetic["sha256"] == "7edaea428c341886c9ad49715223a2309eeae2ad1ddc2f5de54a60625e9a8380"
            and sha256(checked(dependencies["preprocessing"]).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            == old["source"]["preprocessing"]["sha256"]
            and old["source"]["utils"] == dependencies["utils"]
            and old["source"]["functional"] == dependencies["functional"]
            and old["actual_images_read"] == 0, "Original pinned synthetic encoder audit differs")
    tasks = {}
    for task, (_, n) in images.probe.TASKS.items():
        archive_path = images.probe.ROOT.parent / ("Multichoice_model/dist/kaggle_parallel_vision/"
                                                f"20261031t201300z-frozen-cases-{task[0]}c/source.zip")
        original_source = bind(archive_path)
        with ZipFile(checked(original_source)) as archive:
            original_preprocessing = archive.read("vision/preprocessing.py")
        require(sha256(original_preprocessing).hexdigest() == old["source"]["preprocessing"]["sha256"],
                "Protected archived preprocessing differs")
        case = bind(images.probe.WORK / f"iterative_human_fit/20261031t201300z/frozen_case_analysis_{task}/verified/comparison.json")
        digest, checkpoint = regional.MANIFESTS[task]
        source = read(checked(case))
        model = source["cases"]["trained"]
        require(case["sha256"] == digest and model["checkpoint_sha256"] == checkpoint
                and model["profile"] == "gray_background", "Original protected visual checkpoint differs")
        section = source["splits"]["test_noisy"]
        samples = dict(path=section["samples_path"], sha256=section["samples_sha256"])
        checked(samples)
        pixels = bind(images.probe.OUT / f"k{task[0]}_presented_images_01/manifest.json")
        require(pixels["sha256"] == PIXEL_SHA[task], "Original verified JPEG manifest changed")
        tasks[task] = dict(images=n, pixels=pixels, samples=samples, source=case, checkpoint_sha256=checkpoint,
                           pixel_manifest=pixels["path"], original_source=original_source)
    return dict(schema=SCHEMA, status="locked_before_S1_amplitude_and_target_access", design=DESIGN,
                source=bind(__file__), dependencies=dependencies, synthetic_audit=synthetic, tasks=tasks,
                epochs=[list(epoch) for epoch in EPOCHS], cue_axis=["amplitude", "count"],
                ownTRAIN_targets_opened=False, held_outcomes_allowed=False)


def summarize(amplitude, flags):
    require(amplitude.ndim == 3 and amplitude.shape[0] == 2
            and flags.shape == (30, *amplitude.shape) and flags.dtype == np.uint8
            and np.isfinite(amplitude).all() and np.all(amplitude >= 0.), "Invalid S1 geometry or amplitude")
    require(np.all(flags <= 1) and np.all(flags[1:] >= flags[:-1]) and not np.any(flags[-1][amplitude == 0.]),
            "S1 first-event support changed")
    y = np.linspace(0, amplitude.shape[1], 4, dtype=np.int64)
    x = np.linspace(0, amplitude.shape[2], 4, dtype=np.int64)
    cue = []
    for start, stop in EPOCHS:
        emitted = flags[stop-1].astype(bool)
        if start:
            emitted &= ~flags[start-1].astype(bool)
        strengths, counts = [], []
        for channel in range(2):
            for row in range(3):
                for col in range(3):
                    block = (channel, slice(y[row], y[row+1]), slice(x[col], x[col+1]))
                    event = emitted[block]
                    strengths.append(amplitude[block][event].sum(dtype=np.float64))
                    counts.append(np.count_nonzero(event))
        cue.append((strengths, counts))
    pair = np.asarray(cue, dtype=np.float64).transpose(1, 0, 2).reshape(2, 54)
    require(pair[1].sum() == np.count_nonzero(flags[-1]) and np.array_equal(pair[0] > 0., pair[1] > 0.),
            "Matched S1 cue supports or event counts differ")
    return pair


def extract(registration, digest, output):
    cpu, wall = process_time(), perf_counter()
    output = fresh(output)
    ref = bind(registration)
    require(ref["sha256"] == digest, "Exact S1 registration required")
    lock = read(checked(ref))
    require({k: v for k, v in lock.items() if k != "recorded_at"} == plan(), "Prospective S1 design differs")
    import torch
    from PIL import Image
    from SpykeTorch import functional as sf
    from vision.preprocessing import S1Transform, safe_latency

    torch.set_num_threads(1)
    prep = S1Transform("gray_background", timesteps=30)
    output.mkdir()
    tasks = {}
    with reserve(OUT.parent / "cpu_fit_slots", timeout=60), torch.inference_mode():
        for task, spec in lock["tasks"].items():
            cues = np.empty((spec["images"], 2, 54), dtype=np.float64)
            ids = []
            for position, (row, payload) in enumerate(images.validated_pixels(spec)):
                with Image.open(BytesIO(payload)) as image:
                    amplitude = sf.local_normalization(prep.dog(image), 8)
                    flags = safe_latency(amplitude, 30)
                ids.append(row["index"])
                cues[position] = summarize(amplitude[0].numpy(), flags.numpy())
            require(len(ids) == spec["images"] and len(set(ids)) == len(ids) and ids == sorted(ids),
                    "OwnTRAIN cue order changed")
            path = output / (task + "_cues.npz")
            with path.open("xb") as stream:
                np.savez_compressed(stream, ids=np.asarray(ids, dtype=np.int32), cues=cues)
            tasks[task] = dict(images=len(ids), data=bind(path), exact_pixels=spec["pixels"],
                               checkpoint_sha256=spec["checkpoint_sha256"],
                               nonzero_images=int(np.any(cues[:, 1] > 0., axis=1).sum()))
    return save_new(output / "features_manifest.json", dict(schema=SCHEMA, status="verified_target_free_S1_feature_bank",
        registration=ref, tasks=tasks, epochs=lock["epochs"], cue_axis=lock["cue_axis"], preprocessing=prep.metadata(),
        torch_version=torch.__version__, ownTRAIN_targets_opened=False, held_outcomes_opened=False,
        new_native_paths=0, process_seconds=process_time()-cpu, wall_seconds=perf_counter()-wall, recorded_at=now()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    register, execute = sub.add_parser("register"), sub.add_parser("extract")
    for action in (register, execute):
        action.add_argument("--output", type=Path, required=True)
    execute.add_argument("--registration", type=Path, required=True)
    execute.add_argument("--digest", required=True)
    args = vars(parser.parse_args())
    if args.pop("action") == "register":
        print(save_new(fresh(args["output"]), dict(**plan(), recorded_at=now())))
    else:
        print(extract(**args))
