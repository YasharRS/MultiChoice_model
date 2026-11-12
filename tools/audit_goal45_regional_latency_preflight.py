"""Check one budget-preserving S1 timing variant before a visual TRAIN experiment."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, process_time
from zipfile import ZipFile
import sys

from tools import build_goal40_k4_lower_layer_cuda_canary as archive
from tools import build_goal42_k3_lower_layer_extraction as k3
from tools.compare_goal38_sensory_reporting import save_new
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require
from vision import regional_latency

import numpy as np


OUT = archive.WORK / "pooled_human_fit_20261112_v45"
SAMPLES = archive.WORK / "dataset_review/eth_samples"
PLAN = OUT / "regional_latency_mechanism_registration_01.json"
REPORT = OUT / "regional_latency_mechanism_preflight_01.json"
SCHEMA = "goal45_regional_S1_latency_mechanism_preflight_v1"
CLASSES = ("car", "cow", "cup", "pear")


def registration():
    state = read(archive.ROOT / "research/GOAL45_EXECUTION_20261112.json")
    require(state["status"] == "active_unachieved_after_matched_early_affinity_and_S1_timing"
            and state["protected_identities"] == {"3class":"t11", "4class":"W0"}, "Unexpected protected state")
    timing = state["K3_S1_causal_availability"]["report"]
    k4_transfer = state["K4_early_visual_affinity_transfer"]["conditional"]["report"]
    require(read(checked(timing))["timing"]["500.0"]["pooled"]["before"] == 407
            and not any(row["stable_conditional_transfer"] for row in read(checked(k4_transfer))["results"].values()),
            "The observed timing or weak early direction evidence changed")
    origin = archive.sealed(archive.OUT / "lower_layer_forward_registration_01.json", archive.FIXTURE_SHA)
    cases = read(checked(origin))["cases"]
    inputs = {task: {name: cases[task][name] for name in ("checkpoint", "metadata", "model")}
              for task in ("3class", "4class")}
    vendor = archive.sealed(k3.OLD / "vendor.zip", k3.VENDOR_SHA)
    manifest = bind(SAMPLES / "sample_manifest.json")
    samples = {}
    for item in read(checked(manifest)):
        name = item["name"]
        if item["ok"] and name.startswith("4-class/4-class/train/"):
            category = name.split("/")[-2]
            local = Path(item["local"]).resolve(strict=True)
            require(local.is_relative_to(SAMPLES.resolve()) and local.stat().st_size == item["bytes"]
                    and category in CLASSES and category not in samples, "Unexpected archived TRAIN sample")
            samples[category] = bind(local)
    require(set(samples) == set(CLASSES), "One archived visual TRAIN sample per K4 class is required")
    return dict(schema=SCHEMA, status="locked_before_candidate_feature_computation", source=bind(__file__),
                encoder=bind(regional_latency.__file__), k3_timing=timing, k4_early_transfer=k4_transfer,
                original_cases=origin, models=inputs, vendor=vendor, archived_sample_manifest=manifest, samples=samples,
                experiment="Interleave original latency-bin ranks over fixed 3x3 regions and two polarities. "
                           "Keep the exact global count of newly emitted events per bin, the final S1 support, "
                           "and within-region ordinal priority. Check first-five Conv3 changes and final "
                           "wave equality with exact protected checkpoints and frozen physical thresholds.",
                dry_scope="Local CPU mechanism only. K4 uses four archived visual TRAIN samples; K3 uses the "
                          "one common cow image. Repeat with a fixed artificial 92% non-gray-pixel mask, "
                          "and include a blank control. Synthetic masks are an encoder stress test.",
                no_visual_quality_or_fit_claim=True, human_data_read=False, held_outcomes_read=False,
                new_native_paths=0, gpu_submitted=False)


def perturb(image, seed):
    from PIL import Image

    gray = np.asarray(image.convert("L"), dtype=np.uint8).copy()
    visible = np.flatnonzero(gray.ravel() != 127)
    chosen = np.random.default_rng(seed).choice(visible, size=round(.92 * len(visible)), replace=False)
    gray.ravel()[chosen] = 127
    return Image.fromarray(gray)


def run(digest):
    ref = bind(PLAN)
    lock = read(checked(ref))
    require(ref["sha256"] == digest and lock == registration() and not REPORT.exists(), "Use the unchanged plan once")
    start, wall = process_time(), perf_counter()
    with TemporaryDirectory(dir=OUT, prefix="encoder-vendor-") as name:
        vendor = Path(name).resolve()
        with ZipFile(checked(lock["vendor"])) as zipped:
            require(all((vendor / member).resolve().is_relative_to(vendor) for member in zipped.namelist()),
                    "Unsafe archived vendor member")
            zipped.extractall(vendor)
        sys.path.insert(0, str(vendor))
        import torch
        import SpykeTorch
        from PIL import Image
        from vision.checkpoints import state_sha256
        from vision.frozen_cases import SharedFrozenExtractor, restore_learned_case
        from vision.model import first_crossing_events
        from vision.preprocessing import S1Transform

        require(Path(SpykeTorch.__file__).resolve().is_relative_to(vendor), "Import must use the exact archived vendor")
        torch.set_num_threads(1)
        transform = S1Transform("gray_background", timesteps=30)
        reports = {}
        for task, model_refs in lock["models"].items():
            model, identity = restore_learned_case(checked(model_refs["checkpoint"]), checked(model_refs["metadata"]),
                task, "cpu", expected_metadata_sha256=model_refs["metadata"]["sha256"])
            require(identity == model_refs["model"], "Exact protected weight or activation differs")
            activation = SharedFrozenExtractor.activation_signature(model)
            rows = []
            category_set = ("cow",) if task == "3class" else CLASSES
            views = [("blank", "none", Image.new("L", (256, 256), 127))]
            for index, category in enumerate(category_set):
                with Image.open(checked(lock["samples"][category])) as original:
                    image = original.convert("L")
                require(image.size == (256,256), "Archived visual image geometry differs")
                views += [("clean", category, image), ("artificial_92", category, perturb(image, index))]
            with torch.inference_mode():
                for view, category, image in views:
                    reference = transform(image)
                    candidate = regional_latency.regional_first_spikes(reference)
                    require(torch.equal(reference[-1], candidate[-1])
                            and torch.equal(reference.flatten(1).sum(1), candidate.flatten(1).sum(1)),
                            "The fixed S1 spike budget changed")
                    moved = int(((reference.sum(0) != candidate.sum(0))).sum())
                    raw, reference_wave, _ = model.intermediate(reference)[3]
                    final_reference = raw[-1].clone()
                    early_ref = first_crossing_events(reference_wave[:5]).sum(dim=0)
                    late_ref = first_crossing_events(reference_wave).sum(dim=0)
                    raw, alternative_wave, _ = model.intermediate(candidate)[3]
                    early_alt = first_crossing_events(alternative_wave[:5]).sum(dim=0)
                    late_alt = first_crossing_events(alternative_wave).sum(dim=0)
                    require(torch.equal(final_reference, raw[-1]) and torch.equal(reference_wave[-1], alternative_wave[-1]),
                            "Final Conv3 state changed on identical final S1 support")
                    if view == "blank":
                        require(moved == 0 and int(reference[-1].sum()) == int(early_alt.sum()) == 0,
                                "The blank control acquired activity")
                    rows.append(dict(view=view, category=category, s1_support=int(reference[-1].sum()),
                        s1_moved=moved, early_Conv3_events=[int(early_ref.sum()),int(early_alt.sum())],
                        changed_early_spatial_events=int((early_ref != early_alt).sum()),
                        changed_full_first_event_support=int((late_ref != late_alt).sum()), final_Conv3_bit_exact=True))
            require(state_sha256(model) == identity["parameter_sha256"]
                    and SharedFrozenExtractor.activation_signature(model) == activation, "Frozen vision parameters changed")
            reports[task] = dict(rows=rows, n_by_view=dict(Counter(r["view"] for r in rows)),
                                 active_altered_rows=sum(row["changed_early_spatial_events"] > 0 for row in rows))
    return save_new(REPORT, dict(schema=SCHEMA,status="local_mechanism_checked",registration=ref, tasks=reports,
        ready_for_registered_visual_TRAIN_comparison=all(v["active_altered_rows"] > 0 for v in reports.values()),
        runtime_torch=str(torch.__version__), human_outcomes_read=False, held_outcomes_read=False, new_native_paths=0,
        gpu_submitted=False, fit_accepted=False, actual_process_seconds=process_time()-start,
        wall_seconds=perf_counter()-wall, recorded_at=now()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "run"))
    parser.add_argument("--digest")
    args = parser.parse_args()
    print(save_new(PLAN, registration()) if args.action == "register" else run(args.digest))
