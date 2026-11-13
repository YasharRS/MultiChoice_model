"""Replay the staged S1 support mask on the original screen JPEGs without human outcomes."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from PIL import Image
from scipy.ndimage import convolve
import torch

from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.prepare_goal47_regional_rates import OUT, WORK, bind, checked, read, require
from vision.local_contrast_support import MIN_CONTRAST, MIN_NEIGHBORS, WINDOW, supported_contrast


def audit_task(task, part):
    source = WORK / "pooled_human_fit_20261112_v39" / f"k{task[0]}_frozen_clip_features_01/features_manifest.json"
    pixels = read(source)["pixel_manifest"]
    indices = set(part["screen_indices"])
    fixture = {row["index"]: row for row in read(checked(part["fixture"]))["rows"] if row["index"] in indices}
    originals = read(checked(pixels))
    require(originals["status"] == "original_JPEGs_verified" and originals["version"] == 32,
            "Expected the recorded presented JPEG dataset version")
    rows = [row for row in originals["rows"] if row["index"] in indices]
    require(len(rows) == len(indices) and {row["index"] for row in rows} == indices,
            "Need exactly the original screen JPEGs")
    results = defaultdict(list)
    kernel = np.ones((WINDOW, WINDOW), dtype=np.uint8)
    for row in rows:
        reference = fixture[row["index"]]
        require(row["sha256"] == reference["jpeg_sha256"]
                and all(row[key] == reference[key] for key in ("label", "noise_level", "source_id")),
                "Presented stimulus differs from the frozen fixture")
        with Image.open(checked(row)) as image:
            original = torch.from_numpy(np.array(image.convert("L"), copy=True)).to(torch.float32)[None, None]
        original = original.div(255.).mul(255.)
        candidate = supported_contrast(original)
        image = original[0, 0].numpy()
        visible = (abs(image - 127.) >= MIN_CONTRAST)
        keep = convolve(visible.astype(np.uint8), kernel, mode="constant", cval=0) >= MIN_NEIGHBORS
        np.testing.assert_array_equal(candidate[0, 0].numpy(), np.where(keep, image, 127.))
        count = int(visible.sum())
        kept = int((visible & keep).sum())
        require(count > 0, "No original contrast on a presented screen image")
        results[row["noise_level"]].append((count, kept))

    by_noise = {}
    for noise, counts in sorted(results.items()):
        fraction = [kept / count for count, kept in counts]
        by_noise[str(noise)] = dict(images=len(fraction), median_fraction_retained=float(np.median(fraction)),
                                  min_fraction_retained=min(fraction), max_fraction_retained=max(fraction),
                                  no_contrast_remaining=sum(kept == 0 for _, kept in counts))
    return dict(images=len(rows), pixels=pixels, by_noise=by_noise)


def run(output):
    output = output.resolve()
    require(output.parent == OUT.resolve() and not output.exists(), "Use a new work-local receipt")
    start, cpu = perf_counter(), process_time()
    panel_ref = bind(OUT / "panel_01.json")
    panel = read(checked(panel_ref))
    registration = bind(OUT / "local_contrast_support_registration_01.json")
    expected = read(checked(registration))
    encoder = bind(Path(supported_contrast.__code__.co_filename))
    require(expected["encoder"] == encoder and expected["panel"] == panel_ref,
            "The pixel check must use the exact staged candidate and screen")
    with reserve(WORK / "cpu_fit_slots", timeout=30):
        torch.set_num_threads(1)
        result = {task: audit_task(task, part) for task, part in panel["tasks"].items()}
        blank = torch.full((1, 1, 12, 12), 127., dtype=torch.float32)
        require(torch.equal(blank, supported_contrast(blank)), "Blank image changed")
    return save_new(output, dict(schema="goal48_support_pixel_sanity_v1", status="verified_pixels_only",
        source=bind(__file__), candidate_registration=registration, panel=panel_ref, encoder=encoder,
        exact_JPEG_and_independent_mask_replay=True, blank_gray_unchanged=True, changed_pixels_to_gray_only=True,
        describes_S1_pixels_before_DoG=True, describes_Conv3_or_behavior=False, human_outcomes_read=False,
        held_outcomes_read=False, new_native_paths=0, tasks=result,
        process_seconds=process_time()-cpu, wall_seconds=perf_counter()-start, recorded_at=now()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output))
