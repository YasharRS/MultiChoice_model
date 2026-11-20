"""Replay every original noisy TEST stimulus through its pinned frozen K8 SNN."""
from argparse import ArgumentParser
import ast
from base64 import b64decode
from hashlib import sha256, file_digest
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import sys
import time
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SIBLING = ROOT.parent / "Multi Alternative Decision-Making"
ARCHIVE = ROOT / "work/joint_conv3_wang_20261114_v3"
DATA = ROOT / "work/conv3_stdp_validated_selectivity/eth_animal_v32"


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path, value):
    partial = path.with_suffix(path.suffix + ".partial")
    partial.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    partial.replace(path)


def pinned_source(task):
    directory = ARCHIVE / "extraction" / task
    job, = read(directory / "jobs.json")["jobs"]
    notebook = directory / "extract.ipynb"
    assert digest(notebook) == job["notebook_sha256"]
    cells = [c for c in read(notebook)["cells"] if c["cell_type"] == "code"]
    code = "\n".join("".join(c["source"]) if isinstance(c["source"], list) else c["source"] for c in cells)
    packages = HERE / "pinned_packages" / task
    for label in ("SOURCE", "VENDOR"):
        line, = [s for s in code.splitlines() if s.startswith(label + " = ")]
        payload = b64decode(ast.literal_eval(line.partition(" = ")[2]), validate=True)
        assert sha256(payload).hexdigest() == job[label.lower() + "_sha256"]
        with ZipFile(BytesIO(payload)) as archive:
            for name in archive.namelist():
                part = PurePosixPath(name)
                assert not part.is_absolute() and ".." not in part.parts and "\\" not in name and ":" not in name
                if part.parts[0] not in ("vision", "SpykeTorch") or part.suffix != ".py":
                    continue
                target = packages.joinpath(*part.parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                content = archive.read(name)
                if target.exists():
                    assert target.read_bytes() == content
                else:
                    target.write_bytes(content)
    sys.path.insert(0, str(packages))
    return job


def checkpoint_paths(task, manifest):
    base = SIBLING / "work/kaggle_parallel_vision"
    if task == "3class":
        folder = "20261031t201300z-multiwinner-snn"
        weight_folder = "t11-confidence-r10-20261116t094826z-yshahir"
    else:
        folder = "20261031t201300z-multiwinner-4c-snn"
        weight_folder = "joint-c3w-4class-w0-20261114t094630z"
    spec = manifest["checkpoint"]
    inventory = base / folder / "artifact_inventory" / f"snn-{task[0]}c-k8teach.json"
    metadata, = [Path(f["local_path"]) for f in read(inventory)["files"]
                 if f.get("sha256") == spec["checkpoint_metadata_sha256"]]
    weight = base / weight_folder / "input_weights" / task / ("checkpoint-" + spec["checkpoint_sha256"] + ".net")
    assert digest(weight) == spec["checkpoint_sha256"]
    assert digest(metadata) == spec["checkpoint_metadata_sha256"]
    return weight, metadata


def run(task, limit, threads):
    job = pinned_source(task)
    import torch
    from PIL import Image
    from vision.checkpoints import state_sha256
    from vision.config import get_task
    from vision.frozen_cases import SharedFrozenExtractor, restore_learned_case
    from vision.preprocessing import S1Transform

    torch.set_num_threads(threads)
    torch.backends.mkldnn.deterministic = True
    manifest_path = ARCHIVE / "extraction" / f"first_bin_{task}.json"
    assert digest(manifest_path) == job["fixture_sha256"]
    manifest = read(manifest_path)
    rows = manifest["rows"]
    assert len(rows) == {"3class": 540, "4class": 720}[task]
    assert [row["index"] for row in rows] == list(range(len(rows)))
    weight, metadata = checkpoint_paths(task, manifest)
    model, identity = restore_learned_case(weight, metadata, task, "cpu",
        expected_metadata_sha256=manifest["checkpoint"]["checkpoint_metadata_sha256"])
    assert identity == manifest["checkpoint"]
    activation = SharedFrozenExtractor.activation_signature(model)
    transform = S1Transform("gray_background")
    assert not model.extract_conv3(transform(Image.new("L", (256, 256), 127))).events.any().item()
    reference_path = ARCHIVE / f"conv3_first_bin_{task}.npz"
    with np.load(reference_path, allow_pickle=False) as archive:
        reference = archive["first_bin"]
        assert archive["manifest_sha256"].item() == digest(manifest_path)
        assert archive["checkpoint_sha256"].item() == identity["checkpoint_sha256"]
    base = DATA / get_task(task).data_subdir / "test_noisy"
    selected = rows if limit is None else rows[:limit]
    result = np.empty((len(selected), 90000), dtype=np.uint8)
    time_bins = torch.arange(1, 31, dtype=torch.uint8).reshape(30, 1, 1, 1)
    started = time.monotonic()
    mismatched_rows, mismatched_cells = [], 0
    for index, row in enumerate(selected):
        path = base / row["relative_path"]
        assert digest(path) == row["image_sha256"], f"Original image changed: {path}"
        with Image.open(path) as image:
            spikes = transform(image)
        events = model.extract_conv3(spikes).events
        assert tuple(events.shape) == (30, 400, 15, 15) and events.dtype == torch.uint8
        assert int(events.sum(0).max()) <= 1
        result[index] = (events * time_bins).amax(0).reshape(-1).numpy()
        differences = int(np.count_nonzero(result[index] != reference[index]))
        if differences:
            mismatched_rows.append(index)
            mismatched_cells += differences
        if (index + 1) % 25 == 0 or index + 1 == len(selected):
            progress = dict(task=task, stage="replaying_all_original_test_images", done=index + 1,
                            total=len(selected), elapsed_s=round(time.monotonic()-started, 2),
                            archive_mismatched_rows=len(mismatched_rows), archive_mismatched_cells=mismatched_cells)
            write(HERE / f"replay_progress_{task}.json", progress)
            print(json.dumps(progress), flush=True)
    assert state_sha256(model) == identity["parameter_sha256"]
    assert SharedFrozenExtractor.activation_signature(model) == activation
    if limit is None:
        output = HERE / f"replayed_first_bin_{task}.npz"
        with output.open("wb") as stream:
            np.savez_compressed(stream, first_bin=result, index=np.arange(len(rows)),
                geometry=np.array([30, 400, 15, 15]), manifest_sha256=digest(manifest_path),
                checkpoint_sha256=identity["checkpoint_sha256"], activation_sha256=identity["activation_sha256"])
        receipt = dict(schema="all_noisy_test_frozen_conv3_replay_v1", status="complete_verified",
            task=task, image_count=len(rows), levels=sorted({row["noise"] for row in rows}),
            identity=identity, all_original_image_sha256_verified=True, all_90000_neurons_exported=True,
            frozen_parameters_and_activation_unchanged=True, snn_training=False,
            manifest=str(manifest_path), manifest_sha256=digest(manifest_path),
            output=str(output), output_sha256=digest(output), checkpoint_path=str(weight), metadata_path=str(metadata),
            prior_gpu_cache=str(reference_path), prior_gpu_cache_sha256=digest(reference_path),
            exact_gpu_cache_parity=mismatched_cells==0, gpu_cache_mismatched_rows=mismatched_rows,
            gpu_cache_mismatched_cells=mismatched_cells, code_sha256=digest(__file__),
            source_sha256=job["source_sha256"], vendor_sha256=job["vendor_sha256"],
            backend=dict(torch=torch.__version__, device="cpu", threads=threads), elapsed_s=time.monotonic()-started)
        write(HERE / f"replay_receipt_{task}.json", receipt)
        print(json.dumps({k:receipt[k] for k in ("task","status","image_count","exact_gpu_cache_parity","elapsed_s")}),flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=("3class", "4class"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--threads", default=2, type=int)
    options = parser.parse_args()
    run(options.task, options.limit, options.threads)
