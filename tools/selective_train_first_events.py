"""Extract and verify frozen visual-TRAIN Conv3 first-event presence statistics."""

from argparse import ArgumentParser
import base64
from hashlib import file_digest, sha256
from io import BytesIO
import json
from pathlib import Path
import sys
import time
from zipfile import ZipFile
import zlib

import numpy as np


TASKS = {"3class": 6732, "4class": 8976}
LEVELS = (0., .68, .74, .80, .86, .92)
GEOMETRY = (30, 400, 15, 15)
MANIFEST_SCHEMA = "selective_visual_train_presence_manifest_v1"
REPORT_SCHEMA = "selective_visual_train_presence_gpu_v1"
CACHE_SCHEMA = "selective_visual_train_presence_v1"
REPORT_NAME = "spatial_extraction_report.zip"


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path, expected=None):
    payload = Path(path).read_bytes()
    if expected is not None and sha256(payload).hexdigest() != expected:
        raise ValueError(f"Pinned bytes differ: {path}")
    return json.loads(payload)


def json_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def fingerprint(value):
    return sha256(json_bytes(value)).hexdigest()


def pooled_digest(counts):
    return sha256(np.ascontiguousarray(counts, dtype="<u2").tobytes()).hexdigest()


def row_receipt(index, source, label, noise, audit, counts):
    return fingerprint([index, source, label, noise, audit, pooled_digest(counts)])


def shard_of(source, count):
    return int.from_bytes(sha256(source.encode()).digest()[:8], "little") % count


def source_rows(manifest, shard, count):
    return [index for index, (source, _, _) in enumerate(manifest["sources"])
            if shard_of(source, count) == shard]


def manifest_layout(manifest):
    task = manifest["task"]
    if (manifest["schema"] != MANIFEST_SCHEMA or task not in TASKS or manifest["split"] != "train_augmented"
            or tuple(manifest["levels"]) != LEVELS or len(manifest["row_hashes"]) != TASKS[task]
            or len(manifest["sources"]) * len(LEVELS) != TASKS[task]):
        raise ValueError("Expected all original visual train_augmented rows")
    objects, labels, channels = manifest["objects"], manifest["object_labels"], manifest["channels"]
    if (not objects or objects != sorted(set(objects)) or len(objects) != len(labels)
            or channels != sorted(set(channels)) or not channels or any(not 0 <= c < GEOMETRY[1] for c in channels)):
        raise ValueError("Invalid pinned TRAIN object or prior-channel order")
    sources = manifest["sources"]
    if (len({source for source, _, _ in sources}) != len(sources)
            or any(not 0 <= group < len(objects) or labels[group] != label
                   or source.rsplit("-", 2)[0] != objects[group] for source, label, group in sources)):
        raise ValueError("TRAIN source and physical-object membership differ")
    return np.asarray(channels), (len(objects), len(LEVELS), len(channels) * 225)


def write_bytes(path, payload):
    if path.is_file():
        if path.read_bytes() != payload:
            raise ValueError(f"Refusing to rebind existing extraction input: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_bytes(payload)
    temporary.replace(path)


def fixture(source_run, pool_file, task):
    from behavioral.research.selective_wang_prepare import _prior_pools

    activity = read(pool_file)
    selected = activity["tasks"][task]
    proof_path = Path(selected["archive"]["path"])
    proof_hash = selected["archive"]["sha256"]
    proof = read(proof_path, proof_hash)
    old_root = source_run / "extraction"
    old_bundle = old_root / task
    old_job, = read(old_bundle / "jobs.json")["jobs"]
    old_fixture = read(old_root / f"first_bin_{task}.json", old_job["fixture_sha256"])
    checkpoint = proof["cases"]["trained"]
    noisy_rows = proof["splits"]["test_noisy"]["samples_sha256"]
    if (proof["task"] != task or proof["status"] != "verified" or old_fixture["task"] != task
            or old_fixture["checkpoint"] != checkpoint or old_fixture["rows_sha256"] != noisy_rows
            or old_fixture["archive_proof_sha256"] != proof_hash):
        raise ValueError("The verified frozen archive differs from the exact prior Conv3 extraction")
    original_job, = read(proof["jobs_manifest"], proof["jobs_manifest_sha256"])["jobs"]
    if (original_job["tasks"] != [task] or original_job["preprocessing"] != "gray_background"
            or original_job["trained_case"] != old_fixture["checkpoint_job"]
            or original_job["expected_input_versions"]["eth-animal"] != old_fixture["dataset"]
            or original_job["snn_training"] is not False or original_job["human_data_uploaded"] is not False):
        raise ValueError("Original TRAIN job is not the same frozen visual case")

    priors, pool_hash, combinations_hash = _prior_pools(pool_file, task, checkpoint, proof_hash, noisy_rows)
    channels = np.unique(np.concatenate(priors) // 225)
    spec = proof["splits"]["train_augmented"]
    train = read(spec["samples_path"], spec["samples_sha256"])
    if len(train) != TASKS[task] or spec["n"] != len(train) or [r["row_index"] for r in train] != list(range(len(train))):
        raise ValueError("Unexpected original TRAIN row coverage")
    canonical = [(r["source_id"], r["label"]) for r in train[::len(LEVELS)]]
    if len(canonical) != original_job["expected_train_sources"]:
        raise ValueError("Unexpected canonical TRAIN source count")
    object_ids = sorted({name.rsplit("-", 2)[0] for name, _ in canonical})
    object_index = {name: index for index, name in enumerate(object_ids)}
    source_map = [[name, label, object_index[name.rsplit("-", 2)[0]]] for name, label in canonical]
    labels_by_object = {group: label for _, label, group in source_map}
    for i, row in enumerate(train):
        index, level = divmod(i, len(LEVELS))
        source, label, _ = source_map[index]
        info = row["input"]
        if (row["split"] != "train_augmented" or row["canonical_index"] != index or row["noise_level"] != LEVELS[level]
                or (row["source_id"], row["label"]) != (source, label)
                or info["kind"] != "generated_visual_TRAIN" or info["source_id"] != source):
            raise ValueError("Original TRAIN augmentation identity differs")

    receipts = [None] * len(train)
    aggregate = np.zeros((len(object_ids), len(LEVELS), len(channels)), dtype=np.uint32)
    compare = ("split", "source_id", "label", "noise_level", "canonical_index", "input")
    for chunk in proof["chunks"]:
        metadata = read(chunk["rows_path"], chunk["rows_sha256"])
        subset = [(offset, row) for offset, row in enumerate(metadata) if row["split"] == "train_augmented"]
        if not subset:
            continue
        path = Path(chunk["array_path"])
        if digest(path) != chunk["sha256"]:
            raise ValueError("A pinned archive feature chunk changed")
        with np.load(path, allow_pickle=False) as data:
            counts = data["trained__global_sum"]
        if counts.dtype != np.uint16 or counts.shape != (len(metadata), 30, 400):
            raise ValueError("Archived counts differ from Conv3 geometry")
        for offset, row in subset:
            i = row["row_index"]
            if receipts[i] is not None or any(row[field] != train[i][field] for field in compare):
                raise ValueError("Original TRAIN row differs between archived receipts")
            receipts[i] = row_receipt(i, row["source_id"], row["label"], row["noise_level"], row["input"], counts[offset])
            index, level = divmod(i, len(LEVELS))
            aggregate[source_map[index][2], level] += counts[offset][:, channels].sum(axis=0, dtype=np.uint32)
    if any(item is None for item in receipts):
        raise ValueError("Incomplete original TRAIN first-bin parity receipts")
    manifest = dict(schema=MANIFEST_SCHEMA, split="train_augmented", task=task, levels=list(LEVELS),
                    classes=checkpoint["classes"], checkpoint=checkpoint, checkpoint_job=original_job["trained_case"],
                    dataset=old_fixture["dataset"], archive_proof_sha256=proof_hash,
                    rows_sha256=spec["samples_sha256"], pool_sha256=pool_hash, combinations_sha256=combinations_hash,
                    train_sources_digest=original_job["train_sources_digest"], objects=object_ids,
                    object_labels=[labels_by_object[i] for i in range(len(object_ids))], sources=source_map,
                    channels=channels.tolist(), row_hashes=receipts, pooled_totals=aggregate.tolist())
    manifest_layout(manifest)
    return manifest, old_bundle, old_job


def _decode_notebook_source(path, job):
    from ast import literal_eval

    code = "".join(read(path, job["notebook_sha256"])["cells"][0]["source"])
    payload = {}
    for key, field in (("SOURCE", "source_sha256"), ("VENDOR", "vendor_sha256")):
        line, = (item for item in code.splitlines() if item.startswith(key + " = "))
        decoded = base64.b64decode(literal_eval(line.partition(" = ")[2]), validate=True)
        if sha256(decoded).hexdigest() != job[field]:
            raise ValueError(f"Exact frozen {key} package changed")
        payload[key] = decoded
    return payload


def prepare(workspace, source_run, pool_file, out, task, *, account=None):
    from tools.kaggle_parallel_vision import prepare_job

    if out.is_relative_to(source_run) or source_run.is_relative_to(out):
        raise ValueError("TRAIN extraction needs a separate run directory")
    sys.path.insert(0, str(workspace / "tools"))
    from joint_fit_gpu import ACCOUNTS
    from joint_fit_spatial_gpu import REMOTE

    manifest, old, previous = fixture(source_run, pool_file, task)
    path = out / f"first_bin_{task}.json"
    manifest_payload = json_bytes(manifest) + b"\n"
    write_bytes(path, manifest_payload)
    content = _decode_notebook_source(old / "extract.ipynb", previous)
    content.update(WORKER=Path(__file__).read_bytes(), MANIFEST=manifest_payload)
    notebook_code = [f"TASK = {task!r}"]
    hashes = {}
    for name, value in content.items():
        source = zlib.compress(value, level=9) if name == "MANIFEST" else value
        hashes[name] = sha256(value).hexdigest()
        notebook_code.extend((f"{name} = {base64.b64encode(source).decode()!r}", f"{name}_HASH = {hashes[name]!r}"))
    remainder = REMOTE.replace("joint_conv3_first_bins_gpu_v1", REPORT_SCHEMA).replace("timeout=1800", "timeout=3600")
    code = "\n".join(notebook_code) + "\n" + remainder
    compile(code, "selective_train_first_events.ipynb", "exec")
    notebook = dict(nbformat=4, nbformat_minor=5,
                    metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3")),
                    cells=[dict(cell_type="code", id="train-conv3", metadata={}, outputs=[], execution_count=None,
                                source=code)])
    bundle = out / task
    notebook_path = bundle / "extract.ipynb"
    encoded = json_bytes(notebook) + b"\n"
    if len(encoded) >= 950_000:
        raise ValueError("Private extraction notebook exceeds the prior verified source limit")
    write_bytes(notebook_path, encoded)
    old_metadata = read(old / "kernel-metadata.json")
    run_id = f"selective-train-first-events-{task[0]}c-{hashes['MANIFEST'][:8]}-{hashes['WORKER'][:6]}"
    account = previous["account"] if account is None else account
    if account not in ACCOUNTS:
        raise ValueError("Unsupported account for the private TRAIN replay")
    slug = f"{account}/{run_id}"
    if not (old_metadata["is_private"] and old_metadata["enable_gpu"] and not old_metadata["enable_internet"]):
        raise ValueError("Archived GPU extraction metadata has changed its read-only visibility")
    metadata = dict(old_metadata, id=slug, title=run_id, code_file=notebook_path.name)
    write_bytes(bundle / "kernel-metadata.json", json_bytes(metadata) + b"\n")
    job = dict(previous, job=run_id, run_id=run_id, directory=str(bundle), kernel_slug=slug,
               account=account, profile=ACCOUNTS[account],
               stage="selective_visual_train_first_events", notebook_sha256=digest(notebook_path),
               fixture_sha256=hashes["MANIFEST"], worker_sha256=hashes["WORKER"])
    job["planned_source_fingerprint"] = prepare_job(job)[2]
    write_bytes(bundle / "jobs.json", json_bytes(dict(schema="parallel_vision_jobs_v1", run_id=run_id, jobs=[job])) + b"\n")
    return dict(task=task, job=slug, rows=len(manifest["row_hashes"]), objects=len(manifest["objects"]),
                neurons=225 * len(manifest["channels"]), notebook_bytes=len(encoded), fixture_sha256=hashes["MANIFEST"])


def original_data_root(input_root=Path("/kaggle/input")):
    """Use the visual data mount and leave weights to the exact kernel input."""
    paths = (input_root / "datasets/yasharrs/eth-animal", input_root / "eth-animal")
    data = next((path for path in paths if path.is_dir()), None)
    if data is None:
        raise FileNotFoundError("Pinned eth-animal dataset mount is missing")
    return data


def extract(manifest_path, output, device, shard, shards):
    import torch
    from PIL import Image
    from vision.checkpoints import file_sha256, state_sha256
    from vision.config import get_task
    from vision.frozen_case_cache import bind_input, training_input
    from vision.frozen_cases import SharedFrozenExtractor, restore_learned_case
    from vision.preprocessing import S1Transform
    from vision.research_training import training_sources

    manifest = read(manifest_path)
    channels, shape = manifest_layout(manifest)
    if not 0 <= shard < shards <= 2 or not device.startswith("cuda:") or not torch.cuda.is_available():
        raise ValueError("A valid CUDA TRAIN extraction shard is required")
    target = torch.device(device)
    torch.cuda.set_device(target)
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    task = manifest["task"]
    data = original_data_root()
    canonical = training_sources(data, get_task(task))
    sources = [[r["source_id"], r["label"], file_sha256(r["path"]), file_sha256(r["mask"])] for r in canonical]
    if (fingerprint(sorted(sources)) != manifest["train_sources_digest"]
            or [row[:2] for row in sources] != [row[:2] for row in manifest["sources"]]):
        raise ValueError("Exact original TRAIN sources, masks or view ordering changed")
    job = manifest["checkpoint_job"]
    weights = bind_input("/kaggle/input", "best.net", job["weight_sha256"])
    metadata = bind_input("/kaggle/input", "best.json", job["metadata_sha256"])
    model, identity = restore_learned_case(weights, metadata, task, device,
                                           expected_metadata_sha256=job["metadata_sha256"])
    if identity != manifest["checkpoint"]:
        raise ValueError("Frozen original TRAIN checkpoint, weights or thresholds differ")
    activation = SharedFrozenExtractor.activation_signature(model)
    transform = S1Transform("gray_background")
    start = time.monotonic()
    active = np.zeros(shape, dtype=np.uint16)
    n_images = np.zeros(shape[:2], dtype=np.uint16)
    indices = []
    selected = source_rows(manifest, shard, shards)
    with torch.inference_mode():
        if model.extract_conv3(transform(Image.new("L", (256, 256), 127)).to(target)).events.any().item():
            raise ValueError("Gray blank generated a Conv3 event")
        for source_index in selected:
            row = canonical[source_index]
            source, label, group = manifest["sources"][source_index]
            for level, noise in enumerate(LEVELS):
                index = source_index * len(LEVELS) + level
                spikes, audit = training_input(row, noise, transform)
                events = model.extract_conv3(spikes.to(target)).events
                if tuple(events.shape) != GEOMETRY or events.dtype != torch.uint8:
                    raise ValueError("Unexpected train_augmented Conv3 first-event geometry")
                presence = events.sum(dim=0, dtype=torch.int16)
                if presence.max().item() > 1:
                    raise ValueError("A physical TRAIN neuron fired more than once")
                pooled = events.sum(dim=(-1, -2), dtype=torch.int16).cpu().numpy()
                if row_receipt(index, source, label, noise, audit, pooled) != manifest["row_hashes"][index]:
                    raise ValueError(f"Exact TRAIN corruption or archived pooled parity failed for row {index}")
                active[group, level] += presence.cpu().numpy()[channels].reshape(-1).astype(np.uint16)
                n_images[group, level] += 1
                indices.append(index)
                if len(indices) % 300 == 0:
                    print(json.dumps(dict(task=task, shard=shard, checked=len(indices), total=len(selected) * len(LEVELS))),
                          flush=True)
    if state_sha256(model) != identity["parameter_sha256"] or SharedFrozenExtractor.activation_signature(model) != activation:
        raise ValueError("Frozen weights or thresholds changed during TRAIN extraction")
    with output.open("xb") as stream:
        np.savez_compressed(stream, manifest_sha256=digest(manifest_path), task=task, shard=shard, shards=shards,
                            indices=np.asarray(indices, dtype=np.int64), active=active, n_images=n_images,
                            gpu=torch.cuda.get_device_name(target), elapsed_s=time.monotonic() - start)


def collect(out, task):
    bundle = out / task
    jobs_path = bundle / "jobs.json"
    job, = read(jobs_path)["jobs"]
    state = read(bundle / "deployment.json")["jobs"][job["job"]]
    official = read(bundle / "server.json")
    server, = official["jobs"]
    if (state["status"] != "COMPLETE" or state["download_status"] != "downloaded"
            or state["ref"] != job["kernel_slug"] or state["version_number"] != job["expected_version_number"]
            or official["schema"] != "official_private_GPU_exact_submission_review_v1" or official["status"] != "verified"
            or official["jobs_manifest_sha256"] != digest(jobs_path)
            or server["source_fingerprint"] != job["planned_source_fingerprint"] or server["ref"] != state["ref"]
            or server["version"] != state["version_number"] or server["is_private"] is not True
            or server["enable_gpu"] is not True or server["requested_machine"] != "NvidiaTeslaT4"):
        raise ValueError("Collection requires the exact verified private GPU version and downloaded outputs")
    report, = (item for item in state["downloads"] if Path(item["path"]).name == REPORT_NAME)
    if digest(report["path"]) != report["sha256"]:
        raise ValueError("Downloaded TRAIN report differs from its official receipt")
    manifest_path = out / f"first_bin_{task}.json"
    manifest = read(manifest_path, job["fixture_sha256"])
    channels, shape = manifest_layout(manifest)
    with ZipFile(report["path"]) as zip_file:
        receipt = json.loads(zip_file.read("receipt.json"))
        shards = receipt["n_cuda_shards"]
        hashes = {"manifest_sha256": job["fixture_sha256"], **{key: job[key] for key in (
            "source_sha256", "vendor_sha256", "worker_sha256")}}
        expected = {f"shard{i}.npz" for i in range(shards)}
        if (receipt["schema"] != REPORT_SCHEMA or receipt["status"] != "complete" or receipt["task"] != task
                or receipt["human_data_uploaded"] is not False or receipt["snn_training"] is not False
                or any(receipt[key] != value for key, value in hashes.items()) or not 1 <= shards <= 2
                or len(receipt["gpus"]) != shards or any("T4" not in gpu for gpu in receipt["gpus"])
                or set(receipt["parts"]) != expected or sorted(zip_file.namelist()) != sorted(expected | {"receipt.json"})):
            raise ValueError("GPU TRAIN report does not match the pinned visual-only job")
        active = np.zeros(shape, dtype=np.uint16)
        n_images = np.zeros(shape[:2], dtype=np.uint16)
        for i in range(shards):
            name = f"shard{i}.npz"
            payload = zip_file.read(name)
            if sha256(payload).hexdigest() != receipt["parts"][name]:
                raise ValueError("Downloaded TRAIN statistics differ from the reported shard hash")
            sources = source_rows(manifest, i, shards)
            indices = [source * len(LEVELS) + level for source in sources for level in range(len(LEVELS))]
            exposures = np.bincount([manifest["sources"][source][2] for source in sources], minlength=shape[0])
            with np.load(BytesIO(payload), allow_pickle=False) as part:
                if (part["manifest_sha256"].item() != job["fixture_sha256"] or part["task"].item() != task
                        or part["shard"].item() != i or part["shards"].item() != shards
                        or part["gpu"].item() != receipt["gpus"][i] or not np.array_equal(part["indices"], indices)
                        or part["active"].shape != shape or part["active"].dtype != np.uint16
                        or part["n_images"].shape != shape[:2] or part["n_images"].dtype != np.uint16
                        or not np.all(part["n_images"] == exposures[:, None])
                        or np.any(part["active"] > part["n_images"][:, :, None])):
                    raise ValueError("TRAIN shard coverage/first-event counts differ from exact source support")
                active += part["active"]
                n_images += part["n_images"]
    reconstructed = active.reshape(*shape[:2], len(channels), 225).sum(axis=-1, dtype=np.uint32)
    if n_images.sum(dtype=np.uint64) != TASKS[task] or not np.array_equal(reconstructed, manifest["pooled_totals"]):
        raise ValueError("Collected TRAIN counts fail independent archived channel conservation")
    output = out / f"conv3_train_presence_{task}.npz"
    temporary = output.with_suffix(".partial")
    neuron_ids = (channels[:, None] * 225 + np.arange(225)).ravel()
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, schema=CACHE_SCHEMA, task=task, rows_sha256=manifest["rows_sha256"],
                            manifest_sha256=job["fixture_sha256"], checkpoint_sha256=manifest["checkpoint"]["checkpoint_sha256"],
                            pool_sha256=manifest["pool_sha256"], levels=np.asarray(LEVELS), neuron_ids=neuron_ids,
                            objects=np.asarray(manifest["objects"]), labels=np.asarray(manifest["object_labels"]),
                            active=active, n_images=n_images)
    if output.exists() and digest(temporary) != digest(output):
        temporary.unlink()
        raise ValueError("Collected archive differs from its previously frozen version")
    temporary.replace(output)
    final = dict(status="complete_verified", task=task, split=manifest["split"], rows=TASKS[task],
                 output=str(output), output_sha256=digest(output), manifest_sha256=job["fixture_sha256"],
                 report_sha256=report["sha256"], ref=state["ref"], version=state["version_number"],
                 human_data_uploaded=False, snn_training=False, pooled_conservation=True)
    write_bytes(bundle / "assembly.json", json_bytes(final) + b"\n")
    return final


def main():
    cli = ArgumentParser(description=__doc__)
    stages = cli.add_subparsers(dest="action", required=True)
    build = stages.add_parser("prepare")
    build.add_argument("--workspace", type=Path, required=True)
    build.add_argument("--source-run", type=Path, required=True)
    build.add_argument("--pool-file", type=Path, required=True)
    build.add_argument("--account")
    for action in ("prepare", "collect"):
        stage = build if action == "prepare" else stages.add_parser(action)
        stage.add_argument("--out", type=Path, required=True)
        stage.add_argument("--task", choices=TASKS, required=True)
    worker = stages.add_parser("extract")
    worker.add_argument("--manifest", type=Path, required=True)
    worker.add_argument("--output", type=Path, required=True)
    worker.add_argument("--device", required=True)
    worker.add_argument("--shard", type=int, required=True)
    worker.add_argument("--shards", type=int, required=True)
    args = cli.parse_args()
    if args.action == "extract":
        return extract(args.manifest, args.output, args.device, args.shard, args.shards)
    if args.action == "prepare":
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        result = prepare(args.workspace.resolve(), args.source_run.resolve(), args.pool_file.resolve(), args.out.resolve(),
                         args.task, account=args.account)
    else:
        result = collect(args.out.resolve(), args.task)
    print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
