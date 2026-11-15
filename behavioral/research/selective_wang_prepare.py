"""Bind the existing visual and human archives to selective-Wang input schedules."""

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import selective_conv3_pools as pools
from . import selective_wang_calibration as calibration


NOISE_LEVELS = (.68, .74, .80, .86, .92)
PREPARATION_SCHEMA = "selective_conv3_wang_preparation_v2"
METRICS = {"choice_jsd", "accuracy_mae", "DT", "RT", "C"}


@dataclass(frozen=True)
class TaskInputs:
    rows: list
    first_bin: np.ndarray
    baseline: np.ndarray
    human: np.ndarray
    visual_sha256: str
    prior: tuple[np.ndarray, ...]
    identity: dict


def _read_receipt(path):
    payload = path.read_bytes()
    return json.loads(payload), sha256(payload).hexdigest()


def _digest(path):
    with path.open("rb") as stream:
        digest = sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _prior_pools(path, task, checkpoint, archive_sha256, rows_sha256):
    activity, activity_sha256 = _read_receipt(path)
    if activity["schema"] != "conv3_noise_activity_v1" or activity["verified"] is not True:
        raise ValueError("Expected the verified prior-pool activity receipt")
    record = activity["tasks"][task]
    class_names = checkpoint["classes"]
    if (record["classes"] != class_names or record["class_ids"] != {key: i for i, key in enumerate(class_names)}
            or record["archive"]["sha256"] != archive_sha256
            or record["sample_manifests"]["test_noisy"]["sha256"] != rows_sha256
            or any(record[key] != checkpoint[key] for key in (
                "checkpoint_sha256", "checkpoint_metadata_sha256", "channel_threshold_sha256"))):
        raise ValueError("Prior pools refer to a different visual checkpoint or image archive")

    source = activity["combination_source"]
    original_path = Path(source["path"])
    if not original_path.is_file():
        original_path = path.parent / original_path.name
    combination, combination_sha256 = _read_receipt(original_path)
    if combination_sha256 != source["sha256"]:
        raise ValueError("The saved channel-combination source hash changed")
    combination = combination["tasks"][task]
    selected = combination["selected"]["compact"]
    ordered = record["selected_channels"]
    if (combination["classes"] != class_names or combination["archive_sha256"] != archive_sha256
            or combination["checkpoint_sha256"] != checkpoint["checkpoint_sha256"]
            or selected["selection"] != record["selection"] or set(ordered) != set(class_names)):
        raise ValueError("Compact channel combinations do not match the prior-pool record")

    prior = []
    for name in class_names:
        channels = ordered[name]
        if (channels != selected["class_groups"][name]["channels_ranked_from_train"]
                or len(channels) != 16 or len(set(channels)) != 16
                or any(type(i) is not int or not 0 <= i < pools.GEOMETRY[0] for i in channels)):
            raise ValueError(f"Pinned prior channels for {name} are invalid or changed")
        positions = pools.GEOMETRY[1] * pools.GEOMETRY[2]
        prior.append((np.asarray(channels)[:, None] * positions + np.arange(positions)).ravel())
    return tuple(prior), activity_sha256, combination_sha256


def load_task(legacy, data_project, source_run, pool_file, task):
    """Load aligned frozen Conv3, visual comparator and matched human responses."""
    data_project, source_run, pool_file = map(Path, (data_project, source_run, pool_file))
    rows, events, baseline, human, visual_sha = legacy.load_task(data_project, source_run, task, "neuron")
    p = events.provenance
    fixture, fixture_sha256 = _read_receipt(source_run / "extraction" / f"first_bin_{task}.json")
    assembly, assembly_sha256 = _read_receipt(source_run / "extraction" / task / "assembly.json")
    receipt = assembly["receipt"]
    if (fixture["task"] != task or fixture["archive_proof_sha256"] != p["proof_sha256"]
            or fixture["rows_sha256"] != p["rows_sha256"] or fixture["pooled_sha256"] != p["pooled_sha256"]
            or fixture["checkpoint"] != p["checkpoint"]
            or assembly["status"] != "complete_verified" or assembly["task"] != task
            or assembly["result_sha256"] != p["first_bin_cache_sha256"]
            or receipt["schema"] != "joint_conv3_first_bins_gpu_v1" or receipt["status"] != "complete"
            or receipt["manifest_sha256"] != fixture_sha256 or receipt["task"] != task
            or receipt["snn_training"] is not False or receipt["human_data_uploaded"] is not False
            or p["spatial_pooled_parity_rows"] != len(rows)):
        raise ValueError("Spatial event source differs from its verified extraction receipt")
    manifest_order = [(row["index"], row["source_id"], row["label"], row["noise"]) for row in fixture["rows"]]
    archive_order = [(row["row_index"], row["source_id"], row["label"], row["noise_level"]) for row in rows]
    if manifest_order != archive_order or tuple(sorted({row[3] for row in archive_order})) != NOISE_LEVELS:
        raise ValueError("Spatial events differ from the ordered five-noise behavioral stimulus set")

    prior, pool_sha256, combination_sha256 = _prior_pools(
        pool_file, task, p["checkpoint"], p["proof_sha256"], p["rows_sha256"])
    protocol, protocol_sha256 = _read_receipt(data_project / "work/pooled_human_fit_20261101/protocol_01.json")
    names = p["checkpoint"]["classes"]
    if protocol["tasks"][task]["classes"] != names:
        raise ValueError("Human protocol and visual class ordering differ")
    identity = dict(task=task, classes=names, stimulus_rows=len(rows), noise_levels=list(NOISE_LEVELS),
                    visual_archive_sha256=p["proof_sha256"], stimulus_rows_sha256=p["rows_sha256"],
                    checkpoint_sha256=p["checkpoint"]["checkpoint_sha256"], visual_sha256=visual_sha,
                    first_bin_cache_sha256=p["first_bin_cache_sha256"], first_bin_fixture_sha256=fixture_sha256,
                    first_bin_assembly_sha256=assembly_sha256, pool_sha256=pool_sha256,
                    channel_combination_sha256=combination_sha256, human_protocol_sha256=protocol_sha256,
                    human_trials_sha256=protocol["dataset"]["trials_sha256"])
    return TaskInputs(rows, events.first_bin, baseline, human, visual_sha, prior, identity)


def _candidate_record(candidate, calibration):
    return dict(pools=[list(members) for members in candidate.pools],
                coordinates=[[list(pools.coordinate(neuron)) for neuron in members] for members in candidate.pools],
                sizes=[len(members) for members in candidate.pools], visual_starts=list(candidate.visual_starts),
                human_starts=list(candidate.human_starts), proxy_loss=candidate.proxy_loss,
                proxy_sensitivity=candidate.proxy_sensitivity, calibration=asdict(calibration))


def candidate_schedules(data, train, variants):
    labels = [row["label"] for row in data.rows]
    noise = [row["noise_level"] for row in data.rows]
    arrays, candidates = {}, {}
    for candidate in variants:
        name = "pool" + sha256(json.dumps(candidate.pools, separators=(",", ":")).encode()).hexdigest()[:16]
        if name in candidates:
            raise ValueError("Candidate membership identity collision")
        counts = pools.spike_counts(data.first_bin, candidate.pools)
        limits = calibration.fit_bounded_calibration(counts, data.baseline, labels, noise, train,
                                                      [len(members) for members in candidate.pools])
        arrays[f"{name}_counts"] = counts
        for arm in ("raw", "normalized"):
            arrays[f"{name}_{arm}"] = pools.apply_pool_calibration(counts, limits, normalized=arm == "normalized")
        candidates[name] = _candidate_record(candidate, limits)
    # Return the same JSON-native metadata structures on preparation and reentry.
    return json.loads(json.dumps(candidates, allow_nan=False)), arrays


def _read_fold_rates(path, candidates, n_images, k):
    keys = {f"{name}_{arm}" for name in candidates for arm in ("raw", "normalized", "counts")}
    shape = (n_images, pools.BINS, k)
    with np.load(path, allow_pickle=False) as saved:
        if set(saved.files) != keys:
            raise ValueError("Prepared arm names differ from the verified rate archive")
        rates = {name: {arm: saved[f"{name}_{arm}"] for arm in ("raw", "normalized")} for name in candidates}
        for name, arms in rates.items():
            counts = saved[f"{name}_counts"]
            if (counts.shape != shape or counts.dtype != np.uint16
                    or np.any(counts.sum(axis=1, dtype=np.uint32) > candidates[name]["sizes"]) or
                    any(rate.shape != shape or rate.dtype != np.float64 or not np.isfinite(rate).all()
                        or (rate < 0).any() for rate in arms.values())):
                raise ValueError("Prepared schedules fail the count geometry or Hz checks")
    return rates


def prepare_fold(legacy, data, source_run, out, task, fold, *, device="auto"):
    """Prepare or resume immutable pool memberships and their raw/matched rates."""
    source_run, out = Path(source_run).resolve(), Path(out).resolve()
    if out.is_relative_to(source_run) or source_run.is_relative_to(out):
        raise ValueError("Selective preparation needs a separate run directory")
    if data.identity["task"] != task or type(fold) is not int or not 0 <= fold < 5:
        raise ValueError("Unexpected selective preparation task or object fold")
    k = len(data.prior)
    split = legacy.make_split(data.rows, k, fold)
    fixed_split, split_sha256 = _read_receipt(source_run / "fits" / task / f"fold{fold}_split.json")
    margins = fixed_split["margins"]
    if (split != fixed_split["split"] or data.visual_sha256 != fixed_split["visual_sha256"]
            or set(margins) != METRICS or any(not np.isfinite(x) or x <= 0 for x in margins.values())):
        raise ValueError("The pinned object split, reference or training-only margin record changed")
    identity = dict(data.identity, schema=PREPARATION_SCHEMA, fold=fold, split_sha256=split_sha256,
                    preparation_code_sha256=_digest(Path(__file__)), pool_code_sha256=_digest(Path(pools.__file__)),
                    calibration_code_sha256=_digest(Path(calibration.__file__)))

    folder = out / task / f"fold-{fold}" / "preparation"
    record, archive = folder / "candidates.json", folder / "rates.npz"
    if record.is_file():
        result, _ = _read_receipt(record)
        if result["identity"] != identity or result["rates_sha256"] != _digest(archive):
            raise ValueError("Saved candidate memberships no longer match inputs or schedules")
        candidates = result["candidates"]
        return split, margins, candidates, _read_fold_rates(archive, candidates, len(data.rows), k), identity

    labels = [row["label"] for row in data.rows]
    noise = [row["noise_level"] for row in data.rows]
    train = split["train"]
    variants = pools.visual_pool_candidates(data.first_bin, labels, noise, train, data.prior)
    candidates, arrays = candidate_schedules(data, train, variants)
    legacy.save_rates(archive, arrays)
    legacy.write_json(record, dict(identity=identity, candidates=candidates, rates_sha256=_digest(archive)))
    candidates = json.loads(record.read_bytes())["candidates"]
    return split, margins, candidates, _read_fold_rates(archive, candidates, len(data.rows), k), identity


def prepare_expansion(legacy, data, folder, train, identity, variants):
    """Save the normalized and raw count inputs for a frozen expansion round."""
    record, archive = folder / "candidates.json", folder / "rates.npz"
    if record.is_file():
        result, _ = _read_receipt(record)
        if result["identity"] != identity or result["rates_sha256"] != _digest(archive):
            raise ValueError("Saved expansion geometry, rates or input identity changed")
        candidates = result["candidates"]
    else:
        candidates, arrays = candidate_schedules(data, train, variants())
        legacy.save_rates(archive, arrays)
        legacy.write_json(record, dict(identity=identity, candidates=candidates, rates_sha256=_digest(archive)))
    return candidates, _read_fold_rates(archive, candidates, len(data.rows), len(data.prior))
