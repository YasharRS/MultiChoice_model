"""Compare a frozen two-scale Conv3 representation on original grouped ownTRAIN."""
from argparse import ArgumentParser
from hashlib import file_digest
from pathlib import Path
from time import perf_counter, process_time

from tools import audit_goal45_matched_early_affinity as scope
from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require

import numpy as np
from scipy.linalg import solve
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent / "work"
ARMS = ("noise_only", "class_noise", "coarse", "incumbent_early_Hz", "two_scale")
REFERENCES = ARMS[:-1]
FLOORS = ("coarse", "incumbent_early_Hz")
BINS, EPS = 5, 1e-12


def hash_file(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def check_published(job, state, root):
    status = state["jobs"][job["job"]]
    official = status["official_submission"]
    private = official.get("is_private", official.get("private"))
    if "private" in official and "is_private" in official:
        require(official["private"] is official["is_private"], "Conflicting official privacy receipts")
    require(status["status"] == "COMPLETE" and status["version_number"] == 1 and status["backup_complete"]
            and official["ref"] == job["kernel_slug"] and official["version"] == 1 and private is True
            and official["source_fingerprint"] == job["planned_source_fingerprint"], "Require exact complete and preserved v1")
    inv_path = root / "artifact_inventory" / (job["job"] + ".json")
    inventory = read(inv_path)
    require(inventory["ref"] == job["kernel_slug"] and inventory["version_number"] == 1
            and inventory["session_status"] == "COMPLETE" and inventory["backup_complete"], "Wrong exact artifact inventory")
    local_root = Path(inventory["local_directory"]).resolve(strict=True)
    require(local_root.is_relative_to(root.resolve()), "Artifact backup must be in the run")
    paths = {}
    for item in inventory["files"]:
        require(item["currently_published"] and item["backup_status"] in ("downloaded", "verified")
                and item["name"] not in paths, "All published files must have unique verified backups")
        path = Path(item["local_path"]).resolve(strict=True)
        require(path.is_relative_to(local_root) and path.stat().st_size == item["downloaded_bytes"]
                and hash_file(path) == item["sha256"], "Backed-up artifact bytes differ")
        paths[item["name"]] = path
    require(len(paths) == inventory["currently_published_files"] == inventory["downloaded_files"], "Incomplete published backup")
    for field in ("log_backup", "live_log_backup"):
        receipt = inventory.get(field, {})
        if receipt.get("sha256"):
            path = Path(receipt["local_path"]).resolve(strict=True)
            require(path.is_relative_to(local_root) and hash_file(path) == receipt["sha256"], "Saved log differs")
    telemetry = read(paths["conv3_spatial/gpu_latest.json"])
    require(telemetry["ref"] == job["kernel_slug"] and telemetry["version_number"] == 1
            and telemetry["gpus"] and all("T4" in row["name"] for row in telemetry["gpus"]),
            "Require exact runtime T4 evidence")
    report = read(paths["conv3_spatial/report.json"])
    fixture = read(checked(job["registered_fixture"]))
    require(report["status"] == "complete" and report["ref"] == job["kernel_slug"] and report["version_number"] == 1
            and report["task"] == job["tasks"][0] == fixture["task"] and report["shard"] == fixture["shard"]
            and report["completed"] == report["planned"] == job["images"] == len(fixture["rows"])
            and report["fixture_sha256"] == job["fixture_sha256"]
            and report["checkpoint"] == fixture["model"] and report["weights_unchanged"]
            and report["exact_Conv3_replayed"] and report["native_paths"] == 0 and not report["snn_training"],
            "Published frozen extraction does not match the task, identity or coverage")
    return paths, report, fixture, bind(inv_path)


def prefix_weights(lengths):
    values = np.asarray(lengths[:BINS], dtype=np.float64)
    np.testing.assert_allclose(values.sum(), .1667, rtol=0., atol=1e-12)
    return values[::-1].cumsum()[::-1] / values.sum()


def collect(task, manifest, state, root, expected_ids, coarse, lengths):
    ids = {int(i): pos for pos, i in enumerate(expected_ids)}
    fine = np.empty((len(ids), 400 * 25), dtype=np.float64)
    weights = prefix_weights(lengths)
    seen, receipts = set(), []
    for job in (job for job in manifest["jobs"] if job["tasks"] == [task]):
        paths, report, fixture, inventory = check_published(job, state, root)
        expected = {row["index"]: row for row in fixture["rows"]}
        shard_seen, chunks = set(), set()
        for chunk in report["published_chunks"]:
            filename = "conv3_spatial/" + chunk["file"]
            path = paths[filename]
            require(filename not in chunks and hash_file(path) == chunk["sha256"], "Output chunk mismatch")
            chunks.add(filename)
            rows = chunk["rows"]
            with np.load(path, allow_pickle=False) as store:
                indices, counts = store["ids"], store["fine"]
            require(indices.dtype == np.int32 and counts.dtype == np.uint8
                    and counts.shape == (len(rows), 5, 400, 5, 5)
                    and counts.max() <= 9 and counts.sum(axis=1).max() <= 9
                    and len({row["index"] for row in rows}) == len(rows), "Fine count support is invalid")
            np.testing.assert_array_equal(indices, [row["index"] for row in rows])
            for row in rows:
                old = expected[row["index"]]
                require(row["jpeg_sha256"] == old["jpeg_sha256"] and row["conv3"] == old["expected_conv3"],
                        "Archived JPEG/Conv3 replay failed")
            require(not seen.intersection(indices) and all(int(i) in ids for i in indices), "Duplicate or out-of-scope image")
            slots = [ids[int(i)] for i in indices]
            weighted = np.einsum("ntcij,t->ncij", counts, weights, dtype=np.float64, optimize=False)
            np.testing.assert_allclose(weighted.sum(axis=(-2, -1)), coarse[slots].reshape(-1, 400, 9).sum(axis=-1),
                                       atol=1e-10, rtol=0.)
            fine[slots] = weighted.reshape(len(slots), -1)
            seen.update(indices)
            shard_seen.update(indices)
        require(shard_seen == set(expected)
                and chunks == {name for name in paths if name.endswith(".npz")}, "Incomplete or unregistered spatial chunks")
        receipts.append(dict(inventory=inventory, ref=job["kernel_slug"], version=1, images=len(shard_seen),
                             GPUs=report["gpu_devices"], worker_wall_seconds=report["wall_seconds"], files=len(paths)))
    require(seen == set(ids) and len(receipts) == 3, "Require three complete, disjoint shards")
    return fine, receipts


def task_inputs(task, plan):
    old = read(checked(plan["existing_scope"][task]))["inputs"]
    if task == "3class":
        behavior = old["behavior"]
        samples, ids, folds = scope.OWNED.scope_metadata(behavior)
        labels, noise, cells, groups, shuffles = scope.OWNED.group_rows(samples, ids)
        hz, lengths = scope.OWNED.baseline_features(behavior["frozen_t11_rates"], samples, ids)
        raw, _ = scope.OWNED.raw_conv3(behavior["frozen_raw_Conv3"], samples, ids, lengths)
        return ids, labels, noise, cells, groups, shuffles, raw[:, :3600].copy(), hz[:, :3].copy(), lengths, (
            behavior["sealed_ownTRAIN_counts"], folds)

    layer = scope.k4_layer
    lock_ref = old["layer_lock"]
    lock = read(checked(lock_ref))
    model = read(checked(plan["vision_identity"]))["models"][task]["model"]
    cache, frozen, metadata, samples, ids, lengths, protocol, _, _ = layer.source_plan(lock, model)
    ids = np.asarray(ids)
    labels, noise, cells, groups, _, shuffles = layer.partition(samples, ids, protocol)
    raw = layer.frozen_conv3(cache, frozen, ids, lengths)[:, :3600].copy()
    inspection = read(checked(metadata["source_inspection"]))
    evidence, gain, presented, index, ticks = scope.k4_sensory.frozen_inputs(inspection, protocol)
    np.testing.assert_array_equal(index, ids)
    require(presented == samples and ticks[0] == 500 and ticks[BINS] == 2167, "Protected W0 clock or ordering differs")
    hz = np.average(evidence[ids, :BINS] * gain, axis=1, weights=lengths[:BINS])
    return ids, labels, noise, cells, groups, shuffles, raw, hz, lengths, (metadata["targets"],)


def kernel(features, fit, test):
    center = features[fit].mean(0)
    rms = np.sqrt(np.mean((features[fit] - center) ** 2, axis=0))
    active = rms > EPS
    require(active.any(), "No varying complementary feature coordinates")
    z = (features[:, active] - center[active]) / (rms[active] * np.sqrt(active.sum()))
    x, query = z[fit], z[test]
    return x @ x.T, query @ x.T


def simplex(scores):
    """Euclidean projection onto the categorical probability simplex."""
    u = np.sort(scores, axis=-1)[..., ::-1]
    residual = np.cumsum(u, axis=-1) - 1.
    rank = np.arange(1, scores.shape[-1] + 1)
    count = np.sum(u > residual / rank, axis=-1, keepdims=True)
    level = np.take_along_axis(residual, count - 1, axis=-1) / count
    probability = np.maximum(scores - level, 0.)
    np.testing.assert_allclose(probability.sum(axis=-1), 1., rtol=0., atol=1e-12)
    return probability


def averages(target, values, fit, test):
    weights = (values[test, None] == values[fit][None, :]).astype(np.float64)
    require((weights.sum(axis=1) > 0).all(), "An original comparison cell is empty")
    weights /= weights.sum(axis=1, keepdims=True)
    return weights @ target


def predictions(task, matrices, y, noise, cells, groups):
    result = {key: np.empty_like(y) for key in ARMS}
    normal_errors = {}
    for group in np.unique(groups):
        fit, test = groups != group, groups == group
        target = y[:, fit].transpose(1, 0, 2).reshape(fit.sum(), -1)
        axes = (int(test.sum()), y.shape[0], y.shape[2])
        base = target.mean(0, keepdims=True)
        centered = target - base
        for name, values in (("noise_only", noise), ("class_noise", cells)):
            result[name][:, test] = averages(target, values, fit, test).reshape(axes).transpose(1, 0, 2)
        coarse = kernel(matrices["coarse"], fit, test)
        fine = kernel(matrices["fine"], fit, test)
        combined = tuple((left + right) * .5 for left, right in zip(coarse, fine, strict=True))
        sensory = kernel(matrices["incumbent_early_Hz"], fit, test)
        for name, (train_gram, cross) in zip(ARMS[2:], (coarse, sensory, combined), strict=True):
            system = train_gram + np.eye(len(train_gram))
            dual = solve(system, centered, assume_a="pos")
            error = float(np.abs(system @ dual[:, :y.shape[2]] - centered[:, :y.shape[2]]).max())
            require(error <= 1e-10, "The observed fit did not solve its ridge equations")
            normal_errors[f"{name}_{group}"] = error
            values = (base + cross @ dual).reshape(axes).transpose(1, 0, 2)
            result[name][:, test] = np.clip(values, 0., 1.) if task == "3class" else simplex(values)
    return result, normal_errors


def losses(task, y, predicted, labels, noise, groups):
    if task == "3class":
        correct = {name: (values - y)[..., 0] ** 2 for name, values in predicted.items()}
        primary, weight, focal = correct, np.ones(y.shape[:2]), {}
    else:
        indicator = np.eye(4, dtype=bool)[labels]
        wrong_y = np.where(indicator, 0., y)
        weight = wrong_y.sum(axis=2)
        conditional_y = np.divide(wrong_y, weight[..., None], out=np.zeros_like(y), where=weight[..., None] > 0)
        correct, primary, focal = {}, {}, {}
        for name, values in predicted.items():
            correct[name] = ((values - y) * indicator).sum(axis=2) ** 2
            wrong_p = np.where(indicator, 0., values)
            mass = wrong_p.sum(axis=2, keepdims=True)
            cond = np.divide(wrong_p, mass, out=np.broadcast_to(~indicator / 3., y.shape).copy(), where=mass > EPS)
            individual = ((cond - conditional_y) ** 2) * weight[..., None]
            primary[name] = individual.sum(axis=2)
            for true, other, key in ((2, 3, "cup_to_pear_92"), (3, 2, "pear_to_cup_92")):
                selection = (labels == true) & (noise == .92)
                focal.setdefault(key, {})[name] = float(individual[0, selection, other].sum() / weight[0, selection].sum())
    masks = dict(pooled=np.ones(len(labels), dtype=bool),
                 **{f"source_group_{g}": groups == g for g in np.unique(groups)},
                 easy_68=noise == .68, easy_74=noise == .74, hard=noise >= .86)
    summary = {}
    for key, mask in masks.items():
        denom = weight[0, mask].sum()
        summary[key] = dict(primary={name: float(value[0, mask].sum() / denom) for name, value in primary.items()},
                            correct_frequency={name: float(value[0, mask].mean()) for name, value in correct.items()})
    errors = {name: value.sum(axis=1) / weight.sum(axis=1) for name, value in primary.items()}
    gain = np.minimum.reduce([errors[name] for name in REFERENCES]) - errors["two_scale"]
    tail = float(np.count_nonzero(gain >= gain[0] - 1e-15) / len(gain))
    needed = ("pooled", *(key for key in summary if key.startswith("source_group_")))
    gates = {key: summary[key]["primary"]["two_scale"] < min(summary[key]["primary"][name] for name in REFERENCES) - EPS
             for key in needed}
    for key in ("easy_68", "easy_74"):
        values = summary[key]["correct_frequency"]
        gates[key] = values["two_scale"] <= min(values[name] for name in FLOORS) + EPS
    for key, values in focal.items():
        gates[key] = values["two_scale"] < min(values[name] for name in REFERENCES) - EPS
    return dict(scopes=summary, focal=focal, gates=gates, paired_gain=float(gain[0]), shuffle_tail=tail)


def run(task, registration, deployment, attempt):
    if not attempt.isascii() or not attempt.isdigit():
        raise ValueError("Use an integer attempt suffix")
    start, cpu = perf_counter(), process_time()
    lock = bind(registration)
    plan = read(checked(lock))
    require(plan["schema"] == "goal46_early_spatial_registration_v1", "Use the original scoped registration")
    spec = read(deployment)
    manifest = read(checked(read(deployment.parent / "cold_preflight.json")["jobs"]))
    require(spec["run_id"] == manifest["run_id"] == plan["run_id"] and manifest["registration"] == lock,
            "Notebook and assay registration differ")
    output = registration.parent
    suffix = task + "_" + attempt
    pretarget = output / ("pretarget_" + suffix + ".json")
    archive = output / ("predictions_" + suffix + ".npz")
    report = output / ("screen_" + suffix + ".json")
    require(not any(path.exists() for path in (pretarget, archive, report)), "Preserve earlier attempt files")
    with reserve(WORK / "cpu_fit_slots", timeout=60), threadpool_limits(limits=1):
        ids, labels, noise, cells, groups, shuffles, coarse, hz, widths, refs = task_inputs(task, plan)
        fine, receipts = collect(task, manifest, spec, deployment.parent, ids, coarse, widths)
        matrices = dict(coarse=coarse, fine=fine, incumbent_early_Hz=hz)
        before = save_new(pretarget, dict(registration=lock, score_source=bind(__file__), task=task,
            images=len(ids), extracted_shards=receipts, matrices={key: scope.OWNED.seal_array(x)
                for key, x in dict(**matrices, indices=ids, labels=labels, groups=groups, shuffles=shuffles).items()},
            ownTRAIN_targets_opened=False, recorded_at=now()))
        if task == "3class":
            human = scope.OWNED.own_train_targets(refs[0], ids, groups, refs[1])
            target = human[np.arange(len(ids)), labels][shuffles][..., None]
        else:
            human = scope.own_k4_targets(refs[0], ids, groups)
            target = human[shuffles]
        require(shuffles.shape == (500, len(ids)) and target.shape[:2] == shuffles.shape, "Incomplete grouped profile shuffles")
        predictions_, errors = predictions(task, matrices, target, noise, cells, groups)
        result = losses(task, target, predictions_, labels, noise, groups)
        with archive.open("xb") as stream:
            np.savez_compressed(stream, indices=ids, groups=groups, noise=noise, labels=labels, human=target[0],
                                **{name: array[0] for name, array in predictions_.items()})
        return save_new(report, dict(schema="goal46_spatial_grouped_screen_v1", status="ownTRAIN_screen_complete",
            task=task, pretarget=before, predictions=bind(archive), result=result, ridge_normal_error=errors,
            source_groups=int(len(np.unique(groups))), images=len(ids), observations=20 * len(ids),
            held_outcomes_read=False, new_native_paths=0, fit_accepted=False, raw_human_rows_read=False,
            actual_process_seconds=process_time()-cpu, wall_seconds=perf_counter()-start, recorded_at=now()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("3class", "4class"))
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--deployment", type=Path, required=True)
    parser.add_argument("--attempt", default="01")
    args = parser.parse_args()
    print(run(args.task, args.registration.resolve(strict=True), args.deployment.resolve(strict=True), args.attempt))

