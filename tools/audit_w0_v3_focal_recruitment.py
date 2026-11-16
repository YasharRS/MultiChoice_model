"""Local replay of reciprocal rival readiness in the two new hosted W0 v3 R3 identities."""

from argparse import ArgumentParser
from collections import Counter
import json
import os
from pathlib import Path, PurePosixPath
from time import monotonic
from zipfile import ZipFile

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from threadpoolctl import threadpool_limits

from tools import audit_goal41_k4_focal_native_rivals as original
from tools import audit_w0_archived_intrinsic_recruitment as v2
from tools import goal39_k4_archive as archive
from tools.final_wang_kaggle_gpu import coverage, digest, endpoint
from tools.propose_final_wang_fit import bind, checked, read, require, save
from tools.vision_artifacts import _io_path


SCHEMA = "W0_hosted_v3_focal_R3_recruitment_v1"
TASK = archive.TASK
BASE = archive.WORK / "continuous_wang_20261116_v50"
SCOPED_WATCH = BASE / "hosted_review_v4_01/status.json"
FOCAL_NOISE = .92
PAIRS = ((2, 3), (3, 2))
REPEATS = (0, 1, 2)
ARMS = ("reference", "candidate")
WINDOWS = ("own_commit", "reference_commit", "earliest_commit")


def yield_to_v4():
    state = read(SCOPED_WATCH)
    require(state["schema"] == "continuous_wang_hosted_snapshot_finalizer_v1"
            and state["inputs"]["version"] == 4, "The v4 resource-priority state is unknown")
    if any(row["status"] == "replaying_native_evidence" for row in state["tasks"].values()):
        raise SystemExit("Paused before reading another batch because the independent v4 review is replaying.")


def identity_pair():
    path = BASE / "hosted_review_v3_01/4class/save_extension.json"
    witness = bind(path)
    extension = checked(witness)
    require(extension["schema"] == "continuous_wang_save_snapshot_extension_v1"
            and extension["status"] == "verified_append_only_optimizer_and_native_evidence"
            and extension["task"] == TASK and extension["parent_version"] == 2
            and extension["child_version"] == 3 and extension["newly_resolved_R3"] == 2,
            "Expected exactly two new independently reviewed v3 R3 circuits")
    previous, current = (checked(extension[field]) for field in ("parent_review", "child_review"))
    for review, version in ((previous, 2), (current, 3)):
        require(review["schema"] == "continuous_wang_hosted_independent_review_v1"
                and review["task"] == TASK and review["kaggle_ref"] == extension["ref"]
                and review["kaggle_version"] == version and review["whole_version_preserved"] is True
                and review["package_sha256"] == current["package_sha256"]
                and review["objective"] == current["objective"], "Foreign or partial hosted review")
    prior = {digest(row["parameters"]) for row in previous["measured_reports"] if row["repeat_ids"] == list(REPEATS)}
    candidates = {digest(row["parameters"]): row for row in current["measured_reports"]
                  if row["repeat_ids"] == list(REPEATS) and digest(row["parameters"]) not in prior}
    require(len(candidates) == 2 and all(row["actual_native_objective"] and row["complete_coverage"]
            and row["native_controls_eligible"] and row["native_paths"] == archive.IMAGES * len(REPEATS)
            for row in candidates.values()), "A new v3 circuit lacks three independently verified repeats")
    return witness, extension, current, candidates


def candidate_inventory(review):
    inventory = checked(review["inventory"])
    require(inventory["schema"] == "vision_artifact_inventory_v1" and inventory["job"] == "hosted-4class"
            and inventory["ref"] == review["kaggle_ref"] and inventory["version_number"] == 3
            and inventory["account"] == review["kaggle_ref"].split("/")[0]
            and inventory["session_status"] == "COMPLETE" and inventory["backup_complete"] is True
            and inventory["listing_stale"] is False, "Use the sealed exact v3 inventory")
    files = {row["name"]: row for row in inventory["files"]}
    require(len(files) == len(inventory["files"]), "Duplicate v3 inventory entry")
    root = Path(inventory["local_directory"]).resolve(strict=True)
    require(root.is_relative_to(BASE.resolve()) and root.name == "v3", "Unexpected exact-version backup directory")
    return root, files


def recover(source, name):
    root, files = source
    item = files[name]
    path = Path(item["local_path"]).resolve(strict=True)
    require(path.is_relative_to(root) and item["currently_published"] is True
            and item["backup_status"] in ("downloaded", "verified"), "Artifact escaped its published exact version")
    physical = _io_path(path)
    require(physical.stat().st_size == item["downloaded_bytes"] and archive.digest(physical) == item["sha256"],
            f"Saved candidate artifact changed: {name}")
    return physical, dict(name=name, sha256=item["sha256"], bytes=item["downloaded_bytes"])


def read_complete(source, identity, repeat):
    trial = f"wang_fit/native/trials/{identity}/repeat-{repeat:02d}"
    path, receipt = recover(source, f"{trial}/complete.json")
    result = read(path)
    rows = result["rows"]
    require(result["identity"] == identity and result["repeat"] == repeat and result["eligible"] is True
            and len(rows) == archive.IMAGES and {row["index"] for row in rows} == set(range(archive.IMAGES))
            and all(row["repeat"] == repeat for row in rows), "Incomplete verified repeat grid")
    return trial, receipt, {row["index"]: row for row in rows}


def original_trace(ref, number, batch):
    files = [original.artifact(batch, number, name)
             for name in ("batch.json", "activity.npz", "selected_readout.npz")]
    meta = read(files[0][0])
    require(all(meta[key] == value for key, value in batch["plan"].items())
            and meta["native_seed"] == archive.SEED and meta["decision_readout_policy"] == original.POLICY
            and meta["model_sha256"] == archive.MAPPING_SHA256 and meta["input_window_ms"] == [50., 1050.]
            and meta["setting"]["gain"] == archive.GAIN,
            "Archived W0 settings, seed or clock changed")
    with np.load(files[1][0], allow_pickle=False) as raw:
        clock, gain = raw["time_ms"], float(raw["gain_hz"])
        evidence = raw["input_evidence"]
        rolling, selected = v2.trace(raw["pool_counts"], clock)
    require(np.isfinite(gain) and gain > 0, "Invalid realized sensory rate scaling")
    with np.load(files[2][0], allow_pickle=False) as exact:
        v2.exact_choices(selected, exact)
    return rolling, selected, (clock, gain, evidence), dict(ref=ref, batch=number, files=[x[1] for x in files])


def candidate_trace(source, trial, number, items, parameters, frozen, saved):
    prefix = f"{trial}/batch-{number:04d}"
    path, proof_receipt = recover(source, prefix + "/verified.json")
    proof = read(path)
    require(proof["key"] == digest(dict(mode="data", values=items, parameters=parameters,
                                       seed=archive.SEED, slots=list(range(20))))
            and proof["native_start"] < proof["native_end"], "Candidate proof has different seed, slots or circuit")
    activity = PurePosixPath(proof["activity"])
    require(len(activity.parts) == 2 and activity.parts[0].startswith("attempt-")
            and activity.name == "activity.npz", "Invalid activity artifact pointer")
    raw_path, activity_receipt = recover(source, prefix + "/" + activity.as_posix())
    require(proof["activity_sha256"] == activity_receipt["sha256"], "Candidate raw activity digest changed")
    with np.load(raw_path, allow_pickle=False) as raw:
        clock, gain, evidence = frozen
        require(float(raw["gain_hz"]) == gain and np.array_equal(raw["time_ms"], clock)
                and np.array_equal(raw["input_evidence"], evidence), "Candidate changed frozen W0 input or clock")
        rolling, selected = v2.trace(raw["pool_counts"], clock)
        v2.exact_choices(selected, raw)
    rows = [endpoint(item, selected, slot, archive.SEED) for slot, item in enumerate(items)]
    require(rows == proof["rows"] and all(row == saved[row["index"]] for row in rows),
            "The replayed native decision does not reproduce the independently reviewed repeat")
    return rolling, selected, [proof_receipt, activity_receipt]


def readiness(rolling, rival, stop):
    if stop < 0:
        return None
    values = rolling[:, original.ONSET:stop + 1]
    pool = values[rival]
    above = pool > original.LIMIT
    leads = pool > np.delete(values, rival, axis=0).max(axis=0)
    return dict(peak_hz=float(pool.max() / 12.), above_20hz=bool(above.any()),
                above_20hz_50ms=original.first_complete(above) is not None,
                leading_above_20hz_50ms=original.first_complete(above & leads) is not None)


def summarize(rows):
    result = {}
    for window in WINDOWS:
        result[window] = {}
        for arm in ARMS:
            available = [row["windows"][window][arm] for row in rows if row["windows"][window][arm] is not None]
            counts = {key: sum(item[key] for item in available) for key in
                      ("above_20hz", "above_20hz_50ms", "leading_above_20hz_50ms")}
            result[window][arm] = dict(defined_paths=len(available), undefined_paths=len(rows) - len(available),
                average_peak_hz=float(np.mean([x["peak_hz"] for x in available])) if available else None, **counts)
        matched = [row["windows"][window] for row in rows if all(row["windows"][window][a] is not None for a in ARMS)]
        result[window]["matched_peak_change_hz"] = float(np.mean([
            row["candidate"]["peak_hz"] - row["reference"]["peak_hz"] for row in matched])) if matched else None
    result["rival_choices"] = {arm: sum(row[arm + "_choice"] == row["rival_index"] for row in rows) for arm in ARMS}
    return result


def run(output):
    yield_to_v4()
    started = monotonic()
    lineage, extension, review, candidates = identity_pair()
    src = candidate_inventory(review)
    package = archive.bound(review["input_capsule"], review["package_sha256"])
    with ZipFile(package) as bundle:
        plans = json.loads(bundle.read("paired_plan.json"))["repeats"]
        job = json.loads(bundle.read("base_job.json"))
    coverage(plans, TASK)
    require(job["decision_readout"] == original.POLICY and job["tasks"] == [TASK]
            and job["expected_checkpoint_sha256"] == {TASK: archive.CHECKPOINT_SHA256}
            and all(plans[repeat]["seed"] == archive.SEED for repeat in REPEATS), "W0 package physical contract changed")
    focal = {item["index"]: item for batch in plans[0]["batches"] for item in batch
             if item["noise_level"] == FOCAL_NOISE and item["label"] in dict(PAIRS)}
    require(Counter(item["label"] for item in focal.values()) == {2: 36, 3: 36}
            and len({item["source_id"] for item in focal.values()}) == 72, "Use all 72 original reciprocal images")
    old_registration = archive.reference(original.EARLIER)
    earlier = archive.read(archive.bound(old_registration, original.EARLIER_SHA))
    refs = {name: earlier["inputs"][name] for name in ("jobs", "deployment", "endpoint", "bank")}
    batches, inventories, expected = original.archived_batches(refs, focal)
    original_endpoints = original.archived_endpoints(refs["endpoint"], expected, focal)
    prior_receipt = bind(BASE / "w0_archived_intrinsic_recruitment_02/report.json")
    prior = checked(prior_receipt)
    require(prior["schema"] == v2.SCHEMA and checked(prior["registration"])["inputs"]["review"]
            == extension["parent_review"], "Earlier v2 scope no longer binds this version lineage")
    proof = {"reference": [], "candidate": {key: [] for key in candidates}}
    result = {key: [] for key in candidates}
    with threadpool_limits(limits=1):
        for repeat in REPEATS:
            yield_to_v4()
            upfront = {key: read_complete(src, key, repeat) for key in candidates}
            for number, items in enumerate(plans[repeat]["batches"]):
                focal_items = [item for item in items if item["index"] in focal]
                if not focal_items:
                    continue
                yield_to_v4()
                positions = [expected[item["index"], repeat] for item in focal_items]
                ref, batch_id = positions[0]["ref"], positions[0]["batch"]
                old = batches[ref, batch_id]
                require(all((p["ref"], p["batch"], p["seed"], p["slot"]) ==
                            (ref, batch_id, archive.SEED, item["expected_slot"])
                            for p, item in zip(positions, focal_items, strict=True))
                        and v2.same_slot_group(old["plan"]["items"], items),
                        "Candidate did not retain the full matched physical replica group")
                old_count, old_choice, frozen, evidence = original_trace(ref, batch_id, old)
                proof["reference"].append(dict(repeat=repeat, hosted_batch=number, **evidence))
                for identity, candidate in candidates.items():
                    yield_to_v4()
                    trial, complete_proof, saved = upfront[identity]
                    new_count, new_choice, receipts = candidate_trace(
                        src, trial, number, items, candidate["parameters"], frozen, saved)
                    proof["candidate"][identity].append(dict(repeat=repeat, batch=number, complete=complete_proof,
                                                            files=receipts))
                    for item in focal_items:
                        idx, slot = item["index"], item["expected_slot"]
                        old_endpoint = original_endpoints[idx, repeat]
                        require(all(old_choice[key][slot] == old_endpoint[key] for key in ("choice", "tie", "timeout")),
                                "Archived reference spike replay disagrees with its exact endpoint")
                        a, b = v2.commit_tick(old_choice, slot), v2.commit_tick(new_choice, slot)
                        if a >= 0:
                            np.testing.assert_allclose(old_choice["neural_latency_ms"][slot] / 1000.,
                                                       old_endpoint["L_s"], rtol=0., atol=1e-12)
                        rival = dict(PAIRS)[item["label"]]
                        first = min(a, b) if min(a, b) >= 0 else -1
                        windows = dict(zip(WINDOWS, [
                            dict(reference=readiness(old_count[slot], rival, x),
                                 candidate=readiness(new_count[slot], rival, y))
                            for x, y in ((a, b), (a, a), (first, first))
                        ], strict=True))
                        result[identity].append(dict(image=idx, source_id=item["source_id"], true_label=item["label"],
                            rival_index=rival, repeat=repeat, native_seed=archive.SEED, physical_slot=slot,
                            reference_path=old_endpoint["physical_native_path"], hosted_batch=number,
                            reference_choice=int(old_choice["choice"][slot]), candidate_choice=int(new_choice["choice"][slot]),
                            reference_tie=bool(old_choice["tie"][slot]), candidate_tie=bool(new_choice["tie"][slot]),
                            reference_timeout=bool(old_choice["timeout"][slot]), candidate_timeout=bool(new_choice["timeout"][slot]),
                            reference_commit_tick=a, candidate_commit_tick=b, windows=windows))
    yield_to_v4()
    reports = {}
    for identity, rows in result.items():
        require(len(rows) == 216 and {(row["image"], row["repeat"]) for row in rows} ==
                {(i, repeat) for i in focal for repeat in REPEATS}, "Incomplete paired 72 × 3 focal coverage")
        score = candidates[identity]
        reports[identity] = dict(parameters=score["parameters"], J_R3=score["J"], reference_J_R3=score["reference_J"],
            choice_guard_deltas=score["guard_deltas"], paired_J_deltas=score["per_repeat_J_delta"],
            pooled=summarize(rows), by_repeat={str(r): summarize([row for row in rows if row["repeat"] == r]) for r in REPEATS},
            by_direction={f"{archive.CLASSES[a]}_to_{archive.CLASSES[b]}":
                          summarize([row for row in rows if row["true_label"] == a]) for a, b in PAIRS},
            paths=rows)
    return save(output, dict(schema=SCHEMA, status="verified_exact_v3_W0_focal_mechanism",
        source=bind(__file__), lineage=lineage, child_review=extension["child_review"],
        parent_review=extension["parent_review"], earlier_v2_focal_report=prior_receipt, review_inventory=review["inventory"],
        reference_inventories=inventories, reference_endpoints=refs["endpoint"], archived_W0_registration=old_registration,
        input_capsule=review["input_capsule"], locked_readout=original.POLICY, cutoff_windows=list(WINDOWS),
        cutoff_note="Own uses the arm's original unique commitment. Reference uses the original reference commitment "
                    "on both arms. Earliest uses the smaller unique commitment only when both answer.",
        noise=FOCAL_NOISE, images=72, repeats=list(REPEATS), paths_per_candidate=216, output_order=list(archive.CLASSES),
        verified_batch_artifacts=proof, circuits=reports,
        scope="Two measured intrinsic settings with frozen W0 sensory evidence and class/noise stimulus sets.",
        elapsed_seconds=monotonic() - started, threads=1, new_native_paths=0, new_fits=0, remote_submissions=0))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    destination = parser.parse_args().output.resolve()
    require(destination.parent == BASE.resolve() and not destination.exists(), "Use a new scoped v50 report")
    print(json.dumps(run(destination)))
