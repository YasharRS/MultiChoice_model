"""Read the exact protected K3 t11 ownTRAIN images and archived Wang R0 paths."""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from behavioral.research.case_locked_readout import apply_policy, require_row_policy
from decision.readout import causal_rates
from tools import audit_goal37_k3_readout_bounds as raw_archive
from tools import screen_goal37_k3_residual_information as protected


ROOT = Path(__file__).resolve().parents[1]
REGISTRATION = ROOT / "research/GOAL37_K3_RESIDUAL_INFORMATION_20261111.json"
REGISTRATION_SHA256 = "42f15f24cf89a3af61c0d5d0da45a0bf503127f487fd3114046a4b7467ad39c8"
ARCHIVE_REGISTRATION = raw_archive.WORK / "K3_t11_readout_bound_registration_01.json"
ARCHIVE_REGISTRATION_SHA256 = "194db7d3496085e03cfccd3ea43d660504d94ff51d6c157ec897f12b4a07ea66"
WINDOWS_MS = (100, 300, 1000)
DT_MS = .1
ONSET_MS = 50
POOL_NEURONS = 240
NATIVE_SEED = 2026110201
NATIVE_NAMES = (
    *(f"raw_choice_{name}" for name in protected.CLASSES),
    "tie", "timeout", "latency_s_when_unique_else_0", "decision_gap_Hz_when_unique_else_0",
    *(f"mean_Hz_first_{duration}ms_{name}" for duration in WINDOWS_MS for name in protected.CLASSES),
)


def rows_by_batch(path, expected_indices):
    batches = defaultdict(list)
    seen = set()
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            row = json.loads(line)
            idx = row["index"]
            if idx not in expected_indices or row["repeat"] != 0:
                continue
            protected.require(idx not in seen, "A protected t11 TRAIN endpoint appeared twice")
            seen.add(idx)
            batches[row["batch"]].append(row)
    protected.require(seen == expected_indices, "Missing protected t11 TRAIN endpoint")
    return batches


def load():
    plan = protected.load_plan(REGISTRATION, REGISTRATION_SHA256)
    data = protected.load_inputs(plan)
    refs = plan["inputs"]
    arch_ref = dict(path=str(ARCHIVE_REGISTRATION), sha256=ARCHIVE_REGISTRATION_SHA256)
    archived = raw_archive.read(raw_archive.checked(arch_ref))
    protected.require(archived["native_endpoints"] == refs["t11_endpoints"]
                      and archived["frozen_inputs"] == refs["frozen_inputs"]
                      and archived["archived_policy"] == raw_archive.POLICY
                      and archived["ownTRAIN_signature"] == protected.SIGNATURE,
                      "Protected t11 archive policy, physical inputs, or TRAIN identity differ")
    objective = protected.read(protected.checked(refs["t11_objective"]))
    protected.require(objective["status"] == "valid" and objective["context"] == "source_0"
                      and objective["actual_output_head_sha256"] == protected.HEAD
                      and objective["original_TRAIN_signature"] == protected.SIGNATURE
                      and objective["candidate_endpoint"] == refs["t11_endpoints"]
                      and objective["ownTRAIN_native_paths"] == len(data["ids"]) == 420,
                      "Protected t11 R0 result differs")
    native_bank = raw_archive.read(raw_archive.checked(archived["native_bank"]))
    job, = (job for job in native_bank["jobs"] if job["job"] == "wang-g33ax-3c-t11")
    inventory_ref = archived["exact_job_inventory"]
    protected.require(job["inventory"] == inventory_ref, "Wrong protected t11 inventory")
    inventory = raw_archive.read(raw_archive.checked(inventory_ref))
    protected.require(inventory["version_number"] == 1 and inventory["session_status"] == "COMPLETE"
                      and inventory["backup_complete"] is True, "Exact terminal t11 backup required")
    inventory_root = Path(inventory["local_directory"]).resolve(strict=True)
    files = {row["name"]: row for row in inventory["files"] if row["backup_status"] == "verified"}
    used = {}

    def artifact(batch, name):
        relative = f"human_outputs/batches/batch_{batch:04d}/{name}"
        file = files[relative]
        path = Path(file["local_path"]).resolve(strict=True)
        protected.require(path.is_relative_to(inventory_root) and path.stat().st_size == file["size_bytes"]
                          and protected.sha(path) == file["sha256"], "Changed t11 artifact " + relative)
        used[relative] = {"path": str(path), "sha256": file["sha256"]}
        return path

    index_positions = {int(idx): pos for pos, idx in enumerate(data["ids"])}
    batches = rows_by_batch(protected.checked(refs["t11_endpoints"]), set(index_positions))
    native = np.full((len(index_positions), len(NATIVE_NAMES)), np.nan)
    endpoint_choices = np.full(len(index_positions), -2, dtype=int)
    onset_tick = round(ONSET_MS / DT_MS)
    for batch, rows in sorted(batches.items()):
        metadata = protected.read(artifact(batch, "batch.json"))
        protected.require(metadata["native_seed"] == NATIVE_SEED and metadata["model_sha256"] == protected.HEAD
                          and metadata["decision_readout_policy"] == raw_archive.POLICY,
                          "Original t11 model or readout differs")
        slots = [row["slot"] for row in rows]
        protected.require(len(slots) == len(set(slots)) and all(0 <= slot < 20 for slot in slots),
                          "Duplicate or invalid t11 physical slots")
        with np.load(artifact(batch, "activity.npz"), allow_pickle=False) as saved:
            counts = saved["pool_counts"][slots]
            clock = saved["time_ms"]
            physical_hz = saved["input_evidence"][slots] * float(saved["gain_hz"])
        protected.require(counts.shape == (len(rows), 3, 30000) and counts.dtype.kind in "ui"
                          and int(counts.min()) >= 0 and int(counts.max()) <= POOL_NEURONS
                          and np.allclose(clock, np.arange(30000) * DT_MS, atol=1e-8, rtol=0),
                          "Original count, clock or population geometry differs")
        replay = apply_policy(causal_rates(counts, dt_ms=DT_MS, pool_size=POOL_NEURONS, window_ms=50.),
                              clock, raw_archive.POLICY, window_ms=1000.)
        trajectories = np.column_stack([
            counts[:, :, onset_tick:onset_tick + round(duration / DT_MS)].sum(axis=-1, dtype=np.int64)
            / (POOL_NEURONS * duration / 1000.) for duration in WINDOWS_MS
        ])
        for i, row in enumerate(rows):
            index = row["index"]
            pos = index_positions[index]
            slot = slots[i]
            item = metadata["items"][slot]
            require_row_policy(row, raw_archive.POLICY)
            protected.require(
                (row["source_id"], row["label"], row["noise_level"])
                == (data["sources"][pos], data["labels"][pos], data["noise"][pos])
                and all(item[name] == row[name] for name in
                        ("index", "source_id", "label", "noise_level", "repeat", "expected_slot"))
                and row["expected_slot"] == slot and row["native_seed"] == NATIVE_SEED
                and row["physical_native_path"] == dict(ref=inventory["ref"], version=1, batch=batch,
                                                        slot=slot, seed=NATIVE_SEED),
                "Archived row, physical slot, or seed alignment changed",
            )
            np.testing.assert_allclose(physical_hz[i], data["rates"][pos], rtol=1e-15, atol=1e-13)
            np.testing.assert_allclose(row["input_mean_hz"], data["lengths"] @ data["rates"][pos],
                                       rtol=1e-11, atol=1e-9)
            for name in ("choice", "tie", "timeout"):
                protected.require(replay[name][i] == row[name], "Protected endpoint did not replay " + name)
            choice = int(row["choice"])
            endpoint_choices[pos] = choice
            unique = choice >= 0
            if unique:
                protected.require(not row["tie"] and not row["timeout"] and choice < len(protected.CLASSES),
                                  "Invalid native decision encoding")
                np.testing.assert_allclose(
                    [replay["neural_latency_ms"][i] / 1000., replay["confidence_rate_gap_hz"][i]],
                    [row["L_s"], row["gap_hz"]], rtol=1e-12, atol=1e-12,
                )
            else:
                protected.require(choice == -1 and bool(row["tie"]) != bool(row["timeout"])
                                  and row["L_s"] is None and row["gap_hz"] is None,
                                  "A rejected path gained an artificial response")
            native[pos] = [
                *(float(choice == option) for option in range(len(protected.CLASSES))),
                float(row["tie"]), float(row["timeout"]),
                row["L_s"] if unique else 0., row["gap_hz"] if unique else 0., *trajectories[i],
            ]

    protected.require(np.isfinite(native).all() and (endpoint_choices >= -1).all()
                      and int((endpoint_choices < 0).sum()) == raw_archive.OMISSIONS,
                      "Incomplete protected t11 R0 reconstruction")
    return dict(
        data, native=native, native_choice=endpoint_choices, native_feature_names=NATIVE_NAMES,
        repeat_coverage=dict(images=len(index_positions), source_images=len(set(data["sources"])),
                             physical_paths=len(index_positions), repeats_per_image=1,
                             repeat_indices=[0], seeds=[NATIVE_SEED]),
        provenance=dict(
            protected_registration=dict(path=str(REGISTRATION), sha256=REGISTRATION_SHA256),
            archived_registration=arch_ref, archived_inventory=inventory_ref, artifact_files=used,
            **refs, native_ref=inventory["ref"], native_version=inventory["version_number"],
            frozen_head_and_t11_previously_used_all_source0_TRAIN=True,
            visual_basis_used_visual_TRAIN_only=True, outer_held_human_outcomes_read=False,
            interpretation="Frozen Conv3 features are derived using the original visual-only basis. "
                           "Connector and downstream t11 associations are descriptive conditional on "
                           "the protected head and parameters selected on this ownTRAIN.",
        ),
    )
