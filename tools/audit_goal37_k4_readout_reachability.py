"""Determine which decisions are physically reachable by retiming a fixed K4 readout."""

from argparse import ArgumentParser
from collections import defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np

from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import state_lock, write_json
from tools.log_gain_native_api import bind, read, sha
from tools.vision_artifacts import _io_path


ROOT = Path(__file__).resolve().parents[1]
TASK = "4class"
ARMS = ("a1", "a1p5")
NOISES = (.68, .74, .80, .86, .92)
POLICY = dict(rule="gated_sustained_same_winner", threshold_hz=20., margin_hz=0.,
              dwell_ms=50., gate_fraction=0.)
DT_MS = .1
ONSET_TICK = 500
WINDOW_TICKS = 500
THRESHOLD_COUNT = 240
SIMULATION_TICKS = 30000


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verified(ref):
    path = Path(ref["path"]).resolve(strict=True)
    require(bind(path) == ref, f"Registered file changed: {path.name}")
    return path


def load_inputs(plan):
    paired = read(verified(plan["paired_review"]))
    protocol = read(verified(plan["protocol"]))
    fold = protocol["tasks"][TASK]["folds"]["source"][0]
    allowed = set(fold["train_ids"])
    require(paired["status"] == "verified" and paired["original_TRAIN_signature"] == fold["train_signature"]
            and paired["original_human_TRAIN_rows"] == 11200 and len(allowed) == 112
            and not paired["held_human_outcomes_read"], "Exact K4 original TRAIN R3 union required")
    paired_rows = {}
    support = None
    for arm in ARMS:
        rows = {}
        with verified(paired["union_endpoints"][arm]).open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if row["source_id"] not in allowed:
                    continue
                key = row["index"], row["repeat"]
                physical = row["physical_native_path"]
                require(row["task"] == TASK and row["repeat"] in (0, 1, 2) and key not in rows
                        and row["split"] == "test_noisy" and row["label"] in range(4)
                        and row["noise_level"] in NOISES and not row["tie"]
                        and row["choice"] in (-1, 0, 1, 2, 3) and (row["choice"] == -1) == row["timeout"]
                        and physical["version"] == 1 and physical["seed"] == row["native_seed"] == 2026110201
                        and physical["slot"] == row["slot"] == row["expected_slot"]
                        and row["readout_rule"] == POLICY["rule"] and row["threshold_hz"] == POLICY["threshold_hz"]
                        and row["readout_dwell_ms"] == POLICY["dwell_ms"]
                        and row["readout_gate_fraction"] == POLICY["gate_fraction"]
                        and row["readout_margin_hz"] == POLICY["margin_hz"], "Foreign or misaligned endpoint")
                rows[key] = row
        require(len(rows) == 1680 and len({i for i, _ in rows}) == 560
                and {row["source_id"] for row in rows.values()} == allowed,
                "Complete original source_0 support required")
        streams = {key: tuple(row[n] for n in ("source_id", "label", "noise_level", "slot", "native_seed"))
                   for key, row in rows.items()}
        require(support is None or support == streams, "Original two arms are not paired")
        support = streams
        paired_rows[arm] = rows
    banks = [read(verified(paired["native_bank"]))]
    for key in ("parent_measurement", "variance_parent_measurement"):
        parent = read(verified(paired[key]))
        banks.append(read(verified(parent["native_bank"])))
    inventories = {}
    for bank in banks:
        require(bank["status"] == "verified", "Archived physical bank failed verification")
        root = verified(bank["terminal_state"]).parent
        for candidate in bank["jobs"]:
            if "inventory" in candidate:
                verified(candidate["inventory"])
        for path in (root / "artifact_inventory").glob("*.json"):
            inv = read(path)
            ref = inv["ref"]
            require(inv["backup_complete"] and inv["version_number"] == 1,
                    "Exact-version inventory incomplete")
            inventories[ref] = (path, Path(inv["local_directory"]).resolve(),
                                {item["name"]: item for item in inv["files"]})
    return paired_rows, inventories, protocol["tasks"][TASK]["classes"], fold


def open_artifact(ref, batch, name, inventories, used):
    inventory, directory, files = inventories[ref]
    canonical = f"human_outputs/batches/batch_{batch:04d}/{name}"
    item = files[canonical]
    path = Path(item["local_path"]).resolve()
    io_path = _io_path(path)
    require(path.is_relative_to(directory) and item["backup_status"] in ("downloaded", "verified")
            and io_path.stat().st_size == item["downloaded_bytes"] and sha(io_path) == item["sha256"],
            "Archived activity or batch file differs")
    if str(inventory) not in used:
        used[str(inventory)] = bind(inventory)
    used[str(path)] = dict(path=str(path), sha256=item["sha256"], bytes=item["downloaded_bytes"])
    return io_path


def reachability(counts):
    """Return earliest per-winner eligible tick for any retiming of this unchanged readout."""
    require(counts.ndim == 3 and counts.shape[1:] == (4, SIMULATION_TICKS)
            and counts.dtype.kind in "ui" and np.min(counts) >= 0,
            "Integer spikes on the original full four-pool clock required")
    running = np.cumsum(counts, axis=-1, dtype=np.int64)
    running[..., WINDOW_TICKS:] -= running[..., :-WINDOW_TICKS].copy()
    winner = running.argmax(1)
    peak = running.max(1)
    eligible = (peak > THRESHOLD_COUNT) & ((running == peak[:, None]).sum(1) == 1)
    eligible[:, :ONSET_TICK] = False
    restart = np.ones_like(eligible)
    restart[:, 1:] = ~eligible[:, :-1] | (winner[:, 1:] != winner[:, :-1])
    ticks = np.arange(SIMULATION_TICKS)
    starts = np.maximum.accumulate(np.where(~eligible | restart, ticks, 0), axis=1)
    sustained = eligible & ((ticks - starts) >= WINDOW_TICKS)
    earliest = np.full((len(counts), 4), -1, dtype=np.int32)
    instantaneous = earliest.copy()
    for k in range(4):
        for mask, output in ((eligible, instantaneous), (sustained, earliest)):
            passed = mask & (winner == k)
            selected = passed.any(1)
            output[selected, k] = np.argmax(passed[selected], axis=1)
    return earliest, instantaneous


def record_arm(rows, inventories, used):
    batches = defaultdict(list)
    for row in rows.values():
        physical = row["physical_native_path"]
        batches[physical["ref"], physical["batch"]].append(row)
    records = []
    for (ref, batch), endpoints in sorted(batches.items()):
        meta = read(open_artifact(ref, batch, "batch.json", inventories, used))
        require(meta["native_seed"] == 2026110201 and meta["decision_readout_policy"] == POLICY,
                "Batch physical seed or original readout changed")
        slots = [row["slot"] for row in endpoints]
        require(len(set(slots)) == len(slots), "Physical batch slot repeated")
        with np.load(open_artifact(ref, batch, "activity.npz", inventories, used), allow_pickle=False) as file:
            clock, raw = file["time_ms"], file["pool_counts"]
            require(np.allclose(clock, np.arange(SIMULATION_TICKS) * DT_MS, atol=1e-9, rtol=0)
                    and raw.shape[1:] == (4, SIMULATION_TICKS), "Actual native activity clock or shape changed")
            starts, loose = reachability(raw[slots])
        for row, start, instant in zip(endpoints, starts, loose, strict=True):
            item = meta["items"][row["slot"]]
            require(all(row[key] == item[key] for key in ("index", "source_id", "repeat")),
                    "Stored raw count slot disagrees with the paired endpoint")
            allowed = np.flatnonzero(start >= 0)
            chosen = int(allowed[np.argmin(start[allowed])]) if len(allowed) else -1
            expected_latency = (start[chosen] - ONSET_TICK) * DT_MS / 1000. if chosen >= 0 else None
            require(chosen == row["choice"] and
                    (row["L_s"] is None if chosen == -1 else abs(row["L_s"] - expected_latency) < 1e-9),
                    "Integer raw-trace replay does not reproduce the saved first choice/time")
            records.append(dict(index=row["index"], repeat=row["repeat"], label=row["label"],
                                noise=row["noise_level"], chosen=chosen,
                                earliest_valid_ticks=start.tolist(), earliest_no_dwell_ticks=instant.tolist()))
    return records


def summarize(records, classes):
    cells = []
    for level in NOISES:
        for label, cls in enumerate(classes):
            paths = [row for row in records if row["label"] == label and row["noise"] == level]
            require(len(paths) == 84, "Balanced 28 images by three repeats required per class/noise")
            item = dict(noise=level, label=label, class_name=cls, paths=len(paths),
                        original_correct=sum(r["chosen"] == label for r in paths),
                        omissions=sum(r["chosen"] < 0 for r in paths))
            for name in ("earliest_valid_ticks", "earliest_no_dwell_ticks"):
                reachable = [set(i for i, tick in enumerate(r[name]) if tick >= 0) for r in paths]
                item[name] = dict(min_correct=sum(s == {label} for s in reachable),
                                  max_correct=sum(label in s for s in reachable),
                                  wrong_reachable_in_originally_correct=sum(
                                      r["chosen"] == label and bool(s - {label})
                                      for r, s in zip(paths, reachable, strict=True)))
            cells.append(item)
    return cells


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--plan", type=Path, required=True)
    cli.add_argument("--sha256", required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    require(sha(args.plan) == args.sha256, "Prospective plan digest differs")
    plan = read(args.plan)
    require(plan["schema"] == "goal37_k4_readout_reachability_plan_v1" and plan["source"] == bind(__file__)
            and plan["policy"] == POLICY and plan["arms"] == list(ARMS), "Exact fixed-readout plan required")
    for key in ("goal", "prior_costs", "prior_omission_review"):
        verified(plan[key])
    output = args.output.resolve()
    require(output.is_relative_to(ROOT.parent / "work") and output.parent.is_dir(), "Use output under work")
    with state_lock(output), reserve(ROOT.parent / "work/cpu_fit_slots", timeout=30):
        require(not output.exists(), "Preserve existing reachability report")
        cpu, wall = time.process_time(), time.monotonic()
        rows, inventories, classes, fold = load_inputs(plan)
        used, arms = {}, {}
        for arm in ARMS:
            records = record_arm(rows[arm], inventories, used)
            arms[arm] = dict(cells=summarize(records, classes), paths=records)
            print(json.dumps(dict(arm=arm, actual_paths=len(records), checked_files=len(used))), flush=True)
        write_json(output, dict(schema="goal37_k4_readout_reachability_result_v1", status="complete",
            recorded_at=datetime.now(timezone.utc).isoformat(), plan=bind(args.plan),
            task=TASK, original_ownTRAIN_signature=fold["train_signature"], classes=classes,
            arms=arms, verified_raw_artifacts=list(used.values()), actual_paths=3360,
            fixed_original_readout=POLICY, dt_ms=DT_MS, no_dwell_is_descriptive_upper_bound=True,
            scope="Retiming while preserving the original unique >20Hz 50ms sustained winners. "
                  "The oracle may choose a different eligible tick on each path and is not a causal policy. "
                  "No invented choices for trajectories with no eligible winner. Native endpoints unchanged.",
            raw_human_rows_opened=False, outer_held_outcomes_scored=False, new_native_paths=0,
            actual_process_seconds=time.process_time() - cpu, wall_seconds=time.monotonic() - wall,
            human_fit_accepted=False, goal_complete=False))


if __name__ == "__main__":
    main()
