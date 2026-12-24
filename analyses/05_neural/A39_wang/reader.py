"""Audit the first native R10 crossing and the stages preceding each timeout.

Runs on released integer spike counts. No parameter changes, neural simulation,
fitted contrasts or trial-level outputs. Times are 0.1 ms circuit ticks internally.
"""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RELEASE = HERE.parents[2] / "publication/r10"
sys.path.insert(0, str(RELEASE))
import replay

END = 5667
# protocol.json supplies all reader parameters except the four-choice onset gate.
# validation_analysis.py uses HORIZON_TICKS=5668 for the three-choice reader.
LAST = {"3class": END, "4class": 29999}
ARCHIVES = {
    "3class": "threeclass_142_locked_R10_20261122_01/native_raw",
    "4class": ("unit_wang_4class_R10_20261122_01/yasharrs_v1/extracted/"
               "native_engine/all720_fresh_final_R10/prelocked_fourclass_R10"),
}


def read_rule(task):
    protocol = replay.read(RELEASE/task/"protocol.json")
    cfg = protocol["reader" if task == "3class" else "readout"]
    size = 120 * int(task[0])
    scale = size * cfg["window_ms"] / 1000
    return dict(pool_size=size, window_ms=cfg["window_ms"], threshold_hz=cfg["threshold_hz"],
                gap_hz=cfg["gap_hz"], gate_ms=cfg.get("gate_ms", 50.),
                dwell_ms=cfg["dwell_ms"], deadline_ms=LAST[task]/10,
                min_top=int(np.floor(scale * cfg["threshold_hz"] + 1e-9)) + 1,
                min_gap=int(np.floor(scale * cfg["gap_hz"] + 1e-9)) + 1)


def first(mask):
    return np.where(mask.any(axis=1), mask.argmax(axis=1), -1)


def audit(counts, cfg, expected=None):
    """Inspect only through the first decision, or through the deadline if unresolved."""
    width, gate, dwell, end = [round(10*cfg[f"{x}_ms"]) for x in ("window","gate","dwell","deadline")]
    scale = cfg["pool_size"] * width / 10000
    n = len(counts)
    ii = np.arange(n)
    # Count at tick t covers [max(0, t+1-width), t] with a fixed full-window divisor.
    s = np.cumsum(counts[:, :, :end+1], axis=2, dtype=np.int32)
    s[:, :, width:] -= s[:, :, :-width].copy()
    winner = s.argmax(axis=1).astype(np.int8)
    top = s.max(axis=1)
    np.put_along_axis(s, winner[:, None], -1, axis=1)
    gap = top - s.max(axis=1)
    del s
    rate = top >= cfg["min_top"]
    sep = gap >= cfg["min_gap"]
    joint = rate & sep
    pre = joint[:, :500].any(axis=1)
    for a in (rate, sep, joint):
        a[:, :gate] = False
    clock = np.arange(end+1, dtype=np.int32)
    # A qualifying run must keep the same leader and satisfy both strict tests.
    starts = np.zeros_like(joint)
    starts[:, 1:] = joint[:, 1:] & (~joint[:, :-1] | (winner[:, 1:] != winner[:, :-1]))
    elapsed = clock - np.maximum.accumulate(np.where(starts, clock, 0), axis=1)
    tick = first(joint & (elapsed >= dwell))
    hit = tick >= 0
    chosen = np.where(hit, winner[ii, tick], -1)
    if expected is None:  # Control trials have no row in the published data arrays.
        return chosen, tick, pre
    np.testing.assert_array_equal(chosen, expected["choice"])
    np.testing.assert_array_equal(~hit, expected["timeout"])
    np.testing.assert_array_equal(pre, expected["pre_stimulus_crossing"])
    assert not pre.any() and not expected["tie"].any()
    for key, vals in (("crossing_time_ms", tick / 10),
                      ("neural_latency_ms", (tick-500)/10),
                      ("dwell_window_start_ms", (tick-dwell)/10),
                      ("confidence_rate_gap_hz", gap[ii, tick] / scale)):
        np.testing.assert_allclose(np.where(hit, vals, np.nan), expected[key],
                                   atol=2e-12, rtol=0, equal_nan=True)

    stop = np.where(hit, tick, end)
    active = clock <= stop[:, None]
    rate &= active
    sep &= active
    joint &= active
    starts &= active
    t_rate = first(rate)
    t_joint = first(joint)
    first_lead = np.where(t_joint >= 0, winner[ii, t_joint], -1)
    n_runs = starts.sum(1)
    best_run_ticks = np.where(joint, elapsed, -1).max(1)
    rate_deficit = cfg["min_top"] - top[:, gate:].max(1)
    gap_deficit = cfg["min_gap"] - np.where(rate, gap, -1).max(1)
    # These deficits are defined only for the applicable unresolved paths.
    no_rate = t_rate < 0
    gap_miss = (t_rate >= 0) & (t_joint < 0)
    dwell_miss = (~hit) & (t_joint >= 0)
    assert np.array_equal(no_rate | gap_miss | dwell_miss, ~hit)
    assert np.all(rate_deficit[no_rate] > 0) and np.all(gap_deficit[gap_miss] > 0)
    assert np.all(best_run_ticks[dwell_miss] < dwell) and np.all(best_run_ticks[hit] == dwell)
    delay = tick - dwell - t_joint
    retry = (t_joint >= 0) & (~hit | (delay > 0))
    # Diagnose exactly the first broken run. A new winner may satisfy both
    # tests but still reset the clock. Ignore all samples after a choice.
    broken = first(active & (clock > t_joint[:, None]) &
                   (~joint | (winner != first_lead[:, None])))
    interrupted = retry & (broken >= 0)
    lost_rate = interrupted & ~rate[ii, broken]
    lost_gap = interrupted & ~sep[ii, broken]
    switched = interrupted & joint[ii, broken]
    assert np.array_equal(interrupted, lost_rate | lost_gap | switched)
    assert np.all(broken[interrupted] <= t_joint[interrupted] + dwell)
    changed = hit & (first_lead != chosen)
    target = expected["label"]
    assert np.all(~changed | retry)
    assert np.all((delay[hit] > 0) == (n_runs[hit] > 1))
    assert np.all(t_rate[hit] <= t_joint[hit])
    assert np.array_equal((tick == gate+dwell), (t_joint == gate) & (n_runs == 1) & hit)
    return pd.DataFrame(dict(
        correct=chosen == expected["label"], error=hit & (chosen != expected["label"]),
        resolved=hit, timeout=~hit, at_floor=tick == gate+dwell, after_input=tick > END,
        rate_at_gate=rate[:, gate], joint_at_gate=joint[:, gate],
        never_rate=no_rate, never_gap=~sep.any(1), never_joint=t_joint < 0,
        rate_no_gap=gap_miss, dwell_short=dwell_miss,
        near_rate=no_rate & (rate_deficit == 1), near_gap=gap_miss & (gap_deficit == 1),
        near_dwell=dwell_miss & (best_run_ticks == dwell-1),
        short_run_at_deadline=dwell_miss & joint[:, end],
        first_eligible=t_joint >= 0, initial_run_failed=retry,
        resolved_after_retry=hit & (delay > 0), first_leader_changed=changed,
        rival_to_target=changed & (chosen == target), target_to_rival=changed & (first_lead == target),
        rival_to_rival=changed & (chosen != target) & (first_lead != target),
        break_rate_only=lost_rate & ~lost_gap, break_gap_only=lost_gap & ~lost_rate,
        break_both=lost_rate & lost_gap, break_switch=switched, break_deadline=retry & ~interrupted,
        first_rate_ms=np.where(no_rate, np.nan, t_rate/10),
        first_joint_ms=np.where(t_joint >= 0, t_joint/10, np.nan),
        crossing_ms=np.where(hit, tick/10, np.nan),
        wait_rate_ms=np.where(hit, (t_rate-gate)/10, np.nan),
        extra_wait_gap_ms=np.where(hit, (t_joint-t_rate)/10, np.nan),
        retry_delay_ms=np.where(hit, delay/10, np.nan),
        gap_at_choice_hz=np.where(hit, gap[ii,tick] / scale, np.nan),
        top_at_choice_hz=np.where(hit, top[ii,tick] / scale, np.nan),
        rate_shortfall_counts=np.where(no_rate, rate_deficit, np.nan),
        gap_shortfall_counts=np.where(gap_miss, gap_deficit, np.nan),
        dwell_shortfall_ms=np.where(dwell_miss, (dwell-best_run_ticks)/10, np.nan)))


def controls(task, cfg, z, counts):
    """Recalculate the published control criteria separately in every repeat."""
    k = int(task[0])
    bg, pref = (z["phase"] == name for name in ("background", "preferred"))
    assert bg.sum() == pref.sum() == 20
    rates = z["input_bin_rates_hz"]
    assert not rates[bg].any()
    label = np.arange(20) % k
    np.testing.assert_array_equal(rates[pref].sum(1).argmax(1), label)
    background, _, pre_bg = audit(counts[bg], cfg)
    selected, tick, pre_pref = audit(counts[pref], cfg)
    success = selected == label
    n_bg = (background >= 0).sum()
    n_pref = (selected >= 0).sum()
    recall = [success[label == j].mean() for j in range(k)]
    passed = n_bg <= 1 and n_pref >= 10 and success.mean() > 1/k and min(recall) > 0
    return dict(task=task, repeat=int(z["repeat"]), background=20, background_choices=n_bg,
                preferred=20, preferred_choices=n_pref, preferred_correct=success.sum(),
                lowest_pool_recall_pct=100*min(recall),
                median_preferred_ms=np.median(tick[tick >= 0])/10 if n_pref else np.nan,
                pre_stimulus=pre_bg.sum()+pre_pref.sum(), controls_pass=int(passed))


def load(task, raw):
    replay.verify_release(task)
    cfg = read_rule(task)
    with np.load(RELEASE/"reference/aggregate_reference.npz") as z:
        cats, y, levels = [z[task+"__"+k] for k in ("classes","labels","noise")]
    with np.load(RELEASE/task/"expected.npz") as z:
        exp = {key: z[key] for key in ("choice","timeout","tie","pre_stimulus_crossing",
               "crossing_time_ms","neural_latency_ms","dwell_window_start_ms","confidence_rate_gap_hz")}
        repeat = z["repeat" if task == "3class" else "repeat_ids"].astype(int)
        image = z["image_indices_0"].astype(int)
    exp["label"] = y[image]
    lookup = {(r, i): row for row, (r, i) in enumerate(zip(repeat, image))}
    assert len(lookup) == len(image) == 10 * len(y)
    hashes = replay.read(RELEASE/"artifact_sha256.json")
    files = sorted(p for p in hashes if p.startswith(task+"/raw/r") and p.endswith(".npz"))
    assert len(files) == (50 if task == "3class" else 60)
    chunks, checks = [], []
    for name in files:
        src = raw / Path(name).name
        replay.check_file(src, hashes[name])
        with np.load(src, allow_pickle=False) as z:
            assert int(z["pool_size"]) == cfg["pool_size"]
            np.testing.assert_allclose(z["time_ms"], np.arange(30000)/10, rtol=0, atol=1e-8)
            slots = np.flatnonzero(z["phase"] == "data")
            images = z["image_indices_0"][slots]
            rep = int(z["repeat"])
            rows = np.array([lookup[rep, im] for im in images])
            counts = z["pool_counts"]
            assert counts.shape == (128,len(cats),30000) and counts.dtype == np.uint16
            if task == "3class":
                assert int(z["actual_native_ticks"]) == 30000
            if np.isin(z["phase"], ["background", "preferred"]).any():
                checks.append(controls(task, cfg, z, counts))
        for j in range(0,len(rows),24):
            ix = rows[j:j+24]
            data = counts[slots[j:j+24], :, :LAST[task]+1]
            chunk = audit(data, cfg, {key: v[ix] for key,v in exp.items()})
            chunk.index = ix
            chunks.append(chunk)
    df = pd.concat(chunks).sort_index()
    np.testing.assert_array_equal(df.index, np.arange(len(image)))
    for r in range(10):
        np.testing.assert_array_equal(np.sort(image[repeat == r]),np.arange(len(y)))
    df["category"] = cats[y[image]]
    df["replacement_pct"] = levels[image].astype(int)
    assert df.groupby(["category","replacement_pct"]).size().eq(360).all()
    assert sorted(row["repeat"] for row in checks) == list(range(10))
    return cfg, df, len(files), checks


def summarize(df, cfg):
    result = {col:int(df[col].sum()) for col in df.select_dtypes(include="bool")}
    result["paths"] = len(df)
    hit = df[df.resolved]
    if len(hit):
        t = hit["crossing_ms"]
        for key in ("wait_rate_ms","extra_wait_gap_ms","retry_delay_ms","gap_at_choice_hz",
                    "top_at_choice_hz","crossing_ms"):
            result["mean_"+key] = hit[key].mean()
        result["median_crossing_ms"] = t.median()
        result["p90_crossing_ms"] = t.quantile(.90)
        budget = hit[["wait_rate_ms","extra_wait_gap_ms","retry_delay_ms"]].sum(axis=1)
        np.testing.assert_allclose(budget + cfg["gate_ms"] + cfg["dwell_ms"], t, rtol=0, atol=1e-10)
    for key in ("rate_shortfall_counts","gap_shortfall_counts","dwell_shortfall_ms"):
        v = df[key].dropna()
        result["median_"+key] = v.median() if len(v) else np.nan
    assert result["never_joint"] == result["never_rate"] + result["rate_no_gap"]
    assert result["timeout"] == result["never_joint"] + result["dwell_short"]
    assert result["first_eligible"] == result["resolved"] + result["dwell_short"]
    assert result["initial_run_failed"] == result["resolved_after_retry"] + result["dwell_short"]
    assert result["initial_run_failed"] == sum(v for k,v in result.items() if k.startswith("break_"))
    assert result["first_leader_changed"] == sum(result[k] for k in
        ("rival_to_target","target_to_rival","rival_to_rival"))
    return result


def run(args):
    tables = {"rules": [], "summary": [], "cells": [], "outcomes": [], "timing": [], "controls": []}
    for task in LAST:
        raw = args.assets/task/"raw" if args.assets else args.workspace/"output"/ARCHIVES[task]
        cfg, df, batches, checks = load(task, raw)
        tables["controls"].extend(checks)
        print(task, batches, "native batches, matched", len(df), "paths", flush=True)
        tables["rules"].append(dict(task=task, batches=batches, verified_paths=len(df), **cfg))
        levels = ["all"] + sorted(df.replacement_pct.unique())
        for level in levels:
            sub = df if level == "all" else df[df.replacement_pct == level]
            key = dict(task=task, category="all", replacement_pct=level)
            tables["summary"].append(dict(**key, **summarize(sub, cfg)))
            if level != "all":
                for cat, group in sub.groupby("category"):
                    tables["cells"].append(dict(task=task, category=cat, replacement_pct=level,
                                                **summarize(group, cfg)))
            for col in ("correct","error","timeout","at_floor","after_input"):
                if sub[col].any():
                    tables["outcomes"].append(dict(**key, subset=col, **summarize(sub[sub[col]], cfg)))
            times = {50., 66.7, 90.9, 101.7, 114.7, 125., 150., 195., 250., 300., 400.,
                     500., 566.7, 750., 1000., 2000., 2999.9, cfg["gate_ms"]+cfg["dwell_ms"]}
            for t in sorted(x for x in times if cfg["gate_ms"] <= x <= cfg["deadline_ms"]):
                crossed = sub.crossing_ms <= t
                tables["timing"].append(dict(**key, through_ms=t, paths=len(sub),
                    rate_reached=(sub.first_rate_ms <= t).sum(), joint_reached=(sub.first_joint_ms <= t).sum(),
                    decided=crossed.sum(), correct=(crossed & sub.correct).sum(), error=(crossed & sub.error).sum(),
                    still_open=(~crossed).sum()))
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        frame = pd.DataFrame(rows)
        frame.to_csv(args.out/f"reader_{name}.csv", index=False, float_format="%.12g", lineterminator="\n")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions to validate the native readout")
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--assets", type=Path, help="Parent of extracted 3class and 4class folders")
    source.add_argument("--workspace", type=Path, help="Parent of the original output archive")
    parser.add_argument("--out", type=Path, required=True, help="Directory for aggregate CSV files")
    run(parser.parse_args())
