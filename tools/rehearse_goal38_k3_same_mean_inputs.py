"""Rehearse the registered K3 pool-common input on exact protected t11 TRAIN schedules."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

from tools.validate_goal38_reporting_folds import checked, require

import numpy as np

from bridge.schedule import construct_schedule
from decision.config import WangConfig
from decision.goal38_pool_common_sensory import FORCE_EVENT, FORCE_QUIET, PRIVATE, mode_table
from decision.inputs import RateSchedule
from tools.compare_goal38_sensory_reporting import save_new
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.replay_goal38_fixed_reporting_repeats import Archive, rows


TASK = "3class"
PROTECTED_REPEATS_SHA = "c21288a1a98a77a5bd04d38a1d1fb0cf30ac940b3615cdc28aabe95344a5f1ff"
LEVELS = (.68, .74, .80, .86, .92)
RHO = 1 / 239


def moments(rates, modes, cfg):
    """Count conditional deviations induced by the single fixed common-mode program."""
    chance = rates * cfg.dt_ms / 1000.
    count = cfg.pool_size
    valid = np.isin(modes, (PRIVATE, FORCE_QUIET, FORCE_EVENT)).all()
    require(valid and np.isfinite(chance).all() and np.min(chance) >= 0 and np.max(chance) <= 1
            and not np.any((modes == FORCE_EVENT) & (chance == 0)), "Invalid sensory input or common-mode program")
    base = count * chance.sum(axis=0)
    switch = modes != PRIVATE
    forced = (modes == FORCE_EVENT).sum(axis=0)
    delta = count * (forced - np.where(switch, chance, 0.).sum(axis=0))
    return base, delta, switch.sum(axis=0), forced


def summarize(records):
    base = np.asarray([r["baseline_expected_events"] for r in records])
    delta = np.asarray([r["conditional_difference"] for r in records])
    totals = base.sum(axis=1)
    relative = np.divide(delta.sum(axis=1), totals, out=np.zeros(len(records)), where=totals > 0)
    ratio = lambda a, b: None if b == 0 else float(a / b)
    return dict(paths=len(records), conditional_total_difference_fraction=ratio(delta.sum(), base.sum()),
        conditional_pool_difference_fraction=[ratio(a, b) for a, b in zip(delta.sum(0), base.sum(0), strict=True)],
        median_abs_path_total_difference_fraction=float(np.median(np.abs(relative))),
        p95_abs_path_total_difference_fraction=float(np.percentile(np.abs(relative), 95)),
        max_abs_path_total_difference_fraction=float(np.max(np.abs(relative))),
        switches=sum(sum(r["switches"]) for r in records), shared_volleys=sum(sum(r["shared_volleys"]) for r in records))


def run(audit_ref, output):
    require(audit_ref["sha256"] == PROTECTED_REPEATS_SHA, "Exact archived t11 physical repeat proof required")
    prior = read(checked(audit_ref))
    require(prior["exact_same_physical_identity"] and not prior["held_outcomes_read"]
            and prior["physical_equivalence"]["exact_all_repeat_input_program_matches"] == 450,
            "Preserve the verified, unchanged protected t11 input")
    registration = read(checked(prior["registration"]))
    source = registration["input_proofs"]
    protocol = read(checked(source["protocol"]))["tasks"][TASK]["folds"]["source"][0]
    cfg = WangConfig(3, batch_size=20, dt_ms=.1, duration_ms=3000., stim_on_ms=50., stim_off_ms=1050.,
                     seed=2026110201)
    require(cfg.to_dict() == prior["physical_equivalence"]["runtime_config"] and cfg.pool_size == 240,
            "Original full t11 clock and physical slot geometry changed")
    jobs = {job["kernel_slug"]: job for job in read(checked(source["neutral_jobs"]))["jobs"]}
    archive = Archive([source[f"neutral_inventory_{i}"] for i in range(3)], jobs, TASK)
    endpoints = rows(source["neutral_endpoints"])
    require(len(endpoints) == 450 and len({(r["index"], r["repeat"]) for r in endpoints}) == 450
            and len({r["index"] for r in endpoints}) == 150 and {r["repeat"] for r in endpoints} == {0, 1, 2}
            and {r["source_id"] for r in endpoints} <= set(protocol["train_ids"])
            and Counter((r["label"], r["noise_level"]) for r in endpoints)
                == Counter({(label, level):30 for label in range(3) for level in LEVELS}),
            "The original balanced 150 ownTRAIN images and all three physical repeats are required")
    with np.load(checked(source["frozen_inputs"]), allow_pickle=False) as data:
        original_rates = dict(zip(data["index"], data["physical_additional_rates_Hz"], strict=True))
    batches = defaultdict(list)
    for row in endpoints:
        p = row["physical_native_path"]
        require(p["version"] == 1 and p["seed"] == cfg.seed and p["slot"] == row["slot"] == row["expected_slot"],
                "Exact archived physical input path required")
        batches[p["ref"], p["batch"]].append(row)

    records = []
    seen = defaultdict(set)
    for (ref, batch), batch_rows in sorted(batches.items()):
        prefix = f"human_outputs/batches/batch_{batch:04d}/"
        meta = read(archive.get(ref, prefix+"batch.json"))
        with np.load(archive.get(ref, prefix+"activity.npz"), allow_pickle=False) as data:
            evidence = data["input_evidence"]
            gain = float(data["gain_hz"])
        require(meta["index"] == batch and meta["native_seed"] == cfg.seed
                and meta["input_window_ms"] == [50., 1050.] and evidence.shape == (20, 30, 3),
                "Archived input rates or window changed")
        rates = construct_schedule(evidence, gain, offset_ms=1050.)
        program = mode_table(cfg, RateSchedule(rates), RHO).reshape(30000, 20, 4)
        require(not program[:500].any() and not program[10500:].any() and not program[:, :, 3].any(),
                "Common events leaked outside the sensory window or into a nonselective pool")
        expected, delta, switches, volleys = moments(rates[500:10500], program[500:10500, :, :3], cfg)
        for row in batch_rows:
            slot, index = row["slot"], row["index"]
            item = meta["items"][slot]
            require(meta["setting"] == row["setting"]
                    and all(item[name] == row[name] for name in ("index", "source_id", "label", "noise_level", "repeat"))
                    and np.array_equal(evidence[slot]*gain, original_rates[index]),
                    "Protected t11 signal, stimulus or physical repeat changed")
            seen[index].add(slot)
            records.append(dict(index=index, repeat=row["repeat"], slot=slot, noise=row["noise_level"], label=row["label"],
                                baseline_expected_events=expected[slot].tolist(),
                                conditional_difference=delta[slot].tolist(), switches=switches[slot].tolist(),
                                shared_volleys=volleys[slot].tolist(), archived_path=row["physical_native_path"]))
    require(len(records) == 450 and all(len(slots) == 3 for slots in seen.values()),
            "Every stimulus needs its three actual archived slots")
    return save_new(output, dict(schema="goal38_k3_t11_same_mean_input_rehearsal_v1",
        status="verified_input_moments_not_native_simulation", source=bind(__file__), protected_repeats=audit_ref,
        archive=archive.used, baseline_physical_config=cfg.to_dict(), rho=RHO,
        expected_mean_ratio=1., theoretical_per_tick_pool_variance_ratio=1.+(cfg.pool_size-1)*RHO,
        original_stimuli=150, exact_paired_programs=450, overall=summarize(records),
        by_class_noise=[dict(label=label, noise=noise, **summarize(
            [row for row in records if row["label"] == label and row["noise"] == noise]))
            for label in range(3) for noise in LEVELS],
        by_path=records, human_outcomes_opened=False, new_native_paths=0, new_fits=0,
        mean_interpretation="Mean is preserved over common-switch and private source randomness. The conditional "
                            "differences describe this one fixed common stream and integrate expected private events; "
                            "they are not observed spikes or new independent seeds.",
        recorded_at=now()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--archive-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(run(bind(args.archive_audit), args.output.resolve()))
