"""Replay both opposed class-column directions after one common silent first bin."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from tools import audit_goal44_k3_second_bin_switch as original
from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


SCHEMA = "goal44_k3_second_bin_opposed_column_capacity_v1"
PRIOR = original.OUT / "k3_second_bin_switch_01.json"
PRIOR_SHA = "ebdb20220e1a298313abee339c1addd68b4588ed0dbe5896ace7aa512a9079c2"
ARMS = (original.CENTER, original.ALTERNATIVE, "dog_minus_horse_plus")
ENDPOINTS = ("choice_jsd", "accuracy_mae", "max_response_bias", "ties", "timeouts")


def design():
    prior = original.frozen.fixed(PRIOR, PRIOR_SHA)
    prior_result = read(checked(prior))
    require(prior_result["analysis"]["patterns_also_passing_all_choice_protections"] == 0
            and not prior_result["outer_held_outcomes_opened"], "Exact earlier unqualified single-arm screen required")
    lock = read(checked(prior_result["registration"]))
    require(lock["branch_tick"] == original.PREFIX_END, "Keep the earlier physical switch boundary")
    return dict(schema=SCHEMA, status="locked_read_only_exploratory_replication",
                disclosure="An exploratory read-only console replay of this exact rule preceded the file lock. "
                           "This is a deterministic reproduction of that same rule, not prospective model selection.",
                source=bind(__file__), parent_source=bind(original.__file__), prior=prior,
                prior_registration=prior_result["registration"], matched_arms=list(ARMS),
                branch_tick=original.PREFIX_END,
                family="For an exactly silent first sensory bin common to all three recorded arms, "
                       "branch at bin two only if original bin-two rates are active. At or below one "
                       "normalized top-minus-runner margin cutoff select dog_plus_horse_minus. Above "
                       "it select dog_minus_horse_plus. Outside eligibility retain center. All repeats "
                       "of each image share the same assignment. No labels, noise, targets or future bins "
                       "enter the feature. Compare the full set of distinct response patterns.",
                validation="Match complete archived R3 arms, circuit, seed, slots, bin inputs, and observed "
                           "selective count prefix before accessing sealed ownTRAIN aggregates. Preserve the "
                           "prior focal and easy checks and all original choice guards in every represented "
                           "source group and pooled. Compare the noise-only control. No new threshold is selected.",
                limitations="Observed counts and shared physical prefix inputs do not attest a general serialized "
                            "network restart. This is an archive replay with neither a new native execution nor "
                            "a held evaluation. No deployable cutoff, confidence fit, or time fit.")


def exact_profiles(prior_lock):
    archived = original.archive
    column = read(checked(prior_lock["column_registration"]))
    bank_raw = read(checked(column["archive"]))
    bank = archived.check_bank(bank_raw)
    neutral = read(checked(column["neutral_registration"]))
    refs = neutral["input_proofs"]
    jobs = sorted(read(checked(bank_raw["jobs_manifest"]))["jobs"],
                  key=lambda row: row["native_plan"]["repeat_shard"])
    inventories = [archived.ColumnInventory(refs[f"neutral_inventory_{r}"]) for r in range(3)]
    require(len(jobs) == 3 and all(job["kernel_slug"] == inv.info["ref"]
                                  for job, inv in zip(jobs, inventories, strict=True)),
            "Exact archive repeat shards required")
    images = {row["index"]: row for row in jobs[0]["native_plan"]["pilot_selection"]["rows"]}
    require(len(images) == 150 and all(job["native_plan"]["pilot_selection"] == jobs[0]["native_plan"]["pilot_selection"]
                                      for job in jobs), "Original pilot images differ")
    require(all(bank[name]["candidate"]["circuit"] == bank[ARMS[0]]["candidate"]["circuit"] for name in ARMS),
            "Original recurrent circuit differs")
    arm_paths = [original.read_arm(name, column, bank, inventories, jobs, images) for name in ARMS]
    return images, arm_paths, neutral["original_margins"]


def exact_schedules(refs, images, arms):
    frozen = original.frozen
    samples, all_ids, folds = frozen.scope_metadata(refs)
    labels, noise, _, groups, _ = frozen.group_rows(samples, all_ids)
    locations = {i: j for j, i in enumerate(all_ids)}
    order = sorted(images)
    positions = [locations[i] for i in order]
    with np.load(checked(refs["frozen_t11_rates"]), allow_pickle=False) as z:
        np.testing.assert_array_equal(z["index"], all_ids)
        rates = z["physical_additional_rates_Hz"][positions, :2]
        ticks = 500 + np.r_[0, np.cumsum(np.rint(z["bin_lengths_seconds"] * 10000).astype(int))]
    require(ticks[:3].tolist() == [500, 833, 1167], "Original bin clock differs")
    silent = np.all(rates[:, 0] == 0., axis=1)
    outcomes = np.empty((len(ARMS), len(order), 3), dtype=int)
    for j, i in enumerate(order):
        require(samples[i]["source_id"] == images[i]["source_id"], "Image/source assignment differs")
        for r in range(3):
            paths = [arm[i, r] for arm in arms]
            center = paths[0]
            require(all(path[0] == center[0] and path[3] == center[3] for path in paths),
                    "Archived pair did not retain physical slot or gain")
            np.testing.assert_allclose(center[2] * center[3], rates[j], rtol=2e-15, atol=2e-13)
            if silent[j]:
                np.testing.assert_array_equal(center[2][0], np.zeros(3))
                for path in paths[1:]:
                    np.testing.assert_array_equal(path[2][0], center[2][0])
                    np.testing.assert_array_equal(path[4], center[4], err_msg="Selective count prefix differs")
            outcomes[:, j, r] = [path[1] for path in paths]
    second = np.sort(rates[:, 1], axis=1)
    total = second.sum(axis=1)
    eligible = silent & (total > 0.)
    cue = np.divide(second[:, -1] - second[:, -2], total, out=np.full(len(order), np.inf), where=eligible)
    return dict(all_ids=all_ids, positions=positions, folds=folds, all_groups=groups, labels=labels[positions],
                noise=noise[positions], groups=groups[positions], silent=silent, eligible=eligible,
                outcomes=outcomes, cue=cue)


def bound_patterns(schedules, margins, targets, prior_result):
    labels, noise, groups = (schedules[k] for k in ("labels", "noise", "groups"))
    original_choice, plus, minus = schedules["outcomes"]
    eligible, cue = schedules["eligible"], schedules["cue"]
    changed = eligible & np.any(plus != minus, axis=1)
    cutoffs = np.r_[-1., np.unique(cue[changed])]
    focal = (labels == 0) & (noise == .92)
    easy = (noise <= .74)[:, None] & (original_choice == labels[:, None])
    masks = {"pooled": np.ones(len(labels), dtype=bool), **{str(g): groups == g for g in (0, 1, 2)}}
    require(all(len(set(zip(labels[mask], noise[mask], strict=True))) == 15 for mask in masks.values()),
            "All 15 cells must be present in every assessment group")

    def scores(choices):
        native = np.eye(5)[choices].mean(axis=1)
        return {name: original.archive.grouped_native(targets[mask], native[mask], labels[mask], noise[mask], margins)
                for name, mask in masks.items()}

    baseline = scores(original_choice)
    previous = prior_result["analysis"]
    require(all(abs(baseline["pooled"][key] - previous["baseline"][key]) < original.TOL for key in ENDPOINTS)
            and int(schedules["silent"].sum()) == previous["first_silent_images"]
            and int(eligible.sum()) == previous["second_active_and_eligible_images"],
            "Prior eligibility or neutral choice scores differ")
    focal_before = int((original_choice[focal] == 1).sum())
    no_image = previous["no_image"]
    patterns = []
    for cutoff in cutoffs:
        paired = np.where((cue <= cutoff)[:, None], plus, minus)
        prediction = np.where(eligible[:, None], paired, original_choice)
        measured = scores(prediction)
        focal_gain = int((prediction[focal] == 1).sum()) - focal_before
        lost_easy = int((easy & (prediction != original_choice)).sum())
        failures = {name: [key for key in ENDPOINTS
                           if row[key] > baseline[name][key] + original.TOL]
                    for name, row in measured.items()}
        improvement = all(measured["pooled"][k] < min(baseline["pooled"][k], no_image[k]) - original.TOL
                          for k in ENDPOINTS[:2])
        patterns.append(dict(breakpoint=float(cutoff), responses_changed=int((prediction != original_choice).sum()),
                             focal_gain=focal_gain, lost_correct_easy=lost_easy, metrics=measured,
                             failed_guards=failures, pooled_better_than_center_and_no_image=improvement))
    preserves_focal_easy = [r for r in patterns if r["focal_gain"] > 0 and r["lost_correct_easy"] == 0]
    pooled_passes = [r for r in preserves_focal_easy if not r["failed_guards"]["pooled"]
                     and r["pooled_better_than_center_and_no_image"]]
    passed = sum(not any(row["failed_guards"].values()) for row in pooled_passes)
    return dict(images=len(labels), total_replayed_paths=3 * len(ARMS) * len(labels),
                common_zero_prefix_images=int(schedules["silent"].sum()), branch_eligible_images=int(eligible.sum()),
                common_zero_prefix_paths_per_arm=int(schedules["silent"].sum()) * 3,
                focal_original_dog=focal_before, focal_paths=int(focal.sum()) * 3,
                baseline=baseline, no_image=no_image, outcome_patterns=len(patterns),
                patterns_preserving_focal_and_easy=len(preserves_focal_easy),
                patterns_also_passing_pooled_guards=len(pooled_passes), all_group_qualified_patterns=passed,
                patterns=patterns)


def run(registration, digest, output):
    cpu, wall = process_time(), perf_counter()
    output = original.fresh(output)
    lock_ref = original.frozen.fixed(registration, digest)
    lock = read(checked(lock_ref))
    require({k: v for k, v in lock.items() if k != "recorded_at"} == design(), "Immutable replication lock differs")
    with reserve(original.frozen.WORK / "cpu_fit_slots", timeout=45):
        prior_result = read(checked(lock["prior"]))
        prior_lock = read(checked(lock["prior_registration"]))
        images, arms, margins = exact_profiles(prior_lock)
        refs = prior_lock["protected"]
        schedules = exact_schedules(refs, images, arms)
        y = original.frozen.own_train_targets(refs["sealed_ownTRAIN_counts"], schedules["all_ids"],
                                              schedules["all_groups"], schedules["folds"])[schedules["positions"]]
        result = bound_patterns(schedules, margins, y, prior_result)
    return save_new(output, dict(schema=SCHEMA, status="verified_exploratory_replication",
        registration=lock_ref, analysis=result, raw_human_rows_opened=False, outer_held_outcomes_opened=False,
        new_native_paths=0, deployable_cutoff_selected=False, process_seconds=process_time()-cpu,
        wall_seconds=perf_counter()-wall, recorded_at=now()))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    registration, execution = sub.add_parser("register"), sub.add_parser("run")
    for command in (registration, execution):
        command.add_argument("--output", type=Path, required=True)
    execution.add_argument("--registration", type=Path, required=True)
    execution.add_argument("--digest", required=True)
    args = vars(cli.parse_args())
    if args.pop("action") == "register":
        print(save_new(original.fresh(args["output"]), dict(**design(), recorded_at=now())))
    else:
        print(run(**args))

