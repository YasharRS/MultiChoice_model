"""Registered interim R3 confidence display; reference-only maps, no selection.

--prepared PREPARED --protocol REGISTRATION --compatibility REVIEW --output NEW_DIR
Uses only the two completed banks pinned by the compatibility review. Neither
the final public evaluator nor its R10-only native reader is called or changed.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
from threadpoolctl import threadpool_limits
from tools import evaluate_masked_wang_confidence as pure

PURE_SHA = "1248e9d9cd246e01857d5227ee3e4d572a383b60db4675c8f880bc2e720b2de4"
PROTOCOL_SHA = "c7e35b27ca516ef485b29b0ad89eaf24d21a56ffbbe092139e04173b561ef4f0"
REPEATS = (0, 1, 2)
require, pin, checked = pure.require, pure.pin, pure.checked


def save(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return pin(path)


def native_R3_view(rows, target):
    """An explicit full-grid R3 reader; apply C1 only after complete admission."""
    images, seen = defaultdict(list), set()
    k = len(target["classes"])
    require(len(target["image_ids"]) == (540 if k == 3 else 720), "Current full native image grid required")
    for row in rows:
        index, repeat, label = row["index"], row["repeat"], row["label"]
        choice, tie, timeout = row["choice"], row["tie"], row["timeout"]
        require(type(index) is int and type(repeat) is int and repeat in REPEATS
                and index in target["image_ids"] and (index, repeat) not in seen
                and type(label) is int and 0 <= label < k
                and target["image_metadata"][str(index)] == [row["source_id"], row["noise_level"], label]
                and type(choice) is int and type(tie) is bool and type(timeout) is bool
                and ((0 <= choice < k and not tie and not timeout) or (choice == -1 and tie != timeout)),
                "Actual R3 path identity, outcome or repeat coverage differs")
        if choice >= 0:
            require(type(row.get("gap_hz")) in (int, float) and math.isfinite(row["gap_hz"])
                    and row["gap_hz"] >= 0, "Unique R3 confidence requires its actual finite nonnegative gap")
        seen.add((index, repeat))
        images[index].append(row)
    require(seen == {(i, r) for i in target["image_ids"] for r in REPEATS}, "Complete actual R3 image grid required")
    design = pure.describe(rows, expected_image_ids=target["image_ids"], expected_repeat_ids=list(REPEATS))
    require(design["all_images_have_distinct_actual_streams_across_repeats"], "Repeated seed/slot stream within an image")
    groups, unique = defaultdict(list), []
    mask = set(target["confidence_valid_image_ids"])
    for row in rows:
        if row["index"] in mask and row["choice"] >= 0:
            groups[row["noise_level"], row["label"], row["repeat"]].append(len(unique))
            unique.append(row)
    return dict(rows=rows, images=images, groups=groups, unique=unique,
                gaps=np.array([r["gap_hz"] for r in unique]), sampling_design=design)


def summarize(human, native, target, mapping):
    values = pure.apply(mapping, native["gaps"])
    require(np.isfinite(values).all() and np.all((0 <= values) & (values <= 100)), "Invalid mapped confidence")
    cells = pure.cell_predictions(values, native, human["cells"])
    maximum = 0.
    output = []
    for key, h in human["cells"].items():
        draws = [float(np.mean(values[native["groups"][*key, r]])) for r in REPEATS]
        manual = pure.moments(draws)
        for name in ("mean", "SEM"):
            maximum = max(maximum, abs(manual[name]-cells[key][name]))
        people = {p: float(np.mean(v)) for p, v in human["groups"][key].items()}
        output.append(dict(noise_level=key[0], label=key[1], human=h, human_person_means=people,
                           native=dict(cells[key], repeat_means=draws),
                           raw_gap_hz=dict(pure.moments([float(np.mean(native["gaps"][native["groups"][*key, r]])) for r in REPEATS]),
                               repeat_means=[float(np.mean(native["gaps"][native["groups"][*key, r]])) for r in REPEATS])))
    require(maximum < 1e-12, "Independent per-repeat mapped moment parity failed")
    mae = float(np.mean([abs(c["native"]["mean"]-c["human"]["mean"]) for c in output]))
    return dict(cells=output, MAE_confidence_points=mae, maximum_mean_SEM_parity_error=maximum)


def panel_series(cells, label, arm):
    result = []
    for noise in pure.NOISES:
        part = [c for c in cells if c["noise_level"] == noise and (label is None or c["label"] == label)]
        if arm == "human":
            people = sorted(set.intersection(*(set(c["human_person_means"]) for c in part)))
            require(len(people) == 20, "Pooled confidence needs matched person labels")
            draws = [float(np.mean([c["human_person_means"][p] for c in part])) for p in people]
        else:
            draws = [float(np.mean([c["native"]["repeat_means"][r] for c in part])) for r in REPEATS]
        result.append(dict(noise_level=noise, **pure.moments(draws), draws=draws))
    return result


def render(task, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    k = len(task["classes"])
    for pooled in (True, False):
        count = 1 if pooled else k
        fig, axes = plt.subplots(count, 2, figsize=(13, 6.6 if pooled else 3*k+3), squeeze=False, sharex=True, sharey=True)
        fig.subplots_adjust(left=.075, right=.985, top=.72 if pooled else .82,
                            bottom=.28 if pooled else .15, hspace=.38, wspace=.19)
        fig.suptitle(f"{k}-choice task | interim R3 confidence", y=.98, fontsize=19, fontweight="bold")
        fig.text(.53, .925 if pooled else .94, "Both maps fitted on reference θ0 only, then frozen for the tested circuit", ha="center", fontsize=11)
        fig.text(.53, .875 if pooled else .905,
                 f"C1 human: {task['valid_C_rows']:,} rows / {task['C1_images']} images · full native grid checked before masking", ha="center", fontsize=10)
        handles = []
        for col, family in enumerate(pure.FAMILIES):
            fit = task["families"][family]
            for row in range(count):
                ax = axes[row, col]
                title = "Pooled · equal class weights" if pooled else task["classes"][row].capitalize()
                ax.set_title(title+" · "+family.capitalize())
                if fit["valid"]:
                    for role, color, marker, line in (("human", "#192d41", "o", "-"), ("reference", "#84909e", "^", "--"), ("candidate", "#008c95", "s", "--")):
                        series = panel_series(fit["arms"]["reference" if role == "human" else role]["cells"], None if pooled else row, role)
                        label = {"human": "Human C1", "reference": "Reference θ0", "candidate": task["candidate_label"]}[role]
                        artist = ax.errorbar([100*c["noise_level"] for c in series], [c["mean"] for c in series], yerr=[c["SEM"] for c in series],
                            label=label, color=color, marker=marker, linestyle=line, linewidth=1.9, markersize=5, capsize=3)
                        if col == row == 0:
                            handles.append(artist)
                    if row == 0:
                        ax.text(.02, .035, f"Cell MAE: ref {fit['arms']['reference']['MAE_confidence_points']:.2f} · tested {fit['arms']['candidate']['MAE_confidence_points']:.2f} points", transform=ax.transAxes, fontsize=8, color="#566373")
                else:
                    ax.text(.5, .5, "Calibration invalid — no mapped values", ha="center", transform=ax.transAxes)
                ax.set_ylim(0, 103)
                ax.set_xticks([100*n for n in pure.NOISES])
                ax.grid(alpha=.35, color="#b6c1ca")
                ax.set_ylabel("Confidence (0–100)")
                if pooled or row == count-1:
                    ax.set_xlabel("Gray-pixel noise (%)")
        fig.legend(handles, [h.get_label() for h in handles], loc="upper center", bbox_to_anchor=(.53, .82 if pooled else .875), ncol=3, frameon=False)
        y = .205 if pooled else .105
        support = task["coverage"]
        fig.text(.075, y, f"Unique C1 paths: ref {support['reference']['unique_C1_paths']}/{support['reference']['C1_paths']} · tested {support['candidate']['unique_C1_paths']}/{support['candidate']['C1_paths']}; ties/timeouts undefined, no imputation.", fontsize=9)
        fig.text(.075, y-.04 if pooled else y-.026, "Bars: between-person SEM (human); descriptive SEM of 3 native repeat means. "+("W0 rotations share one master seed." if k == 4 else "K3 uses three master seeds."), fontsize=9)
        fig.text(.075, y-.08 if pooled else y-.052, "Same-cohort reference calibration, not independent prediction or final R10. Confidence stays outside circuit cost and selection.", fontsize=9, color="#985022")
        for extension in ("png", "svg"):
            fig.savefig(output/f"{task['task']}_confidence_{'pooled' if pooled else 'by_class'}.{extension}", dpi=170, facecolor="white")
        plt.close(fig)


def run(prepared, protocol, compatibility, output):
    output = Path(output)
    require(not output.exists(), "Interim output must be a new immutable directory")
    require(pin(pure.__file__)["sha256"] == PURE_SHA and pin(protocol)["sha256"] == PROTOCOL_SHA,
            "Registered pure evaluator or interim protocol changed")
    sources = {}
    def load(receipt):
        value = checked(receipt)
        sources[receipt["path"]] = pin(receipt["path"])
        return value
    registration = load(pin(protocol)); prep = load(pin(prepared)); compatible = load(pin(compatibility))
    require(pin(prep["current_models"]["path"])["sha256"] == prep["current_models"]["sha256"], "Frozen model parameters changed")
    sources[prep["current_models"]["path"]] = pin(prep["current_models"]["path"])
    require(registration["reference_only_calibration"] and registration["same_frozen_map_applied_to_candidate"]
            and not registration["confidence_in_circuit_cost"] and not registration["accepted"]
            and compatible["exact_compatible_frozen_mapping"] is None, "Explicit prospective interim-only calibration required")
    output.mkdir(parents=True)
    tasks = []
    cpu, wall = time.process_time(), time.monotonic()
    with pure.shared_numerical_slot(), threadpool_limits(limits=1):
        for task in ("3class", "4class"):
            support = compatible["current_raw_gap_support"][task]
            bank = load(support["bank"]); target = load(prep["tasks"][task]["target"])
            clock = load(prep["tasks"][task]["reference_lock"])
            inventory = load(bank["inventory"])
            load(bank["deployment"])
            require(inventory["session_status"] == "COMPLETE" and inventory["backup_complete"] is True
                    and inventory["listing_stale"] is False and bank["source_identity"]["task"] == task,
                    "Only the pinned completed source bank is eligible")
            replay = "baseline_working_replay_passed" if task == "3class" else "baseline_selected_replay_passed"
            require(bank["status"] == "independently_verified_native_bank" and bank[replay] is True
                    and len(bank["records"]) == 2 and clock["DT_slope"] == 1. and clock["confidence_in_objective"] is False,
                    "Actual completed R3 reference pair and unchanged fixed clock required")
            selection = load(target["input_pins"]["selection"]); manifest = load(selection["dataset_manifest"])
            dataset = selection["datasets"][task]
            require(dataset["sha256"] == target["input_pins"]["dataset"]["sha256"] == manifest["datasets"][task]["sha256"], "Selected C1 dataset differs")
            require(pin(dataset["path"])["sha256"] == dataset["sha256"], "Actual selected C1 CSV bytes changed")
            sources[dataset["path"]] = pin(dataset["path"])
            with pure.physical(dataset["path"]).open(encoding="utf-8-sig", newline="") as stream:
                human = pure.human_view(list(csv.DictReader(stream)), target, manifest["tasks"][task])
            views, coverage = {}, {}
            for role, record in zip(("reference", "candidate"), bank["records"], strict=True):
                validation = load(record["native_validation"])
                require(record["repeat_ids"] == list(REPEATS) and record["native_controls_eligible"] is True
                        and validation["synthetic"] is False and validation["fantasy"] is False
                        and validation["actual_native_execution"] is True
                        and all(validation.get(flag) is True for flag in ("kinetic_and_dual_gpu_replay_passed",
                            "runtime_schedule_and_parameters_verified", "strict_25_hz_redecoded", "seed_slot_and_full_coverage_verified"))
                        and validation["inventory"] == bank["inventory"] and validation["source_identity"] == bank["source_identity"]
                        and record["native_validation_sha256"] == record["native_validation"]["sha256"]
                        and record["filtered_target_sha256"] == target["target_sha256"]
                        and record["physical_trial_identity"] == validation["physical_trial_identity"], "Actual same-target native R3 proof required")
                views[role] = native_R3_view(load(record["endpoints"]), target)
                n = views[role]
                coverage[role] = dict(all_paths=len(n["rows"]), all_images=len(n["images"]), C1_paths=3*len(human["masked"]),
                    unique_C1_paths=len(n["unique"]), C1_supported_images=len({r["index"] for r in n["unique"]}),
                    C1_missing_images=sorted(human["masked"]-{r["index"] for r in n["unique"]}),
                    C1_ties=sum(r["tie"] for r in n["rows"] if r["index"] in human["masked"]),
                    C1_timeouts=sum(r["timeout"] for r in n["rows"] if r["index"] in human["masked"]), sampling=n["sampling_design"])
            expected = ((1234, 1232), (417, 417)) if task == "3class" else ((1670, 1674), (557, 558))
            require(tuple(coverage[r]["unique_C1_paths"] for r in views) == expected[0]
                    and tuple(coverage[r]["C1_supported_images"] for r in views) == expected[1], "Registered actual R3 confidence support differs")
            fitted = pure.fit_mappings(human, views["reference"])
            weights = []
            for row in views["reference"]["unique"]:
                key = row["noise_level"], row["label"]
                available = sum(bool(views["reference"]["groups"].get((*key, r))) for r in REPEATS)
                weights.append(1/available/len(views["reference"]["groups"][*key, row["repeat"]]))
            calibration = dict(reference_only=True, families=fitted["families"], process_seconds=fitted.get("process_seconds"),
                               wall_seconds=fitted.get("wall_seconds"), selected_family=None, both_families_displayed=True)
            item = dict(task=task, classes=target["classes"], C1_images=len(human["masked"]), valid_C_rows=sum(map(len, human["images"].values())),
                candidate_label="Tested inhibition 1.05" if task == "3class" else "Tested τI 10.5 ms", coverage=coverage, families={},
                DT_offset_s=clock["DT_offset_s"], DT_slope=1., bank=support["bank"], target=prep["tasks"][task]["target"],
                model_records=[dict(id=r["id"], parameters=r["intrinsic_parameters"], class_gain_spec=r["class_gain_spec"], endpoints=r["endpoints"], validation=r["native_validation"]) for r in bank["records"]])
            for family in pure.FAMILIES:
                fit = fitted["families"].get(family, dict(valid=False, parameters=None))
                item["families"][family] = dict(valid=fit["valid"], mapping=fit["parameters"], arms={})
                if fit["valid"]:
                    frozen = json.dumps(fit["parameters"], sort_keys=True)
                    for role in views:
                        item["families"][family]["arms"][role] = summarize(human, views[role], target, fit["parameters"])
                    require(json.dumps(fit["parameters"], sort_keys=True) == frozen, "Reference map changed on candidate")
                    require(abs(item["families"][family]["arms"]["reference"]["MAE_confidence_points"]-fit["calibration_MAE"]) < 1e-12,
                            "Reference objective does not reproduce pure calibration loss")
            save(output/f"{task}_maps.json", calibration)
            save(output/f"{task}_weights_support.json", dict(coverage=coverage,
                human_person_cell_weights=[dict(noise_level=n, label=l, person=p, valid_rows=len(v), weight_per_row=1/len(people)/len(v)) for (n,l),people in human["groups"].items() for p,v in people.items()],
                reference_native_histogram_weights=[dict(index=r["index"], repeat=r["repeat"], gap_hz=r["gap_hz"], weight=w) for r,w in zip(views["reference"]["unique"], weights, strict=True)],
                actual_C1_unique_paths={role:[dict(index=r["index"], repeat=r["repeat"], label=r["label"], noise_level=r["noise_level"], gap_hz=r["gap_hz"]) for r in n["unique"]] for role,n in views.items()}))
            save(output/f"{task}_plot_data.json", item)
            render(item, output)
            tasks.append(item)
    require(pin(pure.__file__)["sha256"] == PURE_SHA, "Final R10 evaluator source changed")
    for receipt in sources.values():
        require(pin(receipt["path"]) == receipt, "Confidence source changed while plotting")
    report = dict(schema="registered_interim_R3_reference_calibrated_confidence_v1", status="completed_descriptive_only",
        protocol=pin(protocol), compatibility=pin(compatibility), source=pin(__file__), pure_helper=pin(pure.__file__), sources=list(sources.values()),
        tasks=[dict(task=t["task"], coverage=t["coverage"], families={f:dict(valid=v["valid"], reference_MAE=v["arms"].get("reference",{}).get("MAE_confidence_points"), candidate_MAE=v["arms"].get("candidate",{}).get("MAE_confidence_points")) for f,v in t["families"].items()}) for t in tasks],
        actual_process_seconds=time.process_time()-cpu, wall_seconds=time.monotonic()-wall, shared_two_CPU_slot=True, numerical_threads=1,
        reference_only_fits=2, candidate_fits=0, family_selection=None, confidence_in_cost_or_selection=False, public_R10_guard_called_or_changed=False,
        accepted=False, new_GPU_runs=0, API_calls=0, live_model_history_or_parameter_changes=0)
    save(output/"report.json", report)
    save(output/"manifest.json", dict(schema="interim_R3_confidence_manifest_v1", files=[pin(p) for p in sorted(output.iterdir())], source=pin(__file__), accepted=False))
    return pin(output/"report.json")


def self_test():
    target = dict(classes=["a","b","c"], image_ids=list(range(540)), confidence_valid_image_ids=list(range(418)),
                  image_metadata={str(i):[str(i),.68,i%3] for i in range(540)})
    rows = [dict(index=i,repeat=r,label=i%3,source_id=str(i),noise_level=.68,choice=i%3,tie=False,timeout=False,gap_hz=1.,native_seed=10+r,slot=i%20,expected_slot=i%20) for r in REPEATS for i in range(540)]
    require(len(native_R3_view(rows,target)["unique"])==1254,"Synthetic R3 support")
    changes=[lambda x:x.pop(),lambda x:x.append(x[0]),lambda x:x[0].update(gap_hz=None),lambda x:x[0].update(gap_hz=-1.),lambda x:x[0].update(repeat=3),lambda x:x[0].update(source_id="other"),lambda x:x[540].update(native_seed=10)]
    for mutate in changes:
        changed=deepcopy(rows);mutate(changed)
        try:native_R3_view(changed,target)
        except ValueError:continue
        raise AssertionError("Invalid R3 fixture admitted")
    return dict(passed=8, fits=0, native_runs=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test",action="store_true")
    for name in ("prepared","protocol","compatibility","output"):
        parser.add_argument("--"+name,type=Path)
    args=parser.parse_args()
    print(json.dumps(self_test() if args.self_test else run(args.prepared,args.protocol,args.compatibility,args.output)))
