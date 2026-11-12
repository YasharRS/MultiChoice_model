"""Count focal and protected choice effects in the full matched K4 intrinsic archive."""

from argparse import ArgumentParser
from time import perf_counter, process_time

import numpy as np

from behavioral.research.joint_intrinsic_domain import ORDER, coordinates
from tools import audit_goal44_k4_t6_first_bin_switch as fixed
from tools import audit_goal45_k4_fixed_total_pulse as pulse
from tools.audit_goal37_k4_omission_bound import outcome
from tools.compare_goal38_sensory_reporting import save_new
from tools.goal39_k4_archive import CLASSES, ENDPOINTS_SHA256, MAPPING_SHA256, TRAIN_SIGNATURE, WORK
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


OUT = pulse.OUT
PLAN = OUT / "K4_full_intrinsic_rival_archive_registration_01.json"
RESULT = OUT / "K4_full_intrinsic_rival_archive_01.json"
CONTROL = OUT / "K4_short_sensory_pulse_CPU_01/report.json"
CONTROL_SHA = "26321e91caa18c2dd9e53e8602e029c6edbf2a218b17f3dfbac4e033e393e07a"
NOIMAGE = WORK / "pooled_human_fit_20261112_v41/original_fold_noimage_bank_01/bank.json"
NOIMAGE_SHA = "1eba20847cc77a46c8380c2df12fbd29c09b6f580df004352395b74660f86bf5"
BANK_SCHEMA = "verified_six_intrinsic_full_noisy_R1_v30"


def design():
    pulse_ref, noimage = bind(CONTROL), bind(NOIMAGE)
    require(pulse_ref["sha256"] == CONTROL_SHA and noimage["sha256"] == NOIMAGE_SHA,
            "Exact protected operating and no-image archive required")
    control = read(checked(pulse_ref))
    require(control["status"] == "verified_paired_synthetic_control" and not control["passes_synthetic_controls"],
            "Use the verified negative 50 ms control")
    prior = read(fixed.PLAN)
    protected = read(fixed.prior.OLD_REPORTING)["tasks"]["4class"]["endpoints"]
    require(protected["sha256"] == ENDPOINTS_SHA256, "Exact W0 native archive required")
    archives = []
    for path in sorted((WORK / "kaggle_parallel_vision").glob("*/verified_native_01/comparison.json")):
        report = read(path)
        if report.get("schema") == BANK_SCHEMA and report.get("status") == "verified":
            archives.append(bind(path))
    require(len(archives) == 5, "The frozen complete intrinsic archive census changed")
    return dict(schema="goal45_K4_full_intrinsic_rival_archive_v1", source=bind(__file__),
                helpers=[bind(fixed.__file__), bind(fixed.prior.__file__)], banks=archives, pulse=pulse_ref,
                targets=prior["ownTRAIN_targets"], protocol=prior["inputs"]["protocol"], noimage=noimage,
                W0=protected, intrinsic_parameters=list(ORDER),
                scope="Original K4 source_0 ownTRAIN only; one matched repeat-zero full Wang path per image for "
                      "every frozen Goal32/33 exact intrinsic point. No new fit or optimizer call. Historical "
                      "Ax points can already depend on these targets; this is an adaptive archive audit.",
                test="Recount both reciprocal 92% native wrong choices. Original 20 Hz/50 ms readout, no fallback. "
                     "Keep earlier physical/nominal gate, easy-correct, source-group, bias and rejection protections. "
                     "Report pooled choice JSD and accuracy error vs W0 and the original no-image choice map. "
                     "No candidate is selected by this retrospective screen; eligibility needs a separate confirmation.",
                held_outcomes_allowed=False, raw_human_rows_allowed=False, new_native_paths=0)


def run(digest):
    cpu, wall = process_time(), perf_counter()
    lock_ref = bind(PLAN)
    lock = read(checked(lock_ref))
    require(lock_ref["sha256"] == digest and not RESULT.exists() and
            {k: v for k, v in lock.items() if k != "recorded_at"} == design(), "Use the exact frozen archive audit")
    fold = read(checked(lock["protocol"]))["tasks"]["4class"]["folds"]["source"][0]
    train = set(fold["train_ids"])
    require(fold["train_signature"] == TRAIN_SIGNATURE and not train & set(fold["validation_ids"]),
            "Wrong original source_0 scope")
    base = fixed.prior.load_endpoints(lock["W0"], train)
    ids = sorted(base)
    labels = np.array([base[i]["label"] for i in ids])
    noise = np.array([base[i]["noise_level"] for i in ids])
    sources = [base[i]["source_id"] for i in ids]
    assignment = fixed.stability.grouped.inner_assignment([dict(source_id=s, true_label_vision=int(k))
        for s, k in zip(sources, labels, strict=True)], "source", 4)
    groups = np.array([assignment[s] for s in sources])
    reference = np.array([outcome(base[i]) for i in ids])
    with np.load(checked(lock["targets"]), allow_pickle=False) as stored:
        full = stored["full"]
    np.testing.assert_array_equal(np.flatnonzero(full.sum(1)), ids)
    targets = np.pad(full[ids]*560, ((0, 0), (0, 2)))
    np.testing.assert_allclose(targets.sum(1), 1., atol=1e-12, rtol=0.)
    noimage = read(checked(lock["noimage"]))["tasks"]["4class"]["contexts"]["source_0"]
    require(noimage["ownTRAIN_signature"] == TRAIN_SIGNATURE, "Wrong original no-image comparator")
    map_by_noise = {row["noise"]: row["response"] for row in noimage["noise_map"]}
    controls = [np.stack([targets[(noise == n) & (labels == k)].mean(0) for n, k in fixed.prior.GROUPS]),
                np.array([map_by_noise[n] for n, _ in fixed.prior.GROUPS])]
    noimage_metrics = fixed.prior.metrics(*controls)
    whole = np.ones(len(ids), dtype=bool)
    metrics = fixed.score(whole, labels, noise, targets, reference)
    focal = {f"{CLASSES[k]}_to_{CLASSES[r]}": (r, (labels == k) & (noise == .92)) for k, r in pulse.focal.FOCAL.items()}
    require(all(mask.sum() == 28 and not np.any(reference[mask] == rival) for rival, mask in focal.values()),
            "Original W0 reciprocal support changed")
    records = []
    for item in lock["banks"]:
        bank = read(checked(item))
        require(bank["schema"] == BANK_SCHEMA and bank["status"] == "verified", "Unverified native bank")
        jobs = {row["job"]: row for row in bank["jobs"]}
        for entry in (row for row in bank["candidates"] if row["task"] == "4class"):
            setting = entry["candidate"]
            coordinates(setting["circuit"])
            require(entry["context"] == "source_0" and entry["native_paths"] == 720
                    and entry["native_repeats_per_image"] == 1 and entry["full_presented_stimulus_coverage"]
                    and not entry["connector_weights_changed"] and not entry["human_supervised_connector"]
                    and (setting["mapping_sha256"], setting["gain"], setting["contrast"], setting["window_ms"])
                        == (MAPPING_SHA256, 8., 1., 1000.) and jobs[entry["job"]]["status"] == "verified",
                    "Intrinsic measurement changed the original evidence or native scope")
            endpoint = dict(path=entry["endpoint_path"], sha256=entry["endpoint_sha256"])
            measured = fixed.prior.load_endpoints(endpoint, train)
            require(measured.keys() == base.keys() and all(
                all(measured[i][k] == base[i][k] for k in fixed.prior.PHYSICAL_FIELDS) and measured[i]["setting"] == setting
                for i in ids), "Intrinsic repeat lost its matched physical paths")
            np.testing.assert_allclose([measured[i]["input_mean_hz"] for i in ids], [base[i]["input_mean_hz"] for i in ids],
                                       atol=1e-9, rtol=1e-12)
            choice = np.array([outcome(measured[i]) for i in ids])
            reciprocal = {key: int(np.sum(choice[mask] == rival)) for key, (rival, mask) in focal.items()}
            comparison = fixed.check(whole, labels, noise, targets, reference, choice)
            by_group = {str(g): fixed.check(groups == g, labels, noise, targets, reference, choice) for g in np.unique(groups)}
            improved = all(comparison["candidate"][key] < min(metrics[key], noimage_metrics[key])-fixed.TOL
                           for key in ("choice_jsd", "accuracy_mae"))
            records.append(dict(job=entry["job"], setting=setting, endpoint=endpoint,
                                inventory=jobs[entry["job"]]["inventory"], control_eligible=entry["readout_eligible"],
                                reciprocal=reciprocal, comparison=comparison, source_groups=by_group,
                                improves_over_both_choice_controls=improved,
                                all_recorded_choice_protections=bool(entry["readout_eligible"] and improved and
                                    comparison["all_choice_guards"] and all(row["all_choice_guards"] for row in by_group.values()))))
    require(len(records) == len({r["job"] for r in records}) == 15, "Missing measured intrinsic point")
    eligible = [row for row in records if row["control_eligible"]]
    summary = dict(eligible=len(eligible), measured=len(records), W0_metrics=metrics, noimage_metrics=noimage_metrics,
                   max_eligible_reciprocal={key: max(row["reciprocal"][key] for row in eligible) for key in focal},
                   eligible_points_with_both_reciprocals=sum(all(row["reciprocal"].values()) for row in eligible),
                   eligible_points_passing_all_recorded_choice_protections=sum(
                       row["all_recorded_choice_protections"] for row in eligible))
    result = dict(schema="goal45_K4_full_intrinsic_rival_archive_result_v1", registration=lock_ref, summary=summary,
                  arms=records, matched_native_paths_per_arm=len(ids), held_outcomes_read=False,
                  raw_human_rows_read=False, new_native_paths=0, fit_accepted=False,
                  actual_process_seconds=process_time()-cpu, wall_seconds=perf_counter()-wall, recorded_at=now())
    save_new(RESULT, result)
    return dict(report=bind(RESULT), **summary)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("register")
    actions.add_parser("run").add_argument("--sha256", required=True)
    args = parser.parse_args()
    print(save_new(PLAN, dict(**design(), recorded_at=now())) if args.action == "register" else run(args.sha256))
