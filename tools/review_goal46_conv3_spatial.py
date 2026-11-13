"""Recount saved predictions and close the registered spatial comparison."""
from argparse import ArgumentParser
from datetime import datetime
from hashlib import file_digest
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from tools.compare_goal38_sensory_reporting import save_new
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


CONTROLS = ("noise_only", "class_noise", "coarse", "incumbent_early_Hz")
ARMS = (*CONTROLS, "two_scale")
N = {"3class": 420, "4class": 560}


def replay(task, report):
    with np.load(checked(report["predictions"]), allow_pickle=False) as archive:
        ids, groups, labels, noise, human = (archive[name] for name in ("indices", "groups", "labels", "noise", "human"))
        predictions = {arm: archive[arm] for arm in ARMS}
    require(len(ids) == len(set(ids)) == N[task] and set(groups) == {0, 1, 2}
            and all(np.isfinite(p).all() and p.min() >= 0. and p.max() <= 1. for p in predictions.values()),
            "Missing or invalid cross-fitted probability rows")
    available = int(task[0])
    correct_loss, alternate_loss, wrong_mass = {}, {}, np.ones(len(ids))
    if available == 4:
        require(human.shape == (len(ids), available), "Wrong observed choice-vector geometry")
        np.testing.assert_allclose(human.sum(axis=1), 1., rtol=0., atol=1e-12)
        for p in predictions.values():
            np.testing.assert_allclose(p.sum(axis=1), 1., rtol=0., atol=1e-12)
        rival = (np.arange(available) != labels[:, None])
        wrong_mass = (human * rival).sum(axis=1)
    for name, p in predictions.items():
        if available == 3:
            require(p.shape == human.shape == (len(ids), 1), "Wrong correctness geometry")
            correct_loss[name] = np.square(p[:, 0] - human[:, 0])
            alternate_loss[name] = correct_loss[name][:, None]
            continue
        correct_loss[name] = np.square(p[np.arange(len(ids)), labels] - human[np.arange(len(ids)), labels])
        errors = np.zeros_like(p)
        for i in range(len(ids)):
            if wrong_mass[i] == 0.:
                continue
            others = np.flatnonzero(rival[i])
            choice = p[i, others]
            conditional = choice / choice.sum() if choice.sum() > 1e-12 else np.full(len(others), 1. / len(others))
            errors[i, others] = wrong_mass[i] * np.square(conditional - human[i, others] / wrong_mass[i])
        alternate_loss[name] = errors

    masks = dict(pooled=np.ones(len(ids), dtype=bool), easy_68=noise == .68, easy_74=noise == .74,
                 hard=noise >= .86, **{f"source_group_{group}": groups == group for group in (0, 1, 2)})
    candidate, gates, discrepancies = {}, {}, []
    for name, mask in masks.items():
        score = {arm: float(alternate_loss[arm][mask].sum() / wrong_mass[mask].sum()) for arm in ARMS}
        correct = {arm: float(correct_loss[arm][mask].mean()) for arm in ARMS}
        candidate[name] = dict(primary=score, correct_frequency=correct)
        for field, actual in candidate[name].items():
            discrepancies.extend(abs(value - report["result"]["scopes"][name][field][arm]) for arm, value in actual.items())
        if name in ("easy_68", "easy_74"):
            gates[name] = correct["two_scale"] <= min(correct["coarse"], correct["incumbent_early_Hz"]) + 1e-12
        elif name != "hard":
            gates[name] = score["two_scale"] < min(score[arm] for arm in CONTROLS) - 1e-12
    focal = {}
    if available == 4:
        for label, other, name in ((2, 3, "cup_to_pear_92"), (3, 2, "pear_to_cup_92")):
            mask = (labels == label) & (noise == .92)
            actual = {arm: float(alternate_loss[arm][mask, other].sum() / wrong_mass[mask].sum()) for arm in ARMS}
            discrepancies.extend(abs(value - report["result"]["focal"][name][arm]) for arm, value in actual.items())
            gates[name] = actual["two_scale"] < min(actual[arm] for arm in CONTROLS) - 1e-12
            focal[name] = actual
    require(max(discrepancies) <= 1e-12 and gates == report["result"]["gates"], "Independent prediction recount disagrees")
    return candidate, focal, gates, max(discrepancies)


def telemetry(receipt, root):
    inventory = read(checked(receipt["inventory"]))
    local = Path(inventory["local_directory"]).resolve(strict=True)
    rows = inventory["files"]
    entry, = [row for row in rows if row["name"] == "conv3_spatial/gpu_samples.jsonl"]
    path = Path(entry["local_path"]).resolve(strict=True)
    require(local.is_relative_to(root.resolve()) and path.is_relative_to(local), "Telemetry artifact outside the run")
    with path.open("rb") as stream:
        require(file_digest(stream, "sha256").hexdigest() == entry["sha256"], "Telemetry bytes differ")
    import json
    samples = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    require(samples and all(row["ref"] == receipt["ref"] and row["version_number"] == 1 for row in samples),
            "GPU measurements belong to another run")
    used = {gpu["index"] for row in samples for gpu in row["gpus"] if gpu["utilization_percent"] > 0}
    interval = [datetime.fromisoformat(row["measured_at"]) for row in samples if row["gpus"]]
    require(used == set(range(len(receipt["GPUs"]))) and interval, "Missing measured device utilization")
    return dict(**receipt, measured_positive_gpu_indices=sorted(used), measured_samples=len(samples),
                first_sample=min(interval).isoformat(), last_sample=max(interval).isoformat(),
                published_bytes=inventory["downloaded_bytes"])


def run(folder, run_root):
    started, cpu = perf_counter(), process_time()
    rows, notebooks = {}, []
    for task, n in N.items():
        report_ref = bind(folder / f"screen_{task}_01.json")
        report = read(checked(report_ref))
        pretarget = read(checked(report["pretarget"]))
        require(pretarget["registration"] == bind(folder / "spatial_registration_01.json")
                and not pretarget["ownTRAIN_targets_opened"] and report["images"] == n
                and report["observations"] == 20*n and not report["held_outcomes_read"]
                and not report["new_native_paths"], "Unregistered sample or outcome scope")
        checked(pretarget["score_source"])
        metrics, focal, gates, discrepancy = replay(task, report)
        rows[task] = dict(report=report_ref, predictions=report["predictions"], images=n, observations=20*n,
            metrics=metrics, focal=focal, gates=gates, max_recount_error=discrepancy,
            primary_permutation_tail=report["result"]["shuffle_tail"], actual_score_process_seconds=report["actual_process_seconds"])
        notebooks.extend(telemetry(shard, run_root) for shard in pretarget["extracted_shards"])
    running = 0.
    for index, row in enumerate(sorted(rows.values(), key=lambda row: row["primary_permutation_tail"])):
        running = min(1., max(running, (len(rows)-index) * row["primary_permutation_tail"]))
        row.update(holm_adjusted_p=running, qualified_for_native=bool(running <= .05 and all(row["gates"].values())))
    promotion = [task for task, row in rows.items() if row["qualified_for_native"]]
    require(len(notebooks) == 6 and len({job["ref"].split("/")[0] for job in notebooks}) == 6
            and sum(job["images"] for job in notebooks) == sum(N.values()), "Six-account shard coverage differs")
    timestamps = sorted({job[key] for job in notebooks for key in ("first_sample", "last_sample")})
    peak = max(sum(job["first_sample"] <= t <= job["last_sample"] for job in notebooks) for t in timestamps)
    return save_new(folder / "independent_spatial_comparison_01.json", dict(
        schema="goal46_independent_spatial_comparison_v1", status="verified_native_promotion" if promotion else "verified_negative",
        review_source=bind(__file__), registration=bind(folder / "spatial_registration_01.json"),
        official_terminal_state=bind(folder / "terminal_extraction_deployment_01.json"),
        quota_observations=bind(run_root / "account_quota_observations_01.json"),
        tasks=rows, notebooks=notebooks, measured_worker_overlap_peak=peak,
        gpu_devices_used=sum(len(row["measured_positive_gpu_indices"]) for row in notebooks),
        published_files=sum(row["files"] for row in notebooks), published_bytes=sum(row["published_bytes"] for row in notebooks),
        total_GPU_worker_wall_seconds=sum(row["worker_wall_seconds"] for row in notebooks),
        review_scope="Independent recount of observed Brier metrics and gates; archived producer permutation tails with Holm adjustment",
        qualified_tasks=promotion, new_connector_native_runs=0, scientific_human_fit_accepted=False,
        held_outcomes_read=False, review_process_seconds=process_time()-cpu, review_wall_seconds=perf_counter()-started, recorded_at=now()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    args = parser.parse_args()
    print(run(args.folder.resolve(strict=True), args.run_root.resolve(strict=True)))

