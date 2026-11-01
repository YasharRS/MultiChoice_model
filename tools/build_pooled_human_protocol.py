"""Freeze TRAIN-only primary pooled-mean validation before new optimization."""
import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"
import argparse
import json
from pathlib import Path
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from behavioral.research.pooled_protocol import read_rows, sha, task_protocol


def build(trials, cohort, preprocessing_manifest, output, coverage_audit, iterations=200):
    started = time.monotonic()
    trials, cohort, preprocessing_manifest, output = map(lambda p: Path(p).resolve(),
                                                      (trials, cohort, preprocessing_manifest, output))
    if output.exists():
        raise FileExistsError("Preserve the registered protocol")
    if iterations < 200:
        raise ValueError("At least200 registered human resamples required")
    manifest = json.loads(preprocessing_manifest.read_text(encoding="utf-8"))
    if (manifest["status"] != "complete" or manifest["observed_values_changed"] != 0
            or manifest["trials_sha256"] != sha(trials)
            or manifest["source_cohort_sha256"] != sha(cohort)):
        raise ValueError("Bound minimal preprocessing and unchanged cohort required")
    rows = read_rows(trials)
    coverage_audit = Path(coverage_audit).resolve()
    audit = json.loads(coverage_audit.read_text(encoding="utf-8"))
    budget = {}
    for task in ("3class", "4class"):
        retained = audit["local_fit_budget"][task]
        if (not retained["previous_charges_and_setup_failures_preserved"]
                or not retained["no_budget_reset"]
                or abs(retained["cap_seconds"] - retained["charged_cumulative_seconds"]
                       - retained["remaining_seconds"]) > 1e-6):
            raise ValueError("Verified cumulative budget required")
        sources = [retained["checked_original_allowance"], retained["latest_result"],
                   retained["latest_review"]]
        for source in sources:
            if sha(source["path"]) != source["sha256"]:
                raise ValueError("Retained budget evidence changed")
        budget[task] = dict(remaining_seconds_before_run=retained["remaining_seconds"],
            cap_seconds=retained["cap_seconds"], charged_prior_seconds=retained["charged_cumulative_seconds"],
            ledger_sources=[dict(path=s["path"], sha256=s["sha256"]) for s in sources])
    tasks = {"3class": ("cow", "dog", "horse"), "4class": ("car", "cow", "cup", "pear")}
    expected = {"3class": 10800, "4class": 14400}
    result = dict(schema="pooled_human_fit_protocol_v1", seed=0,
        dataset=dict(trials_path=str(trials), trials_sha256=sha(trials), cohort_path=str(cohort),
                     cohort_sha256=sha(cohort), preprocessing_manifest_path=str(preprocessing_manifest),
                     preprocessing_manifest_sha256=sha(preprocessing_manifest)),
        primary="Condition-balanced arithmetic means in seconds/0–100 and response frequencies; no log-mean substitution",
        joint_score="mean(choice_jsd/normchoice, mean(DT_MAE/normDT,RT_MAE/normRT), C_MAE/normC)",
        required_checks="Separate choiceJSD, accuracyMAE, DT, RT andC acceptance; ties/no-decision retained",
        calibration="One TRAIN-only weighted model/humanCDF per task/fold; no validation CDF or per-class/noise map",
        selection="Register a bounded candidate set; inner selection only. First historical baseline is a fixed preregistered control, not model search.",
        history="New primary-mean protocol on adaptively inspected existing stimuli; old quantile outcomes remain unchanged. Not a fresh independent final test.",
        bootstrap_scope="Each fold uses TRAIN outcomes only with bootstrap sample counts matched to validation identifiers. Shared sampled source retains all five noises.",
        execution="No optimization is authorized without a separately bound retained-budget allowance",
        execution_budget=dict(audit_path=str(coverage_audit), audit_sha256=sha(coverage_audit),
                              tasks=budget), tasks={})
    for task, classes in tasks.items():
        part = [r for r in rows if r["task"] == task]
        if len(part) != expected[task] or len({r["subject_id"] for r in part}) != 20:
            raise ValueError("Full unchanged20-person cohort required")
        result["tasks"][task] = task_protocol(part, task, classes, iterations)
    result["elapsed_seconds"] = time.monotonic() - started
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("trials", "cohort", "preprocessing-manifest", "output", "coverage-audit"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    r = build(a.trials, a.cohort, a.preprocessing_manifest, a.output, a.coverage_audit)
    print(json.dumps(dict(status="registered_no_fit", tasks={t: dict(rows=v["human_rows"],
          folds=sum(map(len, v["folds"].values()))) for t, v in r["tasks"].items()},
          elapsed_seconds=r["elapsed_seconds"])))
