"""Build one private, self-contained continuous Wang notebook per task."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import nbformat

from tools import build_final_wang_kaggle_notebooks as previous
from tools import final_wang_kaggle_objective as objective
from tools.continuous_wang_acquisition import measured_outputs
from tools.propose_final_wang_fit import SCHEMA, bind, checked, circuit, measurement_circuit, require, save


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT.parent / "work" / "final_wang_full_corpus_20261116" / "full_Kaggle_GPU_Fit_02"
SOURCES = {
    "3class": ("t11", "3aab4b39e04bc38f6e105fe9ae5f9c78dc572ba36c17f8a59ffe302477ed0dc6"),
    "4class": ("W0", "e13729c95f39b89c27670ebd1fd229bb77aaff6d65021824a47fc91b318d250d"),
}
STUDY = "continuous_wang_hosted_study_v1"
MODULES = (
    "tools/continuous_wang_hosted_entry.py", "tools/continuous_wang_hosted_loop.py",
    "tools/continuous_wang_acquisition.py",
)


def encode(value):
    return json.dumps(value, sort_keys=True, allow_nan=False).encode()


def compact_score(arm):
    return {"metrics": arm["metrics"], "objective": arm["objective"]}


def compact_history(state, registration, task):
    """Export only summaries the hosted learner needs, with no local receipts."""
    start = []
    dimensions = objective.TASKS[task]
    for row in state["measurements"]:
        score = checked(row["score"])
        require(row["repeat_ids"] == [0] and measurement_circuit(score) == row["parameters"]
                and score["registration"] == registration and score["task"] == task
                and score["actual_native_objective"] is True and score["complete_coverage"] is True
                and score["repeats"] == 1 and score["original_observations"] == dimensions[2]
                and score["observer_refits"] == 0 and score["RT_scored"] is False,
                "Incompatible R1 measurement cannot seed hosted search")
        compact = {name: score[name] for name in ("J", "guard_deltas", "margins")}
        compact["arms"] = {name: compact_score(arm) for name, arm in score["arms"].items()}
        measured_outputs(compact)
        start.append(dict(parameters=row["parameters"], score=compact))
    require(state["incumbent_parameters"] in [row["parameters"] for row in start],
            "The warm start must include the exact whole-corpus R1 reference")

    nominal = []
    for row in state.get("nominal_observations", []):
        proof = checked(row["receipt"])
        params = circuit(row["parameters"]).to_dict()
        passed = row["passed"]
        require(type(passed) is bool, "Nominal evidence must give an explicit pass or failure")
        records = proof.get("measured_reports")
        if records is None:
            physical = proof.get("physical_parameters", proof.get("remote_candidate_setting", {}).get("circuit"))
            require(proof["status"] == "verified" and proof["native_controls_eligible"] is passed
                    and proof["task"] == task and physical == params,
                    "The nominal bank belongs to another task or setting")
        else:
            matches = [item for item in records if item["repeat_ids"] == [0] and item["parameters"] == params]
            require(len(matches) == 1 and matches[0]["native_controls_eligible"] is passed and proof["task"] == task
                    and proof["objective"] == registration["sha256"],
                    "The independent editor review does not attest the recorded nominal outcome")
        nominal.append(dict(parameters=params, passed=passed))

    completed = []
    for receipt in state.get("paired_R3_reviews", []):
        review = checked(receipt)
        score = review["pooled_score"]
        require(review["status"] == "R3_reviewed_paired_full_corpus"
                and review["contributed_to_R1_BO"] is False and score["repeats"] == 3
                and score["task"] == task and score["registration"] == registration,
                "An archived confirmation belongs to another objective or tier")
        completed.append(measurement_circuit(score))
    for row in state.get("confirmation_evidence", []):
        if row["tier"] == 3 and row["status"] == "R3_native_controls_failed":
            report = checked(row["receipt"])
            require(report["task"] == task and report["objective"] == registration and report["tier"] == 3
                    and any(shard.get("eligible") is False and shard["status"] == "verified"
                            for shard in report["shards"]), "Resolved R3 nominal failure needs a verified shard")
            completed.append(circuit(row["parameters"]).to_dict())
    reservations = []
    for row in (*state.get("reservations", []), *state.get("pending", [])):
        physical = circuit(row).to_dict()
        if physical not in reservations:
            reservations.append(physical)
    return start, dict(reservations=reservations, nominal_observations=nominal,
                       archived_R3_resolved=completed)


def notebook(payload, fingerprint, name):
    start = previous.BOOT.replace("from tools import final_wang_kaggle_entry as hosted",
                                  "from tools import continuous_wang_hosted_entry as hosted")
    boot = (f"PAYLOAD = {payload!r}\nPAYLOAD_SHA256 = {fingerprint!r}\n"
            'RESUME_FROM = ""  # Optional path to an attached previous wang_fit folder\n'
            + previous.with_cuda_setup(start))
    compile(boot, f"{name}_Continuous_Wang_Kaggle.ipynb", "exec")
    doc = f"""# {name} · Continuous Wang fitting

Attach the exact private dataset containing `{payload}`. Select **GPU T4 x2** and
**Internet On**, then use **Save Version → Save & Run All**.

The notebook runs the complete frozen input corpus on the physical Wang circuit,
scores each verified trial against pooled class-by-noise human summaries and sends
that cost to BoTorch. Confirmations use exact paired neural repetitions. Data and
checkpoints appear under `/kaggle/working/wang_fit`.

When the Kaggle session ends, preserve the output. Attach that output to the same
notebook and point `RESUME_FROM` to its `wang_fit` folder before resuming with the
same private payload.
"""
    sheet = nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell(doc), nbformat.v4.new_code_cell(boot)],
        metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python")))
    nbformat.validate(sheet)
    return sheet


def handoff_guide(name, payload, notebook_name):
    return f"""{name} | برازش ونگ روی GPU کگل

۱. فایل {payload} را در یک Dataset خصوصی بگذارید.
۲. فایل {notebook_name} را به‌صورت یک نوت‌بوک خصوصی وارد کنید و Dataset را با Add Input وصل کنید.
۳. در Settings گزینهٔ GPU T4 ×2 و Internet On را انتخاب کنید. سپس Save Version → Save & Run All را بزنید.

نوت‌بوک از همهٔ محرک‌های همین مسئله، خلاصه‌های رفتاری کلاس × نویز و امتیازهای واقعی قبلی استفاده می‌کند.
پس از هر اجرای معتبر هزینه را دوباره به BoTorch می‌دهد. خروجی نهایی به تأیید جفت‌شدهٔ ده‌تکراری بستگی دارد.
در پایان نشست، خروجی wang_fit را حفظ کنید. برای ادامه، خروجی همان نسخه را با Add Input وصل کنید و
در ابتدای نوت‌بوک RESUME_FROM را روی پوشهٔ wang_fit آن بگذارید. فایل ورودی همان نسخه را حفظ کنید.
"""


def repackage(task, state, registration, guide, output):
    name, expected = SOURCES[task]
    source = bind(ARCHIVE / name / f"{name}_wang_fit_input.bin")
    require(source["sha256"] == expected, "Verified previous CUDA payload changed")
    measured, rules = compact_history(state, registration, task)
    target_path, study_path = "objective_summary.json", "hosted_study.json"
    payload = output / f"{name}_wang_fit_v50_input.bin"
    path = output / f"{name}_Continuous_Wang_Kaggle.ipynb"
    bundle = output / f"{name}_Continuous_Wang_Kaggle.zip"
    with ZipFile(source["path"]) as old, ZipFile(payload, "x", ZIP_DEFLATED, compresslevel=5) as new:
        manifest = json.loads(old.read("hosted_manifest.json"))
        require(manifest["task"] == task and manifest["raw_human_records_included"] is False
                and manifest["image_level_human_outcomes_included"] is False
                and manifest["aggregate_human_targets_included"] is True
                and len(old.namelist()) == len(set(old.namelist()))
                and set(old.namelist()) == {*manifest["files"], "hosted_manifest.json"},
                "Only the exact aggregate-only hosted capsule can be reused")
        target = json.loads(old.read(target_path))
        objective.checked_target(target)
        require(target["registration_sha256"] == registration["sha256"] and target["task"] == task
                and target["repeat_variability_guide"] == guide, "Hosted objective or repeat guide changed")
        target["warm_start_measurements"] = measured
        study = dict(schema=STUDY, task=task, registration_sha256=registration["sha256"], search=rules)
        updated = {target_path: encode(target), study_path: encode(study)}
        for member in MODULES:
            require(member not in manifest["files"], "Hosted change would overwrite frozen source")
            data = (ROOT / member).read_bytes()
            compile(data, member, "exec")
            updated[member] = data
        files = {}
        for member in sorted(set(manifest["files"]) | set(updated)):
            data = old.read(member) if member in manifest["files"] else None
            require(data is None or sha256(data).hexdigest() == manifest["files"][member],
                    f"Frozen source member changed: {member}")
            data = updated.get(member, data)
            files[member] = sha256(data).hexdigest()
            new.writestr(member, data)
        new.writestr("hosted_manifest.json", encode(dict(manifest, files=files)))
    with ZipFile(payload) as opened:
        require(opened.testzip() is None, "Invalid packaged hosted payload")
    payload_ref = bind(payload)
    with path.open("x", encoding="utf-8") as stream:
        nbformat.write(notebook(payload.name, payload_ref["sha256"], name), stream)
    with ZipFile(bundle, "x") as pair:
        pair.write(path, path.name)
        pair.write(payload, payload.name)
        pair.writestr("README_FA.txt", handoff_guide(name, payload.name, path.name).encode("utf-8-sig"))
    with ZipFile(bundle) as pair:
        require(pair.testzip() is None, "Handoff ZIP verification failed")
    return dict(task=task, model=name, input_capsule=payload_ref, notebook=bind(path), handoff_zip=bind(bundle),
                hosted_module_sha256={name: files[name] for name in MODULES},
                previous_exact_capsule_sha256=expected, archived_R1=len(measured),
                explicit_nominal_outcomes=len(rules["nominal_observations"]), archived_R3=len(rules["archived_R3_resolved"]),
                excluded_prior_reservations=len(rules["reservations"]), raw_human_records_included=False,
                image_level_human_outcomes_included=False, aggregate_class_noise_human_targets_included=True)


def build(history, output):
    history_ref = bind(history)
    snapshot = checked(history_ref)
    require(snapshot["schema"] == SCHEMA and set(snapshot["tasks"]) == set(SOURCES),
            "A verified canonical v50 history for both tasks is required")
    registration = snapshot["objective_registration"]
    checked(registration)
    variation = checked(snapshot["repeat_variability"])
    require(variation["registration"] == registration, "The repeat guide belongs to another objective")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    reports = [
        repackage(task, snapshot["tasks"][task], registration,
                  variation["tasks"][task]["absolute_difference_guide"], output) for task in SOURCES
    ]
    return save(output / "handoff.json", dict(
        schema="continuous_wang_independent_notebooks_handoff_v1", objective=registration,
        history=history_ref, tasks=reports, remote_submissions=0, verified_on_remote_GPU=False,
    ))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    print(json.dumps(build(**vars(parser.parse_args()))))


if __name__ == "__main__":
    main()
