"""Independently verify the full runtime arguments and CPU/CUDA fixtures of the paired bank."""
from argparse import ArgumentParser
from pathlib import Path
from zipfile import ZipFile
import hashlib
import json
import os

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

from behavioral.research.paired_recurrence_bank import DATA_PHASE
from decision.validation import compare_snapshots
from tools.collect_goal38_paired_recurrence import arrays
from tools.compare_goal38_sensory_reporting import save_new
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read, sha
from tools.review_standalone_readback_v2 import verify_receipt
from tools.validate_goal38_reporting_folds import checked, require
from tools.windows_artifact_inventory import WindowsArtifactInventory


VARIABLES = frozenset({
    "wang_e.fit_wp", "wang_e.fit_wm", "wang_e.fit_tau_nmda", "wang_e.fit_inhibition",
    "wang_i.fit_inhibition", "wang_e.tau", "wang_input_background_e.rates",
    "wang_input_background_i.rates", "wang_e.fit_nmda_conductance", "wang_i.fit_nmda_conductance",
    "wang_e.fit_recurrent_E", "wang_i.fit_recurrent_E", "wang_e.fit_recurrent_I", "wang_i.fit_recurrent_I",
})
FIXTURE_VARIABLES = VARIABLES - {"wang_input_background_e.rates", "wang_input_background_i.rates"}
TIMED = "wang_stimulus_rates.values"
CPU_REF = "validation_evidence/recurrence/"


def complete_transport(receipt, variables=VARIABLES):
    arguments = receipt["arrays"]
    require(len(arguments) == len(variables) + 1 and
            {(row["variable"], row["kind"]) for row in arguments}
            == {(name, "VariableView") for name in variables} | {(TIMED, "TimedArray")},
            "Receipt does not contain the complete native argument list")
    checks = receipt["parameter_readback"]
    require(len(checks) == len(variables) and {row["variable"] for row in checks} == variables
            and all(row["passed"] is True for row in checks)
            and receipt["argument_order_preserved"] is True,
            "Missing, duplicate or invalid native parameter readbacks")


def source_files(inv, job):
    bundle = checked({"path": job["bundle_path"], "sha256": job["bundle_sha256"]})
    prefix = "wang_code/" + job["bundle_sha256"][:16] + "/"
    with ZipFile(bundle) as capsule:
        expected = json.loads(capsule.read("source_manifest.json"))
        require(set(capsule.namelist()) == set(expected["files"]) | {"source_manifest.json"},
                "Source ZIP member list differs")
        require(hashlib.sha256(capsule.read("source_manifest.json")).hexdigest()
                == sha(inv.get(prefix + "source_manifest.json")), "Runtime source manifest bytes changed")
        for name, digest in expected["files"].items():
            require(sha(inv.get(prefix + name)) == digest, "Runtime source member differs")
    return prefix


def validate_gate(inv, report_path, reference_prefix, k):
    reference_path = inv.get(reference_prefix + "report.json")
    reference = read(reference_path)
    gate = inv.json(report_path + "/report.json")
    require(reference["passed"] is True and gate["passed"] is True
            and gate["schema"] == "true_recurrence_ablation_full_neuron_gpu_v29"
            and gate["CPU_reference_sha256"] == sha(reference_path)
            and gate["parameter_cases"] == reference["parameter_cases"],
            "GPU fixture did not use the exact registered full CPU gate")
    retained = inv.json(reference_prefix + "retained/report.json")
    fixture = retained["cases"][str(k)]["files"]["fixture.npz"]
    fixture_path = inv.get(reference_prefix + "retained/" + fixture["path"])
    require(sha(fixture_path) == fixture["sha256"], "Exact archived CPU stimulus and background fixture required")
    rates = arrays(fixture_path)["rates"]
    require(set(gate["cases"]) == set(reference["parameter_cases"]), "Missing GPU fixture outcomes")
    original = reference["cases"][str(k)]["files"]
    for case, params in reference["parameter_cases"].items():
        name = report_path + "/" + case + "_arguments.json"
        complete_transport(inv.json(name), FIXTURE_VARIABLES)
        result = verify_receipt(inv, name, params, rates)
        require(result["passed"] and result["variable_arrays"] == len(FIXTURE_VARIABLES),
                "GPU fixture argument proof differs")
        filename = case + ".npz"
        expected = inv.get(reference_prefix + original[filename]["path"])
        require(sha(expected) == original[filename]["sha256"], "CPU fixture trajectory changed")
        compared = compare_snapshots(arrays(expected), arrays(inv.get(report_path + "/" + filename)))
        require(compared["passed"] and compared == gate["cases"][case], "Independent CPU/GPU fixture replay differs")
    return dict(CPU_reference=bind(reference_path), cases=len(reference["parameter_cases"]),
                actual_runtime_parameters_replayed=True)


def review(registration_path, bank_path, output):
    reg = read(registration_path)
    bank = read(bank_path)
    require(bank["schema"] == "verified_goal38_paired_recurrence_R3_v1" and bank["status"] == "verified"
            and bank["preparation"] == reg["preparation"] and len(bank["jobs"]) == 6
            and bank["source"] == reg["code"]["native_verifier"], "Only the exact independently collected bank")
    checked(bank["source"])
    preparation = read(checked(bank["preparation"]))
    jobs = read(checked(preparation["jobs_manifest"]))["jobs"]
    work = Path(bank["preparation"]["path"]).parent
    terminal = read(work / "terminal_deployment_01.json")
    results = []
    for job in jobs:
        name = job["job"]
        saved = terminal["jobs"][name]
        inv_path = work / "artifact_inventory" / (name + ".json")
        matching, = (x for x in bank["jobs"] if x["ref"] == job["kernel_slug"])
        require(matching["inventory"] == bind(inv_path), "Post-collection inventory changed")
        inv = WindowsArtifactInventory(inv_path, job, saved, work)
        require(inv.value["backup_complete"] and not inv.unavailable, "Preserve all published artifacts before review")
        prefix = source_files(inv, job)
        gates = []
        for device in (0, 1):
            worker = inv.json(f"human_outputs/parallel_workers/gpu{device}/result.json")
            gates.append(validate_gate(inv, "human_outputs/" + worker["gate_path"], prefix + CPU_REF, job["n_choices"]))
        checked_data = 0
        for batch in job["native_plan"]["batches"]:
            if batch["phase"] != DATA_PHASE:
                continue
            meta = inv.json(f"human_outputs/batches/batch_{batch['index']:04d}/batch.json")
            receipt = meta["runtime_argument_receipt"]
            path = "human_outputs/" + receipt["relative_path"]
            require(sha(inv.get(path)) == receipt["sha256"], "Image runtime receipt changed")
            complete_transport(inv.json(path))
            checked_data += 1
        require(checked_data == len(job["native_plan"]["batches"]) - 1, "Incomplete image receipts")
        results.append(dict(ref=job["kernel_slug"], version=1, image_batches=checked_data, per_device=gates,
                            exact_runtime_source_members=True, complete_image_argument_lists=True))
    return save_new(output, dict(schema="goal38_paired_recurrence_runtime_review_v1", status="verified",
        registration=bind(registration_path), native_bank=bind(bank_path), source=bind(__file__),
        physical_devices=sum(len(r["per_device"]) for r in results), jobs=results,
        human_outcomes_used=False, recorded_at=now()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("registration", "bank", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    print(review(args.registration.resolve(), args.bank.resolve(), args.output.resolve()))
