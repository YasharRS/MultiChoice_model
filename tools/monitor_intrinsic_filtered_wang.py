"""One unique bounded observer for future submitted intrinsic Wang jobs.

Pinned plan -> official exact observation/backup -> immutable terminal inventory
-> intrinsic independent collector -> intrinsic actual-score ingest. Never
prepares or submits a remote job, changes a head/clock, or accepts a fit.
"""
from __future__ import annotations

import argparse
import ast
from contextlib import ExitStack, contextmanager
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
_shared_spec = importlib.util.spec_from_file_location("_intrinsic_monitor_shared", ROOT/"tools/monitor_adaptive_filtered_wang.py")
_shared = importlib.util.module_from_spec(_shared_spec)
_shared_spec.loader.exec_module(_shared)
now, safe_log = _shared.now, _shared.safe_log
SourceChanged, LocalStageError, OperationalWatchdog = _shared.SourceChanged, _shared.LocalStageError, _shared.OperationalWatchdog
SCHEMA = "intrinsic_filtered_wang_observer_controller_v1"
PLAN_SCHEMA = "intrinsic_filtered_wang_monitor_plan_v1"
SCOPE = "filtered_DT3_C1_full_cohort_fit"
TERMINAL_FAILURE = {"ERROR", "FAILED", "CANCELLED", "CANCELED", "CANCEL_ACKNOWLEDGED"}
TERMINAL = TERMINAL_FAILURE | {"COMPLETE"}
DONE = {"intrinsic_round_ingested", "terminal_failure_preserved_requires_cause_review", "local_stage_failure_preserved_requires_review"}
ACCOUNTS = {"hmohammadi03", "barekati77", "yasharrs", "yshahir", "yasharrshahir", "aahm18766", "ibrainbytes"}
PRIMARY = ("excitatory_tau_ms", "inhibitory_tau_ms", "w_plus", "inhibition_scale")


class CPUUnavailable(RuntimeError):
    pass


def require(value, message):
    if not value:
        raise ValueError(message)


def read_bytes(path):
    return Path(path).read_bytes()


def read(path):
    return json.loads(read_bytes(path).decode("utf-8-sig"))


def sha(path):
    return hashlib.sha256(read_bytes(path)).hexdigest()


def pin(path):
    return dict(path=str(Path(path).resolve()), sha256=sha(path))


def checked(receipt):
    require(isinstance(receipt, dict) and {"path", "sha256"} <= set(receipt)
            and set(receipt) <= {"path", "sha256", "bytes"}, "Immutable monitor receipt required")
    require(sha(receipt["path"]) == receipt["sha256"], "Pinned intrinsic monitor input changed: "+receipt["path"])
    return read(receipt["path"])


def exists(path):
    return Path(path).exists()


def mkdir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def write_text(path, text):
    Path(path).write_text(text, encoding="utf-8")


def write_bytes_new(path, data):
    if exists(path):
        require(read_bytes(path) == data, "Existing preserved bytes differ")
    else:
        mkdir(Path(path).parent)
        with Path(path).open("xb") as stream:
            stream.write(data)


def save(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+".tmp")
    write_text(temporary, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    os.replace(temporary, path)


def write_new(path, value):
    data = (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)+"\n").encode()
    write_bytes_new(path, data)
    return pin(path)


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def notebook_fingerprint(notebook):
    cells = [(cell["cell_type"], "".join(cell.get("source", [])) if isinstance(cell.get("source"), list)
              else cell.get("source", "")) for cell in notebook["cells"]]
    return hashlib.sha256(json.dumps(cells, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def load_plan(plan_path, prepared_path):
    plan_pin, prepared_pin = pin(plan_path), pin(prepared_path)
    plan, prepared = read(plan_path), read(prepared_path)
    require(plan.get("schema") == PLAN_SCHEMA and checked(plan["prepared"]) == prepared
            and plan["prepared"]["sha256"] == prepared_pin["sha256"]
            and prepared.get("schema") == "filtered_DT3_C1_native_fitting_run_v1"
            and prepared.get("scope") == SCOPE and prepared.get("accepted") is False
            and prepared.get("raw_human_upload_allowed") is False,
            "Intrinsic monitor plan must pin the current full-cohort preparation")
    entries = plan["jobs"]
    require(isinstance(entries, list) and 1 <= len(entries) <= 2, "Choose one or two exact submitted intrinsic jobs")
    jobs, tasks, refs = [], set(), set()
    for entry in entries:
        require(set(entry) == {"bridge_lock", "deployment", "prior_history", "expected_request"},
                "Each intrinsic job needs exact lock/deployment/prior-history/expected-request pins")
        lock, doc, history, envelope = (checked(entry[key]) for key in ("bridge_lock", "deployment", "prior_history", "expected_request"))
        task, job, submission = doc["task"], doc["job"], doc["submission"]
        require(task in ("3class", "4class") and task not in tasks and job["kernel_slug"] not in refs,
                "Use distinct task/notebook identities in this bounded controller")
        require(doc["schema"] == "wang_accuracy_dt_private_deployment_v1" and doc["status"] == "exact_private_v1"
                and doc["intrinsic_next_request"]["sha256"] == entry["expected_request"]["sha256"]
                and type(submission["version_number"]) is int and submission["version_number"] == job["expected_version_number"] == 1
                and submission["ref"] == job["kernel_slug"] and submission["machine_shape"] == "NvidiaTeslaT4"
                and job["account"] in ACCOUNTS and job["kernel_slug"].split("/")[0] == job["account"],
                "An officially submitted exact private v1/T4 intrinsic deployment is required")
        require(lock["schema"] == "filtered_wang_intrinsic_bridge_lock_v1" and lock["task"] == task
                and lock["scope"] == SCOPE and lock["prepared_run"]["sha256"] == prepared_pin["sha256"]
                and lock["qualified_for_intrinsic_search"] is True and lock["final_fit_accepted"] is False,
                "Submitted intrinsic plan must retain its actual qualified/retained selected head")
        require(history["schema"] == "filtered_wang_intrinsic_actual_history_v1" and history["task"] == task
                and history["scope"] == SCOPE and history["accepted"] is False and history.get("records")
                and history["bridge_lock"]["sha256"] == entry["bridge_lock"]["sha256"]
                and history["next_request"]["sha256"] == entry["expected_request"]["sha256"]
                and envelope["schema"] == "filtered_wang_intrinsic_next_native_request_v1" and envelope["task"] == task
                and envelope["scope"] == SCOPE and envelope["bridge_lock"]["sha256"] == entry["bridge_lock"]["sha256"]
                and envelope["native_request"] == doc["request"] and envelope["actual_native_measurements_required"] is True
                and envelope["accepted"] is False and envelope["final_identity_locked"] is False and envelope["remote_submissions"] == 0,
                "Monitor cannot replace the registered actual intrinsic history/request")
        target = checked(prepared["tasks"][task]["target"])
        original = checked(prepared["tasks"][task]["reference_lock"])
        registry = checked(lock["parameter_registry"])
        head = lock["selected_head_sha256"]
        request = doc["request"]
        require(lock["DT_slope"] == original["DT_slope"] == 1. and lock["DT_offset_s"] == original["DT_offset_s"]
                and original["offset_frozen_for_all_candidates"] is True
                and original["fitted_DT_regression"] is False and original["fitted_probabilistic_choice_readout"] is False
                and lock["geometry"] == original["geometry"] and lock["native_protocol"] == original["native_protocol"]
                and lock["geometry"]["total_neurons"] == 1000*int(task[0])
                and lock["native_protocol"]["stimulus_duration_ms"] == 500. and lock["native_protocol"]["threshold_hz"] == 25.
                and registry["phase"] == "intrinsic" and [row["name"] for row in registry["parameters"]] == list(PRIMARY)
                and history["registry_sha256"] == registry["registry_sha256"] and envelope["registry"] == lock["parameter_registry"]
                and history["selected_head_sha256"] == envelope["selected_head_sha256"] == head
                and head == _digest(dict(base_bridge_sha256=lock["base_bridge_sha256"], class_gain_spec=lock["selected_class_gain_spec"])),
                "Intrinsic selected-head, PRIMARY4 registry, geometry or fixed DT clock changed")
        require(request["schema"] == "filtered_wang_intrinsic_native_requests_v1" and request["task"] == task
                and request["phase"] == "all" and request["scope"] == SCOPE
                and request["bridge_lock_sha256"] == entry["bridge_lock"]["sha256"]
                and request["selected_head_sha256"] == head
                and request["selected_reference_bank_sha256"] == lock["selected_reference_bank"]["sha256"]
                and request["filtered_target_sha256"] == target["target_sha256"] == envelope["target_sha256"] == history["target_sha256"]
                and request["filtered_target_file_sha256"] == prepared["tasks"][task]["target"]["sha256"]
                and request["base_bridge_sha256"] == lock["base_bridge_sha256"]
                and request["base_evidence_sha256"] == lock["base_evidence_sha256"]
                and request["baseline_bank_sha256"] == lock["original_baseline_bank"]["sha256"]
                and request["paired_plan_sha256"] == doc["plan"]["sha256"] == lock["paired_plan"]["sha256"]
                and request["registration"] == lock["registration"] and _digest(request) == doc["request_content_sha256"],
                "Submitted physical request differs from exact target/input/head/paired-plan ancestry")
        trials = request["trials"]
        require(2 <= len(trials) <= 5 and trials[0]["id"] == "reference-selected-head"
                and trials[0]["parameters"] == lock["current_intrinsic_parameters"]
                and trials[0]["repeat_ids"] in ([0], [0, 1, 2])
                and all(t["class_gain_spec"] == lock["selected_class_gain_spec"] and t["threshold_hz"] == 25.
                        and t["thresholds_hz"] == [25.] and t["repeat_ids"] == trials[0]["repeat_ids"] for t in trials)
                and len({t["id"] for t in trials}) == len(trials), "Intrinsic head/circuit/readout must match every submitted trial")
        attestation_path = Path(entry["deployment"]["path"]).with_name("official_start_attestation.json")
        attestation = read(attestation_path)
        require(attestation.get("ref") == job["kernel_slug"] and type(attestation.get("version_number")) is int
                and attestation["version_number"] == 1 and attestation.get("is_private") is True
                and attestation.get("machine_shape") == "NvidiaTeslaT4"
                and attestation.get("source_fingerprint") == doc["source_fingerprint"] == submission["source_fingerprint"],
                "Flat official private source attestation must identify this exact submitted v1")
        preparation_path = Path(entry["deployment"]["path"]).with_name("local_preparation.json")
        preparation = read(preparation_path)
        require(preparation["schema"] == "intrinsic_filtered_wang_local_preparation_v1"
                and all(preparation[name]["sha256"] == expected for name, expected in (
                    ("prepared_run", prepared_pin["sha256"]), ("bridge_lock", entry["bridge_lock"]["sha256"]),
                    ("history", entry["prior_history"]["sha256"]), ("next_request", entry["expected_request"]["sha256"])))
                and preparation["execution_binding"]["selected_head_sha256"] == head,
                "Local concrete packet preparation must bind the same lock/history/request")
        notebook = checked(doc["notebook"])
        require(job["notebook_sha256"] == doc["notebook"]["sha256"]
                and notebook_fingerprint(notebook) == doc["source_fingerprint"],
                "Local sealed notebook cells differ from the official submitted source fingerprint")
        checked(doc["plan"])
        jobs.append(dict(entry, task=task, ref=job["kernel_slug"], version=1, selected_head_sha256=head,
            attestation=pin(attestation_path), local_preparation=pin(preparation_path), notebook=doc["notebook"], paired_plan=doc["plan"]))
        tasks.add(task)
        refs.add(job["kernel_slug"])
    return plan_pin, prepared_pin, jobs


def _python_closure(root, seeds):
    """Static local import closure: bind sources without importing numerical code."""
    root = Path(root).resolve()
    pending, seen = [Path(path).resolve() for path in seeds], set()
    while pending:
        path = pending.pop()
        if path in seen or not path.is_file():
            continue
        seen.add(path)
        try:
            tree = ast.parse(path.read_text(encoding="utf-8-sig"))
        except (SyntaxError, UnicodeError):
            continue
        package = list(path.relative_to(root).parts[:-1])
        for node in ast.walk(tree):
            modules = []
            if isinstance(node, ast.Import):
                modules = [alias.name.split(".") for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                prefix = package[:len(package)-node.level+1] if node.level else []
                base = prefix+(node.module.split(".") if node.module else [])
                modules = [base, *[base+alias.name.split(".") for alias in node.names if alias.name != "*"]]
            for module in modules:
                if not module:
                    continue
                candidate = root.joinpath(*module).with_suffix(".py")
                if not candidate.is_file():
                    candidate = root.joinpath(*module, "__init__.py")
                if candidate.is_file() and candidate not in seen:
                    pending.append(candidate)
    return seen


def source_paths(base_repo):
    local = [ROOT/"tools"/name for name in (
        "monitor_intrinsic_filtered_wang.py", "monitor_adaptive_filtered_wang.py", "intrinsic_filtered_wang_gpu.py",
        "intrinsic_filtered_wang_native.py", "intrinsic_filtered_wang_hosted_entry.py", "advance_intrinsic_filtered_wang.py",
        "adaptive_filtered_wang_gpu.py", "adaptive_filtered_wang_hosted_entry.py", "filtered_wang_gpu.py",
        "filtered_wang_native.py", "filtered_wang_hosted_entry.py", "advance_filtered_native_wang.py", "run_filtered_native_wang.py",
        "route_filtered_wang_bayesian.py")]
    local += [ROOT/"behavioral/research"/name for name in ("filtered_wang_target.py", "targeted_wang_search.py",
        "filtered_wang_bayesian.py", "native_sampling_design.py")]
    approved = [path for path in _shared.source_paths(base_repo) if Path(path).resolve().is_relative_to(Path(base_repo).resolve())]
    approved += [Path(base_repo)/"tools/deploy_sized_wang_hosted_resume.py"]
    return sorted(_python_closure(ROOT, local) | _python_closure(base_repo, approved), key=str)


def bindings(args, jobs):
    result, expanded = {}, set()
    def add(path, expected=None, recurse=True):
        path = Path(path).resolve()
        key, actual = str(path), sha(path)
        require(expected is None or expected == actual, "Pinned dependency changed before monitor binding: "+key)
        require(key not in result or result[key] == actual, "Conflicting source/dependency pin")
        result[key] = actual
        if not recurse or key in expanded:
            return
        expanded.add(key)
        try:
            value = read(path)
        except (ValueError, UnicodeError):
            return
        def walk(item, skip_prepared_deployment=False):
            if isinstance(item, dict):
                if isinstance(item.get("path"), str) and isinstance(item.get("sha256"), str) and len(item["sha256"]) == 64:
                    target = Path(item["path"])
                    add(target if target.is_absolute() else path.parent/target, item["sha256"])
                    return
                local_preparation = str(item.get("schema", "")).endswith("local_preparation_v1")
                for name, child in item.items():
                    # Preparation pins precede the permitted submission/status
                    # update; the plan separately pins the exact submitted doc.
                    if local_preparation and name == "deployment":
                        continue
                    walk(child)
            elif isinstance(item, list):
                for child in item:
                    walk(child)
        walk(value)
    add(args.plan)
    add(args.prepared)
    for job in jobs:
        for name in ("bridge_lock", "deployment", "prior_history", "expected_request", "attestation", "local_preparation", "notebook", "paired_plan"):
            add(job[name]["path"], job[name]["sha256"])
    for path in source_paths(args.base_repo):
        add(path, recurse=False)
    return result


def assert_bound(state):
    for path, expected in state["bindings"].items():
        if sha(path) != expected:
            raise SourceChanged("A bound intrinsic source/input changed: "+path)


def execute(command, cwd, log, *, timeout):
    environment = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")
    environment.update({name: "1" for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
        "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "TORCH_NUM_THREADS")})
    try:
        result = subprocess.run([str(value) for value in command], cwd=cwd, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=timeout, env=environment)
    except subprocess.TimeoutExpired as error:
        write_text(log, safe_log(error.stdout)+"\n"+safe_log(error.stderr)+"\nLocal stage timed out.\n")
        raise LocalStageError("Local stage timed out; log preserved: "+str(log)) from None
    write_text(log, safe_log(result.stdout)+"\n"+safe_log(result.stderr))
    if result.returncode:
        raise LocalStageError(f"Local stage exited {result.returncode}; log preserved: {log}")
    return result.stdout


def bounded_child(command, cwd, log, *, timeout, deadline):
    remaining = deadline-time.monotonic()
    if remaining <= 0:
        raise OperationalWatchdog("Intrinsic operational watchdog reached before local child")
    try:
        return execute(command, cwd, log, timeout=min(timeout, remaining))
    except LocalStageError:
        if time.monotonic() >= deadline:
            raise OperationalWatchdog("Watchdog reached; partial output and failure log preserved") from None
        raise


@contextmanager
def numerical_slot(lock_factory, coordination):
    acquired = None
    for index in (0, 1):
        candidate = lock_factory(Path(coordination)/f"single_thread_CPU_slot_{index}")
        try:
            candidate.__enter__()
            acquired = candidate
            break
        except RuntimeError as error:
            if "Another process" not in str(error):
                raise
    if acquired is None:
        raise CPUUnavailable("Both global single-thread numerical slots are occupied")
    try:
        yield
    finally:
        acquired.__exit__(*sys.exc_info())


ADMISSION_SCRIPT = """import json,sys
from tools import advance_intrinsic_filtered_wang as a
from tools import intrinsic_filtered_wang_native as n
p,l,t,r=a._read_lock(sys.argv[1])
hp,h,c=a._history(sys.argv[2],p,l,t,r)
ep,e=a._load(sys.argv[3]); pp,prepared=a._load(sys.argv[4])
a.require(l['prepared_run']['sha256']==pp['sha256'] and h['next_request']['sha256']==ep['sha256'], 'Actual lock/history/request binding differs')
a.require(e['bridge_lock']['sha256']==p['sha256'] and e['selected_head_sha256']==l['selected_head_sha256'], 'Expected input head differs')
a._native_ancestry(p,l,e['native_request'])
n.validate_trials(e['native_request'],l['current_intrinsic_parameters'],l['selected_class_gain_spec'],l['mode'])
a.require(not any(record['parameters']==trial['parameters'] and set(trial['repeat_ids'])<=set(record['repeat_ids']) for trial in e['native_request']['trials'][1:] for record in h['records']), 'Requested intrinsic point already measured')
a.write_new(sys.argv[5],dict(schema='intrinsic_monitor_local_admission_v1',task=l['task'],prepared=pp,bridge_lock=p,prior_history=hp,expected_request=ep,selected_head_sha256=l['selected_head_sha256'],native_request_sha256=a.digest(e['native_request']),qualification_recomputed=True,actual_history_recomputed=True,remote_submissions=0,accepted=False))
"""


def immutable_stage(folder, marker, command, log, args, state, lock_factory, *, prior_receipt=None):
    marker = Path(folder)/marker
    if exists(marker):
        require(prior_receipt is not None and prior_receipt["sha256"] == sha(marker)
                and Path(prior_receipt["path"]).resolve() == marker.resolve(),
                "Uncheckpointed or foreign numerical result is preserved; do not assume it was verified by this controller")
        return pin(marker)
    require(prior_receipt is None, "A checkpointed numerical result is missing; preserve the failed attempt")
    require(not exists(folder), "Incomplete numerical stage is preserved; use a new reviewed attempt: "+str(folder))
    assert_bound(state)
    with numerical_slot(lock_factory, args.coordination_root):
        bounded_child(command, ROOT, log, timeout=args.collect_timeout if "--collect" in [str(x) for x in command] else args.local_timeout,
                      deadline=args._deadline)
    assert_bound(state)
    require(exists(marker), "Numerical stage did not write its immutable result: "+str(marker))
    return pin(marker)


def freeze_inventory(watch, job, folder):
    inventory_path = Path(watch["inventory"])
    raw = read_bytes(inventory_path)
    inventory = json.loads(raw)
    require(inventory["ref"] == job["ref"] and type(inventory["version_number"]) is int and inventory["version_number"] == 1
            and inventory["session_status"].upper() == watch["status"]
            and inventory["backup_complete"] is True and inventory["status"] == "backed_up"
            and inventory.get("listing_stale") is False
            and inventory["available_files"] == inventory["downloaded_files"]
            and inventory["available_files"] >= 0
            and (inventory["available_files"] > 0 or watch["status"] in TERMINAL_FAILURE),
            "Only exact terminal, nonstale, complete backups may be frozen")
    require(watch["status"] in TERMINAL, "Running/queued output is not a terminal bank")
    frozen_path = Path(folder)/"terminal_inventory"/(hashlib.sha256(raw).hexdigest()+".json")
    write_bytes_new(frozen_path, raw)
    return pin(frozen_path)


def retained_signals(watch, deployment):
    return _shared.retained_signals(watch, deployment)


def _validate_admission(receipt, job, prepared_pin):
    admission = checked(receipt)
    require(admission["schema"] == "intrinsic_monitor_local_admission_v1" and admission["task"] == job["task"]
            and admission["prepared"]["sha256"] == prepared_pin["sha256"]
            and all(admission[name]["sha256"] == job[name]["sha256"] for name in ("bridge_lock", "prior_history", "expected_request"))
            and admission["selected_head_sha256"] == job["selected_head_sha256"]
            and admission["qualification_recomputed"] is True and admission["actual_history_recomputed"] is True
            and admission["native_request_sha256"] == _digest(checked(job["expected_request"])["native_request"])
            and admission["remote_submissions"] == 0 and admission["accepted"] is False,
            "Numerical admission did not authenticate the actual selected-head history/request")


def _validate_bank(receipt, inventory, job):
    bank = checked(receipt)
    require(bank["schema"] == "filtered_wang_verified_intrinsic_bank_v1" and bank["status"] == "independently_verified_native_bank"
            and bank["bridge_lock"]["sha256"] == job["bridge_lock"]["sha256"]
            and bank["selected_head_sha256"] == job["selected_head_sha256"]
            and bank["deployment"]["sha256"] == job["deployment"]["sha256"]
            and bank["inventory"]["sha256"] == inventory["sha256"]
            and bank["baseline_selected_replay_passed"] is True and bank["raw_human_outcomes_used"] is False,
            "Collector must produce the exact intrinsic bank on the immutable terminal inventory")
    cost = checked(bank["cost_ledger"])
    require(cost["inventory"]["sha256"] == inventory["sha256"] and cost["remote"]["ref"] == job["ref"]
            and cost["remote"]["version"] == 1 and cost["synthetic"] is False and cost["fantasy"] is False,
            "Intrinsic actual-cost ledger must preserve the same exact remote inventory")
    return bank["cost_ledger"]


def _validate_advance(receipt, bank, job):
    advance = checked(receipt)
    require(advance["schema"] == "filtered_wang_intrinsic_local_advance_v1" and advance["task"] == job["task"]
            and advance["bridge_lock"]["sha256"] == job["bridge_lock"]["sha256"]
            and advance["selected_head_sha256"] == job["selected_head_sha256"]
            and advance["parent_history"]["sha256"] == job["prior_history"]["sha256"]
            and advance["native_bank"]["sha256"] == bank["sha256"]
            and advance["remote_submissions"] == 0 and advance["accepted"] is False and advance["final_identity_locked"] is False,
            "Intrinsic ingest output must preserve its exact actual parent and cannot accept a fit")
    history = checked(advance["actual_history"])
    require(history["schema"] == "filtered_wang_intrinsic_actual_history_v1" and history["task"] == job["task"]
            and history["bridge_lock"]["sha256"] == job["bridge_lock"]["sha256"]
            and history["selected_head_sha256"] == job["selected_head_sha256"]
            and history["next_request"] == advance["next_request"] and history["accepted"] is False,
            "Next intrinsic history/request linkage differs")
    if advance["next_request"] is not None:
        expected = checked(advance["next_request"])
        require(expected["schema"] == "filtered_wang_intrinsic_next_native_request_v1"
                and expected["bridge_lock"]["sha256"] == job["bridge_lock"]["sha256"]
                and expected["selected_head_sha256"] == job["selected_head_sha256"]
                and expected["accepted"] is False and expected["remote_submissions"] == 0,
                "Returned next request must remain local and on the fixed selected head")
    return advance


def _retain(state, receipt):
    state["bindings"][receipt["path"]] = receipt["sha256"]


def process_job(args, job, row, state, controller_path, lock_factory):
    folder = args.output/job["task"]
    mkdir(folder)
    stage = "actual_lock_history_admission"
    try:
        admission_dir = folder/"admission_01"
        admission = immutable_stage(admission_dir, "admission.json", [args.numerical_python, "-B", "-c", ADMISSION_SCRIPT,
            job["bridge_lock"]["path"], job["prior_history"]["path"], job["expected_request"]["path"], args.prepared,
            admission_dir/"admission.json"], folder/"admission_01.log", args, state, lock_factory,
            prior_receipt=row.get("admission"))
        _validate_admission(admission, job, state["prepared"])
        row["admission"] = admission
        _retain(state, admission)
        save(controller_path, state)
        if row.get("terminal_inventory") is None:
            attempts = row.get("observation_attempts", 0)+1
            row.update(stage="observing_exact_intrinsic_job", observation_attempts=attempts, ref=job["ref"], version=1)
            save(controller_path, state)
            assert_bound(state)
            try:
                bounded_child([args.api_python, "-B", "-m", "tools.deploy_wang_accuracy_dt", "observe", job["deployment"]["path"]],
                    args.base_repo, folder/f"observation_{attempts:05d}.log", timeout=args.observe_timeout, deadline=args._deadline)
            except LocalStageError as error:
                assert_bound(state)
                row.update(stage="observation_failure_preserved_retry_pending", error=str(error), last_failure_at=now())
                return
            assert_bound(state)
            watch_path = Path(job["deployment"]["path"]).with_name("watch.json")
            watch = read(watch_path)
            require(watch["ref"] == job["ref"] and type(watch["version"]) is int and watch["version"] == 1,
                    "Observer returned another notebook or version")
            row.update(status=watch["status"], checked_at=watch["checked_at"], watch=str(watch_path),
                backup_complete=watch.get("backup_complete"), available_files=watch.get("available_files"),
                downloaded_files=watch.get("downloaded_files"))
            row.update(retained_signals(watch, Path(job["deployment"]["path"])))
            row.pop("error", None)
            if watch["status"] not in TERMINAL or not watch.get("backup_complete"):
                if watch["status"] in TERMINAL_FAILURE:
                    row["stage"] = "preserving_failed_outputs"
                return
            row["terminal_inventory"] = freeze_inventory(watch, job, folder)
            row["terminal_watch"] = write_new(folder/"terminal_watch.json", watch)
            _retain(state, row["terminal_inventory"])
            _retain(state, row["terminal_watch"])
            row["stage"] = "terminal_backup_frozen"
            save(controller_path, state)
        watch = checked(row["terminal_watch"])
        if watch["status"] in TERMINAL_FAILURE:
            row["failure_cost_record"] = write_new(folder/"failed_job_cost_pending.json", dict(
                schema="intrinsic_failed_remote_job_cost_retention_v1", ref=job["ref"], version=1,
                deployment=job["deployment"], bridge_lock=job["bridge_lock"], terminal_inventory=row["terminal_inventory"],
                terminal_watch=row["terminal_watch"], observed_status=watch["status"],
                authoritative_job_wall_seconds=None, native_device_seconds=None, authoritative_cost_pending=True,
                no_cost_imputed_from_observer_elapsed_time=True, unchanged_retry_authorized=False, accepted=False))
            _retain(state, row["failure_cost_record"])
            row["stage"] = "terminal_failure_preserved_requires_cause_review"
            return
        stage = "intrinsic_native_review"
        review_dir = folder/"intrinsic_native_review_01"
        review = immutable_stage(review_dir, "verified_bank.json", [args.numerical_python, "-B",
            ROOT/"tools/intrinsic_filtered_wang_gpu.py", "--base-repo", args.base_repo, "--collect", job["deployment"]["path"],
            "--inventory", row["terminal_inventory"]["path"], "--output", review_dir], folder/"intrinsic_native_review_01.log", args, state, lock_factory,
            prior_receipt=row.get("native_review"))
        cost_pin = _validate_bank(review, row["terminal_inventory"], job)
        row.update(native_review=review, actual_cost_ledger=cost_pin)
        _retain(state, review)
        _retain(state, cost_pin)
        save(controller_path, state)
        stage = "intrinsic_actual_cost_and_ingest"
        advance_dir = folder/"intrinsic_advance_01"
        advanced = immutable_stage(advance_dir, "advance.json", [args.numerical_python, "-B",
            ROOT/"tools/advance_intrinsic_filtered_wang.py", "ingest", "--bridge-lock", job["bridge_lock"]["path"],
            "--bank", review["path"], "--history", job["prior_history"]["path"],
            "--expected-request", job["expected_request"]["path"], "--output", advance_dir],
            folder/"intrinsic_advance_01.log", args, state, lock_factory, prior_receipt=row.get("actual_advance"))
        result = _validate_advance(advanced, review, job)
        _retain(state, advanced)
        _retain(state, result["actual_history"])
        if result["next_request"] is not None:
            _retain(state, result["next_request"])
        row.update(stage="intrinsic_round_ingested", actual_advance=advanced, policy_history=result["actual_history"],
            next_request=result["next_request"], decision=result["decision"], accepted=False)
    except CPUUnavailable:
        row.update(stage="waiting_for_global_single_thread_CPU_slot", waiting_stage=stage)
    except (SourceChanged, OperationalWatchdog):
        raise
    except (LocalStageError, ValueError, OSError, KeyError) as error:
        row.update(stage="local_stage_failure_preserved_requires_review", failed_stage=stage,
                   error=safe_log(str(error)), failure_preserved_at=now())


def _sleep(args, state):
    remaining = min(args.poll_seconds, max(0., args._deadline-time.monotonic()))
    while remaining > 0:
        chunk = min(60., remaining)
        time.sleep(chunk)
        remaining -= chunk
        assert_bound(state)
        if time.monotonic() >= args._deadline:
            break


def run(args):
    plan_pin, prepared_pin, jobs = load_plan(args.plan, args.prepared)
    args.output = Path(args.output).resolve()
    args.coordination_root = Path(args.coordination_root).resolve()
    mkdir(args.output)
    mkdir(args.coordination_root)
    sys.path.insert(0, str(Path(args.base_repo).resolve()))
    from tools import kaggle_parallel_vision as kaggle
    require(Path(kaggle.__file__).resolve() == Path(args.base_repo).resolve()/"tools/kaggle_parallel_vision.py",
            "Use the approved observer/backup runtime in a fresh controller process")
    with ExitStack() as locks:
        locks.enter_context(kaggle.state_lock(args.output/"controller"))
        for job in sorted(jobs, key=lambda value: value["ref"]):
            locks.enter_context(kaggle.state_lock(Path(job["deployment"]["path"]).parent/"adaptive_observer_controller"))
            identity = _digest(dict(ref=job["ref"], version=1))
            locks.enter_context(kaggle.state_lock(args.coordination_root/("exact_job_"+identity)))
        controller_path = args.output/"controller.json"
        runtime = {name: str(Path(getattr(args, name)).resolve()) for name in ("base_repo", "api_python", "numerical_python", "coordination_root")}
        if exists(controller_path):
            state = read(controller_path)
            require(state["schema"] == SCHEMA and state["plan"] == plan_pin and state["prepared"] == prepared_pin
                    and state["runtime"] == runtime, "Resume must retain the exact intrinsic plan/runtime")
            assert_bound(state)
            if state["status"] in ("intrinsic_round_ingested", "action_required"):
                return state
            state.update(pid=os.getpid(), resumed_at=now())
        else:
            initial_bindings = bindings(args, jobs)
            require(initial_bindings[str(Path(args.plan).resolve())] == plan_pin["sha256"]
                    and initial_bindings[str(Path(args.prepared).resolve())] == prepared_pin["sha256"],
                    "Plan or preparation changed between intake and immutable source binding")
            state = dict(schema=SCHEMA, pid=os.getpid(), plan=plan_pin, prepared=prepared_pin,
                bindings=initial_bindings, runtime=runtime, started_at=now(), tasks={},
                status="observing_exact_intrinsic_submissions", maximum_single_thread_numerical_workers=2,
                submissions_performed=0, accepted=False)
        args._deadline = time.monotonic()+args.max_seconds
        save(controller_path, state)
        for poll in range(args.max_polls):
            assert_bound(state)
            if time.monotonic() >= args._deadline:
                break
            for job in jobs:
                row = state["tasks"].setdefault(job["task"], {})
                if row.get("stage") in DONE:
                    continue
                try:
                    process_job(args, job, row, state, controller_path, kaggle.state_lock)
                except OperationalWatchdog:
                    state.update(status="operational_watchdog_reached_not_scientific_stop", finished_at=now())
                    save(controller_path, state)
                    return state
                state["updated_at"] = now()
                save(controller_path, state)
            if len(state["tasks"]) == len(jobs) and all(row.get("stage") in DONE for row in state["tasks"].values()):
                state.update(status="intrinsic_round_ingested" if all(row["stage"] == "intrinsic_round_ingested" for row in state["tasks"].values())
                             else "action_required", finished_at=now())
                save(controller_path, state)
                return state
            if poll+1 < args.max_polls:
                _sleep(args, state)
        state.update(status="operational_watchdog_reached_not_scientific_stop", finished_at=now())
        save(controller_path, state)
        return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--base-repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--api-python", type=Path, default=Path("C:/Users/YRS/AppData/Local/Programs/Python/Python313/python.exe"))
    parser.add_argument("--numerical-python", type=Path, required=True)
    parser.add_argument("--coordination-root", type=Path, default=ROOT.parent/"work/native_intrinsic_observer_coordination")
    parser.add_argument("--poll-seconds", type=int, default=60)
    parser.add_argument("--max-polls", type=int, default=720)
    parser.add_argument("--max-seconds", type=float, default=43200.)
    parser.add_argument("--observe-timeout", type=float, default=240.)
    parser.add_argument("--collect-timeout", type=float, default=1800.)
    parser.add_argument("--local-timeout", type=float, default=600.)
    args = parser.parse_args()
    if not (30 <= args.poll_seconds <= 3600 and 1 <= args.max_polls <= 2880 and 30 <= args.max_seconds <= 86400
            and 30 <= args.observe_timeout <= 600 and 30 <= args.collect_timeout <= 3600 and 30 <= args.local_timeout <= 1800):
        parser.error("Use bounded polling, watchdog and local-stage timeouts")
    try:
        result = run(args)
    except Exception as error:
        mkdir(args.output)
        result = dict(schema=SCHEMA, status="bound_source_or_controller_failure_preserved", error=safe_log(str(error)),
                      pid=os.getpid(), finished_at=now(), submissions_performed=0, accepted=False)
        write_new(Path(args.output)/f"controller_failure_{time.time_ns()}.json", result)
        print(json.dumps(result, ensure_ascii=False))
        raise
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
