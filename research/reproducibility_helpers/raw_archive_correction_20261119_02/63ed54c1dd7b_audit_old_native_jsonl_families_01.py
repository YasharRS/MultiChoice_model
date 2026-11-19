"""Audit older preserved real native endpoint families, without refits or API."""
from pathlib import Path
from collections import defaultdict, Counter
import hashlib
import json
import statistics
import time
import sys

R = Path(r"C:\Users\YRS\Documents\ChatGPT\Multi Alternative Decision-Making\Multichoice_goal38_restart")
B = Path(r"C:\Users\YRS\Documents\ChatGPT\Multi alternative decision making project")
O = B / "output/filtered_wang_fit_20261118_01"
A = O / "best_raw_archive_audit_01"
OUT = O / "best_raw_archive_other_families_01"


def physical(path):
    return "\\\\?\\" + str(Path(path).absolute())


def pin(path):
    raw = Path(physical(path)).read_bytes()
    return dict(path=str(path), sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw))


def read(path):
    return json.loads(Path(physical(path)).read_bytes())


def eligible(entry, bank, row):
    for key in ("readout_eligible", "native_controls_eligible"):
        if key in entry:
            return entry[key] is True
    if bank.get("native_controls_eligible") is True:
        return True
    table = entry.get("threshold_eligibility", {})
    return table.get(row.get("candidate"), {}).get(str(float(row.get("threshold_hz", -1))), False) is True


def run():
    cpu, wall = time.process_time(), time.monotonic()
    census = read(A / "native_banks.json")
    targets = {t: read(O / t / "target.json") for t in ("3class", "4class")}
    files = {}
    inventory_errors, exclusions, scores = [], [], []
    for item in census:
        bank = read(item["path"])
        # These are handled in the parent's current-bank/record audit.
        if bank.get("schema") == "verified_wang_accuracy_dt_native_bank_v1" or "records" in bank:
            continue
        for origin, entries in (("jobs", bank.get("jobs", [])), ("candidates", bank.get("candidates", []))):
            if not isinstance(entries, list):
                continue
            for entry in entries:
                if not isinstance(entry, dict) or "endpoint_path" not in entry:
                    continue
                if entry.get("status") == "invalid":
                    exclusions.append(dict(bank=item["path"], source=origin, reason="native entry invalid"))
                    continue
                value = dict(path=entry["endpoint_path"], sha256=entry["endpoint_sha256"])
                files.setdefault((value["path"], value["sha256"]), []).append(dict(bank=item, entry=entry, metadata=bank, origin=origin))
        for key in ("endpoints", "reference_endpoints", "paired_reference_endpoints"):
            value = bank.get(key)
            if isinstance(value, dict) and "path" in value and "sha256" in value:
                files.setdefault((value["path"], value["sha256"]), []).append(dict(bank=item, entry=bank, metadata=bank, origin=key))
    payloads = {}
    for (path, expected), contexts in files.items():
        try:
            raw = Path(physical(path)).read_bytes()
            assert hashlib.sha256(raw).hexdigest() == expected, "raw endpoint SHA mismatch"
            if expected in payloads:
                payloads[expected]["aliases"].append(path)
                continue
            payloads[expected] = dict(path=path, aliases=[])
            stripped = raw.lstrip()
            if stripped.startswith(b"["):
                rows = json.loads(raw)
            else:
                rows = [json.loads(line) for line in raw.decode("utf-8-sig").splitlines() if line.strip()]
            assert isinstance(rows, list)
            groups = defaultdict(list)
            for row in rows:
                if row.get("split") != "test_noisy":
                    continue
                if row.get("task") not in targets:
                    continue
                setting = row.get("setting", {})
                identity = (row["task"], row.get("candidate"), json.dumps(setting, sort_keys=True),
                    row.get("threshold_hz"), row.get("readout_gate_fraction"), row.get("readout_rule"),
                    row.get("readout_dwell_ms"), row.get("readout_margin_hz"))
                groups[identity].append(row)
            for identity, data in groups.items():
                task = identity[0]
                target = targets[task]
                n, k = target["images"], len(target["classes"])
                ids = {row["index"] for row in data}
                repeats = sorted({row["repeat"] for row in data})
                if ids != set(range(n)) or len(data) != n * len(repeats) or len({(r["index"], r["repeat"]) for r in data}) != len(data):
                    exclusions.append(dict(endpoint=path, task=task, candidate=identity[1], reason="partial/repeated image coverage", images=len(ids), rows=len(data), repeats=repeats))
                    continue
                proven = [context for context in contexts if eligible(context["entry"], context["metadata"], data[0])]
                if not proven:
                    exclusions.append(dict(endpoint=path, task=task, candidate=identity[1], reason="native control/readout eligibility not proven"))
                    continue
                grouped = defaultdict(list)
                for row in data:
                    assert target["image_metadata"][str(row["index"])] == [row["source_id"], row["noise_level"], row["label"]], "different source/image/class/noise identity"
                    assert type(row["choice"]) is int and -1 <= row["choice"] < k
                    assert int(row["choice"] >= 0) + int(row["tie"]) + int(row["timeout"]) == 1
                    grouped[row["label"], row["noise_level"]].append(row)
                cells = []
                for cell in target["cells"]:
                    part = grouped[cell["label"], cell["noise_level"]]
                    assert len(part) == 36 * len(repeats)
                    value = statistics.fmean(row["choice"] == cell["label"] for row in part)
                    cells.append(dict(label=cell["label"], noise_level=cell["noise_level"], raw_accuracy=value,
                        human_accuracy=cell["choice"][cell["label"]], absolute_error=abs(value-cell["choice"][cell["label"]])))
                scores.append(dict(task=task, endpoint=dict(path=path, sha256=expected),
                    bank=proven[0]["bank"], schema=proven[0]["metadata"]["schema"], candidate=identity[1],
                    setting=json.loads(identity[2]), threshold=identity[3], gate=identity[4],
                    rule=identity[5], dwell=identity[6], margin=identity[7], full_images=n, repeats=repeats,
                    actual_paths=len(data), raw_accuracy_MAE=statistics.fmean(cell["absolute_error"] for cell in cells), cells=cells,
                    all_declared_repeats_used=True, fold_head_used_as_one_fixed_model_not_mixed=any(c["entry"].get("fold_specific_head") for c in proven),
                    trained_decision_readout=False, existing_native_control_proof_reused=True))
        except (OSError, ValueError, AssertionError, KeyError) as error:
            inventory_errors.append(dict(endpoint=path, error=repr(error)))
    scores.sort(key=lambda row: (row["task"], row["raw_accuracy_MAE"]))
    minima = {}
    for task in targets:
        rows = [row for row in scores if row["task"] == task]
        repeated = [row for row in rows if len(row["repeats"]) >= 3]
        minima[task] = dict(best=rows[0] if rows else None, best_R3_or_more=repeated[0] if repeated else None)
    output = OUT / "old_JSONL_native_audit.json"
    with output.open("x", encoding="utf8", newline="\n") as stream:
        json.dump(dict(schema="older_jobs_candidates_jsonl_native_common_raw_accuracy_audit_v1", source=pin(__file__),
            bank_census=pin(A / "native_banks.json"), endpoint_files_referenced=len(files), unique_payloads_read=len(payloads),
            complete_model_views=len(scores), minima=minima, scores=scores, exclusions=exclusions, failures=inventory_errors,
            selection_scope="One fixed candidate/head and decision rule per complete bank; never a per-fold winner mixture or favorable repeat slice.",
            new_fits=0, new_native_runs=0, no_API=True, accepted=False, goal_remains_paused=True,
            CPU_seconds=time.process_time()-cpu, wall_seconds=time.monotonic()-wall), stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(dict(report=pin(output), complete_views=len(scores), files=len(files), errors=len(inventory_errors),
        minima={task:{key:dict(error=row["raw_accuracy_MAE"],R=len(row["repeats"]),candidate=row["candidate"],path=row["endpoint"]["path"]) if row else None for key,row in values.items()} for task,values in minima.items()})))


if __name__ == "__main__":
    sys.path.insert(0, str(R))
    from tools.monitor_intrinsic_filtered_wang import numerical_slot
    from tools.kaggle_parallel_vision import state_lock
    with numerical_slot(state_lock, R.parent / "work/native_intrinsic_observer_coordination"):
        run()
