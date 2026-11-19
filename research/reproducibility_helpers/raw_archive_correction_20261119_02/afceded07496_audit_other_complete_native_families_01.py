"""Read-only common-target raw-choice audit of older complete native banks."""
from pathlib import Path
from collections import Counter, defaultdict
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


def pin(path):
    p = Path(path)
    raw = p.read_bytes()
    return dict(path=str(p), sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw))


def checked(value):
    p = Path(value["path"])
    raw = p.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == value["sha256"]
    return json.loads(raw)


def save(path, value):
    with path.open("x", encoding="utf8", newline="\n") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def run():
    cpu = time.process_time()
    wall = time.monotonic()
    assert not OUT.exists()
    OUT.mkdir()
    census = json.loads((A / "native_banks.json").read_bytes())
    targets = {t: json.loads((O / t / "target.json").read_bytes()) for t in ("3class", "4class")}
    admitted, excluded, failures = [], [], []
    bank_schema = "verified_wang_accuracy_dt_native_bank_v1"
    selected = [value for value in census if value["fields"].get("schema") == bank_schema]
    for item in selected:
        try:
            bank = checked(item)
            task = bank["task"]
            target = targets[task]
            n, k = target["images"], len(target["classes"])
            if bank["status"] != "independently_verified_native_bank" or not bank["native_controls_eligible"]:
                excluded.append(dict(bank=item["path"], reason="invalid/unknown native controls"))
                continue
            if bank["phase"] != "all" or bank["image_ids"] != target["image_ids"]:
                excluded.append(dict(bank=item["path"], reason="not all original images", phase=bank["phase"], images=len(bank["image_ids"])))
                continue
            repeats = bank["repeat_ids"]
            assert repeats and len(repeats) == len(set(repeats)) and all(type(x) is int for x in repeats)
            raw = checked(bank["endpoints"])
            assert len(raw) == n * len(repeats)
            assert {(row["index"], row["repeat"]) for row in raw} == {(i, r) for i in range(n) for r in repeats}
            grouped = defaultdict(list)
            for row in raw:
                assert target["image_metadata"][str(row["index"])] == [row["source_id"], row["noise_level"], row["label"]]
                assert type(row["choice"]) is int and -1 <= row["choice"] < k
                assert int(row["choice"] >= 0) + int(row["tie"]) + int(row["timeout"]) == 1
                grouped[row["label"], row["noise_level"]].append(row)
            cells = []
            for cell in target["cells"]:
                part = grouped[cell["label"], cell["noise_level"]]
                assert len(part) == 36 * len(repeats)
                accuracy = statistics.fmean(row["choice"] == cell["label"] for row in part)
                cells.append(dict(label=cell["label"], noise_level=cell["noise_level"],
                    raw_accuracy=accuracy, human_accuracy=cell["choice"][cell["label"]],
                    absolute_error=abs(accuracy - cell["choice"][cell["label"]])))
            admitted.append(dict(task=task, bank=pin(item["path"]), endpoints=bank["endpoints"],
                model_parameters=bank["parameters"], geometry_sha256=bank["geometry_sha256"],
                protocol_sha256=bank["protocol_sha256"], full_images=n, repeat_ids=repeats,
                raw_accuracy_MAE=statistics.fmean(cell["absolute_error"] for cell in cells),
                all_declared_repeats_scored=True, cells=cells,
                historical_native_control_eligibility=True, no_new_raw_fixture_reexecution=True))
        except (OSError, ValueError, AssertionError, KeyError) as error:
            failures.append(dict(bank=item["path"], error=repr(error)))
    ranked = sorted(admitted, key=lambda row: (row["task"], row["raw_accuracy_MAE"]))
    minima = {}
    for task in targets:
        eligible = [row for row in ranked if row["task"] == task]
        repeated = [row for row in eligible if len(row["repeat_ids"]) >= 3]
        minima[task] = dict(best_measured=eligible[0] if eligible else None,
                            best_at_least_R3=repeated[0] if repeated else None,
                            complete_bank_views=len(eligible))
    save(OUT / "endpoint_bank_audit.json", dict(schema="older_verified_native_bank_common_raw_accuracy_audit_v1",
        source=pin(__file__), census=pin(A / "native_banks.json"), native_bank_schema=bank_schema,
        selected_schema_bank_count=len(selected), minima=minima, admitted=ranked, excluded=excluded,
        failures=failures, raw_choices_not_fitted_decoder=True, no_favorable_repeat_slices=True,
        old_objective_values_not_ranked=True, targets={task:pin(O / task / "target.json") for task in targets},
        interpretation="Whole declared native bank repeats, not a new final-model selection; previously verified controls reused as provenance, not rerun.",
        new_native_runs=0, new_fits=0, no_API=True, accepted=False, goal_remains_paused=True,
        CPU_seconds=time.process_time()-cpu, wall_seconds=time.monotonic()-wall))
    print(json.dumps(dict(report=pin(OUT / "endpoint_bank_audit.json"), admitted=len(admitted),
        excluded=len(excluded), failures=len(failures), minima={t:{name:(dict(error=row["raw_accuracy_MAE"],
        R=len(row["repeat_ids"]), path=row["bank"]["path"]) if row else None) for name,row in result.items()
        if name in ("best_measured", "best_at_least_R3")} for t,result in minima.items()})))


if __name__ == "__main__":
    sys.path.insert(0, str(R))
    from tools.monitor_intrinsic_filtered_wang import numerical_slot
    from tools.kaggle_parallel_vision import state_lock
    with numerical_slot(state_lock, R.parent / "work/native_intrinsic_observer_coordination"):
        run()
