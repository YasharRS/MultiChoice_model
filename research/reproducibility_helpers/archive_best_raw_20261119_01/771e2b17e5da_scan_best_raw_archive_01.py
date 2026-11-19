"""Read-only census of real archive summaries; no model execution or fitting."""
from pathlib import Path
import os
import json
import hashlib
from collections import Counter
import sys
import statistics

OLD = Path(r"C:\Users\YRS\Documents\ChatGPT\Multi Alternative Decision-Making")
BASE = Path(r"C:\Users\YRS\Documents\ChatGPT\Multi alternative decision making project")
OUT = BASE / "output/filtered_wang_fit_20261118_01/best_raw_archive_audit_01"


def longpath(path):
    return "\\\\?\\" + str(Path(path).absolute())


def census():
    files, errors = {}, []
    for root in (OLD / "work", BASE / "output", BASE / "work"):
        for directory, dirs, names in os.walk(longpath(root)):
            dirs[:] = [x for x in dirs if not (
                x.startswith((".", "__")) or any(t in x.lower() for t in (
                    "pytest", "test_temp", "test_tmp", "tests", "test_", "node_modules",
                    "venv", "vision_runtime", "site-packages", "offline_wheels", "synthetic", "mock_"))
                or str(Path(directory, x)).removeprefix("\\\\?\\") == str(OUT))]
            for name in names:
                if not name.endswith(".json") or not any(t in name.lower() for t in (
                    "score", "bank", "comparison", "result", "manifest", "review", "history")):
                    continue
                p = Path(directory, name)
                try:
                    size = p.stat().st_size
                    if size < 25_000_000:
                        clean = str(p).removeprefix("\\\\?\\")
                        files[clean] = dict(path=clean, bytes=size)
                except OSError as exc:
                    errors.append(dict(path=str(p), error=str(exc)))
    OUT.mkdir(exist_ok=True)
    (OUT / "candidate_files.json").write_text(json.dumps(list(files.values()), indent=2) + "\n", encoding="utf-8")
    (OUT / "inventory_errors.json").write_text(json.dumps(errors, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(dict(files=len(files), total_MB=sum(x["bytes"] for x in files.values()) / 1e6,
                          errors=len(errors), names=Counter(Path(x).name for x in files).most_common(18))))


def summaries():
    entries = json.loads((OUT / "candidate_files.json").read_text())
    unique, errors, schemas, scores, banks = {}, [], Counter(), [], []
    for entry in entries:
        p = entry["path"]
        try:
            raw = Path(longpath(p)).read_bytes()
            sha = hashlib.sha256(raw).hexdigest()
            if sha in unique:
                unique[sha]["aliases"].append(p)
                continue
            d = json.loads(raw.decode("utf-8-sig"))
            if not isinstance(d, dict):
                continue
            unique[sha] = dict(path=p, aliases=[])
            schema = d.get("schema", "(none)")
            schemas[str(schema)] += 1
            context = {key: d[key] for key in ("schema", "task", "status", "scope", "phase", "repeat_ids",
                       "image_ids", "native_controls_eligible", "parameters", "geometry_sha256",
                       "protocol_sha256", "endpoints", "records", "target", "target_sha256") if key in d}
            if "bank" in str(schema) and ("native" in str(schema) or "wang" in str(schema)):
                banks.append(dict(path=p, sha256=sha, fields=context))

            def visit(obj, trail, task=None, depth=0):
                if depth > 8:
                    return
                if isinstance(obj, dict):
                    task = obj.get("task", task)
                    m = obj.get("metrics")
                    objective = obj.get("objective")
                    if isinstance(m, dict) and (isinstance(objective, dict) or "weighted" in m or
                                                "accuracy_mae" in m):
                        scores.append(dict(path=p, sha256=sha, object_path=trail, task=task, schema=schema,
                            status=d.get("status"), metrics=m, objective=objective,
                            own_status=obj.get("status"), complete_coverage=obj.get("complete_coverage"),
                            new_native_runs=d.get("new_native_runs"), parameters=d.get("parameters"),
                            repeats=obj.get("repeats"), native_paths=obj.get("native_paths")))
                    for k, v in obj.items():
                        if k in ("metrics", "residuals", "conditions", "native_response_matrix", "samples",
                                 "artifacts", "files", "groups", "predictions", "history", "manifest"):
                            continue
                        visit(v, trail + "/" + k, k if k in ("3class", "4class") else task, depth + 1)
                elif isinstance(obj, list) and len(obj) <= 50:
                    for i, v in enumerate(obj):
                        visit(v, trail + "/" + str(i), task, depth + 1)
            visit(d, "", d.get("task"))
        except (OSError, ValueError, UnicodeError) as exc:
            errors.append(dict(path=p, error=str(exc)))
    for name, data in (("unique_files", unique), ("schemas", schemas), ("score_records", scores),
                       ("native_banks", banks), ("parse_errors", errors)):
        (OUT / (name + ".json")).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(dict(unique=len(unique), scores=len(scores), banks=len(banks), errors=len(errors),
                          schemas=schemas.most_common(22))))


def rank_complete_raw_choices():
    scores = json.loads((OUT / "score_records.json").read_text())
    targets = {t: json.loads((OUT.parent / t / "target.json").read_bytes()) for t in ("3class", "4class")}
    cache, included, excluded = {}, [], []
    forbidden = ("readout_calibration", "choice_reporting", "oracle", "noimage", "no_image",
                 "null", "/folds/", "/sampled/", "/fitted/", "synthetic", "smoke_", "fixture")
    for record in scores:
        task = record.get("task")
        if task not in targets:
            continue
        reason = None
        location = (record["path"] + " " + record["object_path"]).lower()
        if any(x in location for x in forbidden):
            reason = "control, posthoc choice decoder, per-fold/partial or synthetic result"
        elif "collapsing_readout_TRAIN_screen" in record["path"]:
            reason = "posthoc TRAIN readout screen, not an independently verified complete native model"
        if reason:
            excluded.append(dict(path=record["path"], object_path=record["object_path"], reason=reason))
            continue
        if record["path"] not in cache:
            cache[record["path"]] = json.loads(Path(longpath(record["path"])).read_bytes())
        root = cache[record["path"]]
        node = root
        for key in record["object_path"].split("/")[1:]:
            node = node[int(key)] if isinstance(node, list) else node[key]
        target = targets[task]
        k, images = len(target["classes"]), target["images"]
        curves = node.get("conditions")
        style = "native_conditions"
        if curves is None:
            curves = node.get("oof", {}).get("curves")
            style = "original_complete_OOF_raw_choice_pipeline"
        if not isinstance(curves, list) or len(curves) != 5 * k:
            reason = "no complete class-by-noise raw-choice curve"
        else:
            keys = {(row.get("label"), row.get("noise_level")) for row in curves}
            wanted = {(label, noise) for label in range(k) for noise in (.68, .74, .8, .86, .92)}
            if keys != wanted or any(not isinstance(row.get("model_accuracy"), (int, float)) for row in curves):
                reason = "raw accuracy or canonical class/noise alignment missing"
            elif style == "native_conditions":
                n = node.get("native_paths", 0)
                if not n or n % images or any(row.get("native_paths") != 36 * (n // images) for row in curves):
                    reason = "native repeat/image coverage is partial or unproved"
                elif root.get("actual_native_objective") is False or root.get("complete_coverage") is False:
                    reason = "producer explicitly marks native objective/coverage invalid"
            elif not (node.get("all_required_folds_valid") and node.get("all_observed_groups_predicted")
                      and sum(row.get("validation_rows", 0) for row in curves) == images * 20):
                reason = "original full OOF coverage/validity missing"
        if reason:
            excluded.append(dict(path=record["path"], object_path=record["object_path"], reason=reason))
            continue
        models = {(row["label"], row["noise_level"]): row["model_accuracy"] for row in curves}
        h = {(row["label"], row["noise_level"]): row["choice"][row["label"]] for row in target["cells"]}
        common_error = statistics.fmean(abs(models[key] - h[key]) for key in sorted(h))
        included.append(dict(task=task, score_source=dict(path=record["path"], sha256=record["sha256"]),
            object_path=record["object_path"], schema=record["schema"], kind=style,
            original_metrics=node["metrics"], original_objective=node.get("objective"),
            raw_accuracy_MAE_same_filtered_humans=common_error,
            raw_model_cell_accuracy=[models[key] for key in sorted(h)], native_paths=node.get("native_paths"),
            repeat_count=(node.get("native_paths", 0) // images) if style == "native_conditions" else None,
            full_images=images, true_raw_native_choices=True,
            historic_objective_values_used_to_rank=False))
    # Many copies, observers, cost revisions and repeated reference replays have identical raw choices.
    # Preserve all bindings, but do not count them as new independent models or replications.
    groups = {}
    for row in included:
        key = (row["task"], tuple(round(x, 12) for x in row["raw_model_cell_accuracy"]))
        groups.setdefault(key, []).append(row)
    ranking = []
    for values in groups.values():
        representative = min(values, key=lambda row: (len(row["object_path"]), len(row["score_source"]["path"])))
        representative = dict(representative, equivalent_raw_curves=[dict(source=v["score_source"], object_path=v["object_path"]) for v in values])
        ranking.append(representative)
    ranking.sort(key=lambda row: (row["task"], row["raw_accuracy_MAE_same_filtered_humans"]))
    result = dict(schema="complete_raw_Wang_archive_descriptive_accuracy_ranking_v1", ranking=ranking,
        admitted_score_views=len(included), distinct_task_raw_curves=len(ranking), excluded=excluded,
        rule="Retrospective minimum class-by-noise raw accuracy MAE against the same current filtered humans; confidence never used to choose a map or a winner.",
        heterogeneous_neural_protocols_and_R_not_pooled=True, not_a_confirmed_or_accepted_winner=True,
        posthoc_choice_decoders_excluded=True, new_fits=0, new_native_runs=0, goal_remains_paused=True)
    (OUT / "common_raw_accuracy_ranking.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for task in targets:
        print(task, "top", json.dumps([dict(error=row["raw_accuracy_MAE_same_filtered_humans"], R=row["repeat_count"],
                         source=row["score_source"]["path"], node=row["object_path"]) for row in ranking if row["task"] == task][:7]))
    print(json.dumps(dict(admitted_views=len(included), distinct_curves=len(ranking), excluded=len(excluded))))


if __name__ == "__main__":
    if "--rank" in sys.argv:
        rank_complete_raw_choices()
    elif "--summaries" in sys.argv:
        summaries()
    else:
        census()
