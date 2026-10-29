"""Describe the prespecified channel-selection gate without relaxing failures."""
import csv
import json
from pathlib import Path
from .calibration import prepare_split_manifest
from .pooling import _events


def pooling_audit(caches,output_dir):
    import numpy as np
    output = Path(output_dir).resolve()
    if output.exists():
        raise ValueError("Refusing to overwrite pooling audit")
    output.mkdir(parents=True)
    result = dict(schema="frozen_bridge_pooling_audit_v1",tasks={})
    csv_rows = []
    for task,cache in caches.items():
        rows,classes = cache["samples"]["train_clean"],cache["classes"]
        split = prepare_split_manifest(rows,classes)
        a = _events(cache["events"]["train_clean"])
        y = np.asarray([r["label"] for r in rows])
        task_result = dict(classes=classes,provenance=cache["provenance"],split=split,cases=[])
        for role,indices in (("calibration_fit",split["fit_indices"]),("all_clean_train",np.arange(len(a)))):
            for method in ("sum","globalmax"):
                x = a[indices] if method == "sum" else a[indices] > 0
                total = x.sum(axis=1,dtype=np.float64)
                means = np.stack([total[y[indices] == k].mean(axis=0) for k in range(len(classes))])
                maximum = means.max(axis=0)
                tied = (means == maximum).sum(axis=0) != 1
                assignments = np.where((maximum > 0)&~tied,means.argmax(axis=0),-1)
                counts = np.bincount(assignments[assignments >= 0],minlength=len(classes)).tolist()
                record = dict(role=role,method=method,rows=len(indices),
                    class_sample_counts=[int(np.sum(y[indices] == k)) for k in range(len(classes))],
                    pool_channel_counts=counts,all_zero_channels=int(np.sum(maximum == 0)),
                    positive_tied_channels=int(np.sum((maximum > 0)&tied)),excluded_channels=int(np.sum(assignments < 0)),
                    missing_classes=[classes[k] for k,n in enumerate(counts) if n == 0],
                    eligible=all(n > 0 for n in counts),class_mean_channel_total=means.mean(axis=1).tolist(),
                    raw_class_channel_means=means.tolist(),channel_class=assignments.tolist())
                task_result["cases"].append(record)
                for channel in range(400):
                    for k,name in enumerate(classes):
                        csv_rows.append(dict(task=task,role=role,method=method,channel=channel,class_name=name,
                            mean_total_activation=float(means[k,channel]),assigned_class="excluded" if assignments[channel] < 0 else classes[assignments[channel]]))
        task_result["status"] = "eligible" if any(c["eligible"] for c in task_result["cases"] if c["role"] == "calibration_fit") else "blocked_empty_population"
        result["tasks"][task] = task_result
    (output/"pooling_audit.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    with (output/"channel_means.csv").open("w",newline="",encoding="utf-8") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    return result
