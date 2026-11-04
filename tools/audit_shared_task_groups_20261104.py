"""Audit cross-task group leakage before proposing a joint K3/K4 fit.

Reads only the existing fold metadata. No trial outcomes, fitting or split
replacement occurs. Exact subject IDs cannot establish physical-person identity.
"""
import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path


def audit(protocol):
    tasks = ("3class", "4class")
    result = {}
    for grouping in ("source", "subject"):
        banks = {task: protocol["tasks"][task]["folds"][grouping] for task in tasks}
        maps = {}
        for task, folds in banks.items():
            if len(folds) != 5 or {f["fold"] for f in folds} != set(range(5)):
                raise ValueError("Preserve original five folds")
            entries = [(str(item), int(f["fold"])) for f in folds for item in f["validation_ids"]]
            if len({item for item, _ in entries}) != len(entries):
                raise ValueError("Held groups must occur exactly once within each task")
            maps[task] = dict(entries)
            for f in folds:
                train, held = set(f["train_ids"]), set(f["validation_ids"])
                if train & held:
                    raise ValueError("Existing within-task train/held overlap")
                if train | held != set(maps[task]):
                    raise ValueError("Existing group partition does not cover the task")
        common = set(maps[tasks[0]]) & set(maps[tasks[1]])
        contexts = []
        for index in range(5):
            context = {"fold": index, "tasks": {}}
            held_union = set().union(*(set(banks[t][index]["validation_ids"]) for t in tasks))
            for task in tasks:
                f = banks[task][index]
                train = set(f["train_ids"])
                held = set(f["validation_ids"])
                proposed = train - held_union
                assert not proposed & held_union
                context["tasks"][task] = dict(original_train_groups=len(train),
                    original_validation_groups=len(held),
                    foreign_held_groups_in_original_TRAIN=len(train & held_union),
                    proposed_purged_TRAIN_groups=len(proposed),
                    held_groups_unchanged=True)
            contexts.append(context)
        result[grouping] = dict(group_counts={t:len(m) for t,m in maps.items()},
            exact_shared_ids=len(common),same_original_fold=sum(maps[tasks[0]][i]==maps[tasks[1]][i] for i in common),
            different_original_fold=sum(maps[tasks[0]][i]!=maps[tasks[1]][i] for i in common),contexts=contexts)
    return dict(schema="cross_task_group_metadata_audit_v1",status="metadata_audited_not_a_joint_fit",
        groupings=result,
        source_identity_scope="Exact canonical source IDs; physical image equivalence needs source/hash verification before joint fitting.",
        subject_identity_scope="Zero exact shared IDs does not establish different people; cross-task physical-person linkage remains to be audited.",
        old_separate_task_fits_invalidated=False,
        required_joint_safeguard="Preserve each original held set and purge its union from both tasks' TRAIN; resolve person identity before a person-held joint claim.",
        normalization_rule="Joint optimization must derive its scales from purged ownTRAIN only. Preserve original200-bootstrap margins unchanged for locked legacy-endpoint reporting; do not feed held-dependent old scales to a shared optimizer.",
        original_protocol_modified=False,new_human_outcomes_read=False,new_fits=0,new_native_paths=0)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError("Preserve previous audits")
    start_wall=time.monotonic();start_cpu=time.process_time()
    raw=args.protocol.read_bytes();report=audit(json.loads(raw.decode('utf-8-sig')))
    report.update(recorded_at=datetime.now(timezone.utc).isoformat(),
        protocol=dict(path=str(args.protocol.resolve()),sha256=hashlib.sha256(raw).hexdigest()),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        actual_process_seconds=time.process_time()-start_cpu,wall_seconds=time.monotonic()-start_wall)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({g:{k:v for k,v in r.items() if k!='contexts'} for g,r in report['groupings'].items()}))
