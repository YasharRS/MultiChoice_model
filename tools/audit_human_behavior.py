"""Audit actual pinned MATLAB behavioral observations against saved Vision IDs."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from behavioral.audit import audit_repository
from behavioral.contract import PINNED_ANALYSIS_COMMIT


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-repo',required=True,type=Path)
    parser.add_argument('--vision-inventory-root',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--expected-commit',default=PINNED_ANALYSIS_COMMIT)
    parser.add_argument('--seed',type=int,default=0)
    args=parser.parse_args(argv)
    report=audit_repository(args.source_repo,args.vision_inventory_root,args.output,
                            expected_commit=args.expected_commit,seed=args.seed)
    print(json.dumps({key:report[key] for key in ('status','rows_total','counts_by_task','flags')}))
    return 1 if report['inaccessible_or_unsupported_main_results'] else 0


if __name__=='__main__':
    raise SystemExit(main())
