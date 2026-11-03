"""Isolated standard-library API operations for the two registered K4 shards."""
from pathlib import Path
import argparse
import json

from tools.recurrence_execution import upload, verify


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--action', choices=('upload', 'verify'), required=True)
    for name in ('jobs', 'state', 'proof', 'output'):
        p.add_argument('--' + name, type=Path)
    a = p.parse_args()
    result = upload(a.jobs, a.state, a.proof) if a.action == 'upload' else verify(a.jobs, a.state, a.output)
    print(json.dumps(dict(status=result['status'])))
