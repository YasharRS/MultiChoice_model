"""Prepare existing immutable private capsules on the preferred new owners.

This publishes no new human data or notebook and never switches shared credentials.
The original capsules contain legacy aggregate files skipped by the bootstrap;
their bytes remain unchanged. Fresh filtered targets and raw subjects stay local.
"""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import argparse
import hashlib
import json
from pathlib import Path

from tools.kaggle_parallel_vision import registered_profiles, write_json, now
from tools.stage_continuous_wang_inputs import stage_one


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--policy', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--K3-template', type=Path, required=True)
    parser.add_argument('--W0-template', type=Path, required=True)
    args = parser.parse_args()
    policy = json.loads(args.policy.read_text(encoding='utf-8'))
    profiles = registered_profiles()
    specifications = [('3class', 'arminarabi', args.K3_template),
                      ('4class', 'mehrdaddolatabadi', args.W0_template)]
    plans = []
    for task, owner, template_path in specifications:
        template = json.loads(template_path.read_text(encoding='utf-8'))
        if owner not in policy['preferred_for_next_eligible_request'] or profiles[owner].get('credential_store') != 'os_keychain':
            raise ValueError('Only currently preferred isolated new owners may receive inputs')
        if template['status'] != 'verified_private_v1' or template['plan']['task'] != task:
            raise ValueError('The original task capsule needs an exact verified private input template')
        plan = deepcopy(template['plan'])
        plan.update(account=owner, profile=owner, dataset=owner+'/'+plan['dataset'].split('/')[1])
        if plan['private'] is not True or plan['expected_version'] != 1:
            raise ValueError('Only unchanged private version-one capsules are authorized')
        if hashlib.sha256(Path(plan['source']['path']).read_bytes()).hexdigest() != plan['source']['sha256']:
            raise ValueError('Original approved source capsule changed')
        plans.append(plan)
    args.output.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        records = list(pool.map(lambda p: stage_one(p, args.output/(p['task']+'.json')), plans))
    result = dict(schema='preferred_native_GPU_private_input_staging_v1', checked_at=now(),
        tasks=[dict(task=r['plan']['task'], owner=r['plan']['account'], dataset=r['plan']['dataset'],
                    status=r['status'], journal=str(args.output/(r['plan']['task']+'.json'))) for r in records],
        notebook_submissions=0, raw_human_uploads=0, new_filtered_target_uploads=0)
    write_json(args.output/'status.json', result)
    print(json.dumps(result), flush=True)
    return 0 if all(r['status']=='verified_private_v1' for r in records) else 2


if __name__ == '__main__':
    raise SystemExit(main())
