"""Bind three new K3 native repeat shards to the frozen ownTRAIN pilot."""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from behavioral.research.class_column_plan import key, load_capsule, make_plan, select_pilot
from bridge.class_column_capsule import CHECKPOINT_SHA256
from tools.prepare_class_column_pilot import digest, encoded

PARENT_DESIGN_SHA256 = '5d723fd36809a6c3b4c6bc215fc7aae6d53b67a83133cbd27a3a357e00f9d823'
OLD_FIXTURE = 'validation_evidence/shared_coupling/3class_parent.npz'
NEW_FIXTURE = 'validation_evidence/class_column/3class_t11_parent.npz'


def prepare(capsule_root: Path, parent_design: Path, output: Path) -> dict:
    capsule_root, parent_design, output = map(Path.resolve,
        (capsule_root, parent_design, output))
    if output.exists() or digest(parent_design) != PARENT_DESIGN_SHA256:
        raise ValueError('Existing output or altered fixed native control design')
    preparation_path = capsule_root / 'preparation.json'
    prep = json.loads(preparation_path.read_text('utf-8'))
    if (prep['status'] != 'prepared_not_submitted' or prep['human_outcomes_read']
            or prep['held_human_outcomes_read'] or prep['native_paths_executed'] != 0):
        raise ValueError('New source must be frozen without human outcome access')
    mpath = capsule_root / 'class_column_evidence' / 'manifest.json'
    if digest(mpath) != prep['capsule_manifest']['sha256']:
        raise ValueError('Prepared capsule changed')
    capsule = load_capsule(mpath.parent, digest(mpath), '3class', CHECKPOINT_SHA256)
    selection = select_pilot(capsule, prep['ownTRAIN_source_ids'])
    if selection != prep['pilot_selection']:
        raise ValueError('Prospective outcome-free selection changed')
    parent = json.loads(parent_design.read_text('utf-8'))
    if (parent['task'] != '3class' or parent['context'] != 'source_0'
            or parent['parent_anchor']['relative_path'] != OLD_FIXTURE):
        raise ValueError('Wrong prior physical anchor')
    relocated_anchor = deepcopy(parent['parent_anchor'])
    relocated_anchor['relative_path'] = NEW_FIXTURE
    output.mkdir(parents=True)
    summary = dict(schema='goal35_K3_class_column_three_shard_plan_preparation_v1',
        status='plans_verified_not_submitted', parent_design=dict(path=str(parent_design), sha256=digest(parent_design)),
        capsule_manifest=dict(path=str(mpath), sha256=digest(mpath)),
        source_selection_sha256=selection['table_sha256'], repeat_shards={},
        human_outcomes_read=False, native_paths_executed=0)
    for repeat in (0, 1, 2):
        spec = dict(task='3class', context='source_0', parameter_key=key(capsule),
            repeat=repeat, ownTRAIN_source_ids=prep['ownTRAIN_source_ids'],
            pilot_selection=selection, reference_candidate=deepcopy(parent['reference_candidate']),
            anchor_batches=deepcopy(parent['anchor_batches']),
            parent_anchor_batch=deepcopy(parent['parent_anchor_batch']),
            parent_anchor=deepcopy(relocated_anchor),
            method='prospective_class_column_two_DoF_five_point_native_pilot_v35')
        plan = make_plan(capsule, '3class', spec)
        path = output / f'repeat_{repeat}.json'
        path.write_bytes(encoded(dict(spec=spec, native_plan=plan)))
        summary['repeat_shards'][str(repeat)] = dict(path=str(path), sha256=digest(path),
            native_plan_sha256=plan['plan_sha256'], batches=len(plan['batches']),
            new_image_paths=plan['coverage']['native_data_paths'])
    if (sum(s['new_image_paths'] for s in summary['repeat_shards'].values()) != 2250
            or any(s['batches'] != 73 for s in summary['repeat_shards'].values())):
        raise ValueError('Full three-repeat pilot scope changed')
    (output / 'preparation.json').write_bytes(encoded(summary))
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--capsule-root', required=True, type=Path)
    parser.add_argument('--parent-design', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    result = prepare(args.capsule_root, args.parent_design, args.output)
    print(json.dumps(dict(status=result['status'], repeat_shards=result['repeat_shards']), sort_keys=True))
