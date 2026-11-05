"""Audit K3 pilot membership from source metadata, without human outcomes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from behavioral.pilot.common import fingerprint
from behavioral.research.class_column_plan import select_pilot
from bridge.class_column_capsule import CHECKPOINT_SHA256, TRAIN_SIGNATURE, ClassColumnEvidenceCapsule
from tools.prepare_class_column_pilot import digest, encoded

PROTOCOL_SHA256 = 'a66fc488cf004c2e5ac901cb6a610832ca799befbf8ab0bbff03d07472541518'


def binding(path: Path) -> dict:
    return dict(path=str(path.resolve()), sha256=digest(path.resolve()))


def review(protocol: Path, capsule_root: Path, plans: Path, output: Path) -> dict:
    protocol, capsule_root, plans, output = map(Path.resolve,
        (protocol, capsule_root, plans, output))
    if output.exists() or digest(protocol) != PROTOCOL_SHA256:
        raise ValueError('Existing review or changed original protocol')
    p = json.loads(protocol.read_text('utf-8'))
    train = sorted(p['tasks']['3class']['folds']['source'][0]['train_ids'])
    parent_manifest = capsule_root / 'human_evidence' / 'manifest.json'
    capsule_manifest = capsule_root / 'class_column_evidence' / 'manifest.json'
    capsule = ClassColumnEvidenceCapsule(capsule_manifest.parent, digest(capsule_manifest),
        '3class', CHECKPOINT_SHA256)
    prepared = json.loads((plans / 'preparation.json').read_text('utf-8'))
    selection = select_pilot(capsule, train)
    if (prepared['status'] != 'plans_verified_not_submitted'
            or prepared['source_selection_sha256'] != selection['table_sha256']
            or prepared['capsule_manifest']['sha256'] != digest(capsule_manifest)):
        raise ValueError('Frozen three-shard selection changed')
    samples = capsule.samples['test_noisy']
    indices = [i for i, row in enumerate(samples) if row['source_id'] in train]
    counts = {name: sum(any(row['source_id'] == source for row in samples)
        for source in train if source.startswith(name + '/')) for name in capsule.classes}
    if (len(train) != 84 or len(set(train)) != 84 or len(indices) != 420
            or counts != dict(cow=28, dog=28, horse=28)
            or not set(selection['image_indices']).issubset(indices)
            or len(selection['image_indices']) != 150):
        raise ValueError('Pilot membership or class balance differs from ownTRAIN')
    report = dict(schema='goal35_K3_ownTRAIN_source_membership_review_v1',
        status='verified', task='3class', context='source_0',
        TRAIN_signature=TRAIN_SIGNATURE, ownTRAIN_source_ids=train,
        ownTRAIN_source_ids_sha256=fingerprint(train),
        ownTRAIN_images=420, ownTRAIN_image_indices=indices,
        class_source_counts=counts, pilot_selection_sha256=fingerprint(selection),
        pilot_image_indices=selection['image_indices'],
        protocol=binding(protocol),
        stimulus_preparation=binding(capsule_root / 'preparation.json'),
        stimulus_plan=binding(plans / 'preparation.json'),
        parent_human_manifest=binding(parent_manifest),
        human_outcome_files_opened=False, held_human_outcomes_read=False,
        raw_human_records_uploaded=False, native_paths_executed=0)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(encoded(report))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('protocol', 'capsule-root', 'plans', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    value = review(args.protocol, args.capsule_root, args.plans, args.output)
    print(json.dumps(dict(status=value['status'], ownTRAIN_images=value['ownTRAIN_images'],
        pilot_images=len(value['pilot_image_indices']), source_counts=value['class_source_counts']), sort_keys=True))
