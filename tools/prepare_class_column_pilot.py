"""Freeze the K3 class-column pilot inputs without loading human outcomes."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from behavioral.research.class_column_plan import point_parameters, select_pilot
from bridge.class_column_capsule import (
    CHECKPOINT_SHA256, HEAD_SHA256, PARENT_MANIFEST_SHA256,
    POSITIVE_SCALE95, SCHEMA, TRAIN_SIGNATURE, TRAINING_SCOPE,
    ClassColumnEvidenceCapsule, mapping_identity, parent_circuit,
    point_mapping_identity,
)

PROTOCOL_SHA256 = 'a66fc488cf004c2e5ac901cb6a610832ca799befbf8ab0bbff03d07472541518'


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def encoded(value) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(',', ':'),
                       ensure_ascii=False, allow_nan=False) + '\n').encode('utf-8')


def prepare(parent: Path, protocol: Path, output: Path) -> dict:
    parent, protocol, output = parent.resolve(), protocol.resolve(), output.resolve()
    if output.exists() or digest(protocol) != PROTOCOL_SHA256:
        raise ValueError('Existing output or changed original protocol')
    source = json.loads((parent / 'class_shared_evidence' / 'manifest.json').read_text('utf-8'))
    if (source['schema'] != 'human_TRAIN_class_shared_transfer_v33'
            or source['task'] != '3class' or source['context'] != 'source_0'
            or source['TRAIN_signature'] != TRAIN_SIGNATURE
            or source['parent']['manifest_sha256'] != PARENT_MANIFEST_SHA256
            or source['parent']['mapping_sha256'] != HEAD_SHA256
            or source['parent']['positive_scale95'] != POSITIVE_SCALE95
            or source['parent']['circuit'] != parent_circuit()
            or source['raw_human_records_included'] is not False
            or source['human_response_targets_included'] is not False):
        raise ValueError('Frozen parent identity or private-data scope changed')
    p = json.loads(protocol.read_text('utf-8'))
    folds = p['tasks']['3class']['folds']['source']
    ids = sorted(folds[0]['train_ids'])
    if len(folds) != 5 or len(ids) != 84 or len(set(ids)) != 84:
        raise ValueError('Original source_0 ownTRAIN membership changed')
    manifest = dict(schema=SCHEMA, task='3class', classes=['cow', 'dog', 'horse'],
        identity=source['identity'], parent=source['parent'], points={},
        context='source_0', TRAIN_signature=TRAIN_SIGNATURE,
        training_scope=TRAINING_SCOPE, human_supervision_used=True,
        raw_human_records_included=False, human_response_targets_included=False,
        SNN_training=False, per_image_normalization=False,
        probabilities_are_sensory_input=False, mapping_sha256='')
    for name, value in point_parameters().items():
        manifest['points'][name] = dict(parameters=value, mapping_sha256='')
    for name in manifest['points']:
        manifest['points'][name]['mapping_sha256'] = point_mapping_identity(manifest, name)
    manifest['mapping_sha256'] = mapping_identity(manifest)
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='class-column-', dir=output.parent))
    try:
        for folder in ('evidence_inputs', 'human_evidence'):
            shutil.copytree(parent / folder, stage / folder)
        (stage / 'class_column_evidence').mkdir()
        path = stage / 'class_column_evidence' / 'manifest.json'
        path.write_bytes(encoded(manifest))
        capsule = ClassColumnEvidenceCapsule(path.parent, digest(path), '3class', CHECKPOINT_SHA256)
        selection = select_pilot(capsule, ids)
        source_ids = {row['source_id'] for row in capsule.samples['test_noisy']}
        if not set(ids).issubset(source_ids) or len(source_ids) != 108:
            raise ValueError('TRAIN sources do not match frozen presented stimuli')
        audit = dict(schema='goal35_K3_class_column_preparation_v1',
            status='prepared_not_submitted', protocol=dict(path=str(protocol), sha256=digest(protocol)),
            parent=dict(path=str(parent), manifest_sha256=digest(parent / 'class_shared_evidence' / 'manifest.json')),
            capsule_manifest=dict(relative_path='class_column_evidence/manifest.json', sha256=digest(path)),
            TRAIN_signature=TRAIN_SIGNATURE, ownTRAIN_source_ids=ids,
            pilot_selection=selection, five_point_parameters=point_parameters(),
            human_outcomes_read=False, held_human_outcomes_read=False,
            native_paths_executed=0, execution_ready=False)
        (stage / 'preparation.json').write_bytes(encoded(audit))
        stage.rename(output)
        return audit
    except BaseException:
        shutil.rmtree(stage)
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--parent', type=Path, required=True)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.parent, args.protocol, args.output),
                     sort_keys=True, ensure_ascii=False))
