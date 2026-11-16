"""Verify exact local restart handoff and no acceptance from ambiguous snapshots."""

from hashlib import sha256
import json
from pathlib import Path

import pytest

from tools import prepare_continuous_wang_hosted_resume as resume


def fixture(root, *, status='COMPLETE', paused=True, task='3class', previous='yasharrs/prior-fit',
            pending=None, backup_complete=True, specification_verified=True):
    owner = previous.split('/')[0]
    objective = resume.save(root/'objective.json', {})
    tasks = []
    for label in resume.watch.OWNERS:
        payload = root/f'{label}.bin'
        payload.write_bytes(b'frozen aggregate evidence')
        identity = resume.bind(payload)
        body = f'PAYLOAD = "{payload.name}"\nPAYLOAD_SHA256 = "{identity["sha256"]}"\nRESUME_FROM = ""\n'
        notebook = resume.save(root/f'{label}.ipynb', dict(cells=[dict(cell_type='code', source=body)]))
        tasks.append(dict(task=label, notebook=notebook, input_capsule=identity, raw_human_records_included=False,
                          image_level_human_outcomes_included=False, aggregate_class_noise_human_targets_included=True))
    original = next(row for row in tasks if row['task'] == task)
    source = original['input_capsule']
    handoff = resume.save(root/'handoff.json', dict(schema=resume.watch.HANDOFF, objective=objective, tasks=tasks))
    dataset = owner+'/input'
    exact = resume.save(root/'exact_saved_run.json', dict(
        task=task, ref=previous, version=1, owner=owner, private_gpu=True, handoff=handoff,
        source_fingerprint=resume.notebook_fingerprint(resume.watch.Path(original['notebook']['path']).read_text(
            encoding='utf-8')), dataset=dataset, input_readback=dict(
                dataset=dataset, version=1, is_private=True, files=1, payload=dict(
                    remote_name=Path(source['path']).name, sha256=source['sha256'], bytes=Path(source['path']).stat().st_size))))
    inv_root = root/'artifact_inventory'
    inv_root.mkdir()
    folder = root/'artifact_backups'/f'hosted-{task}'/sha256(previous.encode()).hexdigest()[:12]/'v1'
    folder.mkdir(parents=True)
    values = {
        'source_identity.json': dict(task=task, package_sha256=source['sha256'], objective=objective['sha256']),
        'optimization/checkpoint.json': dict(schema=resume.loop.SCHEMA, task=task, incarnation=source['sha256'],
                                             pending=pending, final=None, specification='a' * 64),
    }
    if paused:
        values['paused_checkpoint.json'] = dict(status='session_checkpoint_saved')
    files = []
    for name, values in values.items():
        local = folder/name.replace('/', '_')
        receipt = resume.save(local, values)
        files.append(dict(name='wang_fit/'+name, backup_status='verified', local_path=receipt['path'],
                          downloaded_bytes=local.stat().st_size, sha256=receipt['sha256']))
    inventory = resume.save(inv_root/f'hosted-{task}.json', dict(
        schema='vision_artifact_inventory_v1', job=f'hosted-{task}', account=owner, ref=previous, version_number=1,
        session_status=status, backup_complete=backup_complete, listing_stale=False, local_directory=str(folder),
        files=files))
    review = resume.save(root/'review.json', dict(
        task=task, schema=resume.review.SCHEMA, local_objective_registration=objective, input_capsule=source,
        package_sha256=source['sha256'], kaggle_ref=previous, kaggle_version=1, whole_version_preserved=True,
        verified_disposition=None, final_release_complete=False, pending=pending, inventory=inventory,
        checkpoint_specification_validation='exact_local_recomputation' if specification_verified else None))
    mount = f'/kaggle/input/notebooks/{previous}/wang_fit'
    return handoff, review, exact, mount, original


def test_resume_changes_only_the_mount_assignment(tmp_path):
    handoff, review, exact, mount, original = fixture(tmp_path)
    created = resume.prepare(handoff['path'], review['path'], exact['path'], mount, tmp_path/'new')
    checked, report = resume.validate_prepared(created['path'])
    assert checked == created
    assert report['input_capsule'] == original['input_capsule']
    assert report['required_checkpoint_attachment'] == dict(
        ref='yasharrs/prior-fit', version=1, owner='yasharrs', is_private=True)
    original_bytes = Path(original['notebook']['path']).read_bytes()
    resumed_bytes = Path(report['notebook']['path']).read_bytes()
    encoded_mount = json.dumps(f'RESUME_FROM = "{mount}"')[1:-1].encode()
    original_line = json.dumps('RESUME_FROM = ""')[1:-1].encode()
    assert resumed_bytes.replace(encoded_mount, original_line) == original_bytes
    assert report['remote_submissions'] == 0


@pytest.mark.parametrize(('status', 'paused', 'message'), [
    ('QUEUED', True, 'must be stopped'),
    ('COMPLETE', False, 'pause marker'),
])
def test_requires_stopped_paused_source(tmp_path, status, paused, message):
    handoff, review, exact, mount, _ = fixture(tmp_path, status=status, paused=paused)
    with pytest.raises(ValueError, match=message):
        resume.prepare(handoff['path'], review['path'], exact['path'], mount, tmp_path/'new')
    assert not (tmp_path/'new').exists()


def test_resume_mount_cannot_point_to_another_owner():
    with pytest.raises(ValueError, match='canonical'):
        resume.validate_mount('yasharrs/prior-fit', '/kaggle/input/notebooks/hmohammadi03/prior-fit/wang_fit')


def test_saved_snapshot_for_the_exact_alternate_w0_owner_is_recovery_only(tmp_path):
    pending = dict(parameters={'w_plus': 1.6}, repeat_ids=[0, 1, 2])
    handoff, review, exact, mount, _ = fixture(tmp_path, paused=False, task='4class',
                                             previous=resume.watch.W0_YSHAHIR_REF, pending=pending)
    created = resume.prepare(handoff['path'], review['path'], exact['path'], mount, tmp_path/'new',
                             recover_saved_snapshot=True)
    checked, report = resume.validate_prepared(created['path'])
    assert checked == created
    assert report['required_checkpoint_attachment']['ref'] == resume.watch.W0_YSHAHIR_REF
    assert report['target_owner'] == 'yshahir'
    assert report['recovery_only_if_editor_stopped'] is True
    assert 'recover_if_editor_stopped' in Path(report['notebook']['path']).name
    assert report['remote_submissions'] == 0


@pytest.mark.parametrize(('change', 'message'), [
    ({'previous': 'yshahir/another-w0'}, 'assigned owner'),
    ({'pending': None}, 'verified pending trial'),
    ({'paused': True}, 'no pause marker'),
    ({'status': 'RUNNING'}, 'must be stopped'),
    ({'backup_complete': False}, 'entire output preserved'),
    ({'specification_verified': False}, 'exact optimizer specification'),
])
def test_saved_snapshot_recovery_rejects_unverified_origin_or_checkpoint(tmp_path, change, message):
    settings = dict(paused=False, task='4class', previous=resume.watch.W0_YSHAHIR_REF,
                    pending=dict(parameters={'w_plus': 1.6}, repeat_ids=[0, 1, 2]))
    handoff, review, exact, mount, _ = fixture(tmp_path, **(settings | change))
    with pytest.raises(ValueError, match=message):
        resume.prepare(handoff['path'], review['path'], exact['path'], mount, tmp_path/'new',
                       recover_saved_snapshot=True)
    assert not (tmp_path/'new').exists()


def test_saved_snapshot_recovery_rejects_mutated_checkpoint_bytes(tmp_path):
    pending = dict(parameters={'w_plus': 1.6}, repeat_ids=[0])
    handoff, review, exact, mount, _ = fixture(tmp_path, paused=False, pending=pending)
    created = resume.prepare(handoff['path'], review['path'], exact['path'], mount, tmp_path/'new',
                             recover_saved_snapshot=True)
    reviewed = resume.checked(review)
    checkpoint = next(row for row in resume.checked(reviewed['inventory'])['files']
                      if row['name'] == 'wang_fit/optimization/checkpoint.json')
    path = Path(checkpoint['local_path'])
    path.write_bytes(path.read_bytes().replace(b'1.6', b'1.7'))
    with pytest.raises(ValueError, match='Inventory SHA256 mismatch'):
        resume.validate_prepared(created['path'])
