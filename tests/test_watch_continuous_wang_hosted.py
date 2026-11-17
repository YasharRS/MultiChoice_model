from contextlib import nullcontext
from datetime import datetime, timezone
import json

import pytest

from tools import watch_continuous_wang_hosted as watch


def test_session_link_is_distinct_from_exact_version_and_owner():
    selection = watch.parse_ref('https://www.kaggle.com/code/yasharrs/my-run?scriptVersionId=6543', 'yasharrs', 1)
    assert selection == dict(ref='yasharrs/my-run', version=1, session_link_id='6543')
    with pytest.raises(ValueError, match='assigned owner'):
        watch.parse_ref('other/my-run', 'yasharrs', 1)


def test_discovery_is_recent_and_only_hashes_one_unique_match(tmp_path, monkeypatch):
    notebook = tmp_path / 'kernels.ipynb'
    notebook.write_text('{"cells":[]}', encoding='utf-8')
    item = dict(notebook=watch.bind(notebook))
    checked = []
    payloads = []

    def inspect(_client, task, selection, _fingerprint):
        checked.append((task, selection['ref']))
        return dict(ref=selection['ref'], version=1) if selection['ref'].endswith('/match') else None

    def verify(_client, candidate, _item):
        payloads.append(candidate['ref'])
        return dict(verified=True)

    monkeypatch.setattr(watch, 'read_recent_runs', lambda *_: dict(status='available', runs=[
        dict(ref='yasharrs/old', last_run_at='2026-11-15T00:00:00Z'),
        dict(ref='yasharrs/other', last_run_at='2026-11-16T18:01:00Z'),
        dict(ref='yasharrs/match', last_run_at='2026-11-16T18:02:00Z')]))
    monkeypatch.setattr(watch, 'account_client', lambda *_a, **_k: nullcontext())
    monkeypatch.setattr(watch, 'exact_source', inspect)
    monkeypatch.setattr(watch, 'verify_payload', verify)
    proof, status = watch.find_saved('3class', item, None, datetime(2026, 11, 16, 18, tzinfo=timezone.utc))

    assert status == 'exact_private_saved_source_verified'
    assert checked == [('3class', 'yasharrs/other'), ('3class', 'yasharrs/match')]
    assert payloads == ['yasharrs/match']
    assert proof == dict(ref='yasharrs/match', version=1, input_readback=dict(verified=True))


def test_only_exact_log_releases_gpu_and_provisional_cost(tmp_path):
    backup = tmp_path / 'live-log.json'
    measurements = dict(task='3class', repeat_ids=[0], parameters=dict(w_plus=1.7), J=.8, status='scored')
    events = [
        {'data': 'GPU progress: 0, Tesla T4, 91, 492 | 1, Tesla T4, 83, 484', 'time': 30.21},
        {'data': json.dumps(measurements)},
        {'data': json.dumps(dict(measurements, task='4class'))},
        {'data': json.dumps(dict(measurements, J=float('nan')))},
    ]
    document = dict(schema='vision_live_log_backup_v1', source='kaggle_exact_version_log_stream',
                    ref='yasharrs/example', version_number=1, events=events)
    watch.write_json(backup, document)
    inventory = dict(live_log_backup=dict(manifest_path=str(backup), events=len(events)))
    samples, scores = watch.read_log_signals(inventory, tmp_path, '3class', 'yasharrs/example', 1)

    assert scores == [{k: v for k, v in measurements.items() if k != 'task'}]
    assert samples[0]['measured_at'] is None
    assert [device['utilization_percent'] for device in samples[0]['devices']] == [91, 83]
    assert watch.read_log_signals(inventory, tmp_path, '3class', 'yasharrs/other', 1) == ([], [])
    assert watch.read_log_signals(inventory, tmp_path, '3class', 'yasharrs/example', 2) == ([], [])


@pytest.mark.parametrize('canonical', [False, True])
def test_resume_pins_identity_and_preserves_queued_snapshot(tmp_path, monkeypatch, canonical):
    calls = []

    def find(*_):
        calls.append('discover')
        return dict(ref='yasharrs/example', version=1), 'exact_private_saved_source_verified'

    def backup(job, saved, _root, **options):
        assert options == ({'canonical_outputs_only': True} if canonical else {})
        calls.append((job['kernel_slug'], saved['version_number']))
        return dict(ref=saved['ref'], version_number=1, status='awaiting_publication', session_status='QUEUED',
                    checked_at='2026-11-16T18:00:00Z', available_files=0, downloaded_files=0)

    bundle = tmp_path / 'handoff.json'
    watch.write_json(bundle, {})
    monkeypatch.setattr(watch, 'find_saved', find)
    monkeypatch.setattr(watch, 'one', backup)
    first = watch.observe_task('3class', {}, watch.bind(bundle), tmp_path, canonical_outputs_only=canonical)
    second = watch.observe_task('3class', {}, watch.bind(bundle), tmp_path, canonical_outputs_only=canonical)

    assert first == second
    assert first['status'] == 'QUEUED'
    assert first['gpu_samples'] == [] and first['gpu_fresh'] is False
    assert first['provisional_scores'] == []
    assert calls == ['discover', ('yasharrs/example', 1), ('yasharrs/example', 1)]
    with pytest.raises(ValueError, match='different exact version'):
        watch.observe_task('3class', {}, watch.bind(bundle), tmp_path, watch.parse_ref('yasharrs/example', 'yasharrs', 2))

def test_minimum_version_waits_then_verifies_new_exact_saved_version(tmp_path, monkeypatch):
    from types import SimpleNamespace

    with pytest.raises(ValueError, match='explicit notebook ref'):
        watch.parse_ref(None, 'yasharrs', min_version=2)
    selection = watch.parse_ref('yasharrs/example', 'yasharrs', min_version=2)
    notebook = tmp_path / 'original.ipynb'
    notebook.write_text('{"cells":[]}', encoding='utf-8')
    item = dict(notebook=watch.bind(notebook))
    meta = SimpleNamespace(ref=selection['ref'], current_version_number=1, is_private=True, enable_gpu=True,
                           enable_tpu=False, machine_shape='NvidiaTeslaT4', dataset_data_sources=['yasharrs/frozen'],
                           kernel_data_sources=[], competition_data_sources=[], model_data_sources=[])
    response = SimpleNamespace(metadata=meta, blob=SimpleNamespace(source=notebook.read_text(encoding='utf-8')))
    verified = []
    monkeypatch.setattr(watch, 'account_client', lambda *_args, **_kwargs: nullcontext())
    monkeypatch.setattr(watch, 'get_existing', lambda *_args: response)
    monkeypatch.setattr(watch, 'verify_payload', lambda _client, candidate, _item:
                        verified.append(candidate['version']) or {'private': True})

    assert watch.find_saved('3class', item, selection, watch.now()) == (None, 'awaiting_new_saved_version')
    assert verified == []
    meta.current_version_number = 3
    meta.is_private = False
    assert watch.find_saved('3class', item, selection, watch.now()) == (
        None, 'exact_private_saved_source_not_found')
    assert verified == []
    meta.is_private = True
    match, status = watch.find_saved('3class', item, selection, watch.now())
    assert status == 'exact_private_saved_source_verified'
    assert match['version'] == 3 and match['input_readback'] == {'private': True}
    assert verified == [3]

def test_w0_alternate_is_limited_to_the_explicit_operator_notebook():
    with pytest.raises(ValueError, match='assigned owner'):
        watch.w0_selection(watch.W0_YSHAHIR_REF, None, 2)
    with pytest.raises(ValueError, match='alternate owner'):
        watch.w0_selection(None, None, None, use_yshahir=True)
    with pytest.raises(ValueError, match='alternate owner'):
        watch.w0_selection('yshahir/unrelated', None, 2, use_yshahir=True)
    selected = watch.w0_selection(watch.W0_YSHAHIR_REF, None, 2, use_yshahir=True)
    assert selected['min_version'] == 2
    assert watch.owner_for('4class', selected['ref']) == 'yshahir'
    assert watch.owner_for('4class') == 'hmohammadi03'
    assert watch.owner_for('3class', selected['ref']) == 'yasharrs'


def test_w0_alternate_custody_and_backup_use_same_isolated_owner(tmp_path, monkeypatch):
    from types import SimpleNamespace

    ref = watch.W0_YSHAHIR_REF
    selected = watch.w0_selection(ref, None, 2, use_yshahir=True)
    notebook = tmp_path / 'W0.ipynb'
    notebook.write_text('{"cells":[]}', encoding='utf-8')
    handoff = tmp_path / 'handoff.json'
    handoff.write_text('{}', encoding='utf-8')
    item = dict(notebook=watch.bind(notebook))
    meta = SimpleNamespace(ref=ref, current_version_number=2, is_private=True, enable_gpu=True,
                           enable_tpu=False, machine_shape='NvidiaTeslaT4', dataset_data_sources=['yshahir/frozen'],
                           kernel_data_sources=[], competition_data_sources=[], model_data_sources=[])
    response = SimpleNamespace(metadata=meta, blob=SimpleNamespace(source=notebook.read_text(encoding='utf-8')))
    calls = []

    def client(job, **kw):
        calls.append((job['account'], job['profile']))
        return nullcontext()

    def get(_client, job):
        calls.append((job['account'], job['profile'], job['kernel_slug']))
        return response

    def verify(_client, candidate, _item):
        calls.append(candidate['dataset'])
        return dict(version=1, is_private=True)

    def backup(job, saved, _root):
        calls.append((job['account'], job['profile'], saved['version_number']))
        return dict(ref=ref, version_number=2, status='awaiting_publication', session_status='QUEUED',
                    checked_at='2026-11-16T18:00:00Z')

    monkeypatch.setattr(watch, 'account_client', client)
    monkeypatch.setattr(watch, 'get_existing', get)
    monkeypatch.setattr(watch, 'verify_payload', verify)
    monkeypatch.setattr(watch, 'one', backup)
    row = watch.observe_task('4class', item, watch.bind(handoff), tmp_path, selected)
    assert row['owner'] == row['profile'] == 'yshahir'
    assert row['ref'] == ref and row['version'] == 2 and row['status'] == 'QUEUED'
    assert calls == [('yshahir', 'yshahir'), ('yshahir', 'yshahir', ref), 'yshahir/frozen',
                     ('yshahir', 'yshahir', 2)]


@pytest.fixture
def prepared_w0(tmp_path):
    from test_prepare_continuous_wang_hosted_resume import fixture
    from tools import prepare_continuous_wang_hosted_resume as resume

    handoff, review, exact, mount, item = fixture(tmp_path, task='4class', previous=watch.W0_YSHAHIR_REF)
    receipt = resume.prepare(handoff['path'], review['path'], exact['path'], mount, tmp_path/'resume')
    return handoff, receipt, item, exact


def test_resume_selection_requires_new_exact_version_and_intact_custody(prepared_w0):
    handoff, receipt, item, exact = prepared_w0
    for version, message in ((None, 'explicit notebook ref and exact saved version'), (1, 'newer saved identity')):
        selected = watch.w0_selection(watch.W0_YSHAHIR_REF, version, None, use_yshahir=True)
        with pytest.raises(ValueError, match=message):
            watch.resume_selection('4class', item, handoff, selected, receipt['path'])
    selected = watch.w0_selection(watch.W0_YSHAHIR_REF, 2, None, use_yshahir=True)
    assert watch.resume_selection('4class', item, handoff, selected, receipt['path'])['resume_preparation'] == receipt
    with open(exact['path'], 'a', encoding='utf-8') as stream:
        stream.write('\n')
    with pytest.raises(ValueError, match='custody changed'):
        watch.resume_selection('4class', item, handoff, selected, receipt['path'])


@pytest.mark.parametrize(('attachments', 'dataset', 'reported_parent_version', 'error'), [
    (['yshahir/notebook7535f4c07b'], 'yshahir/input', None, None),
    (['yshahir/notebook7535f4c07b/versions/1'], 'yshahir/input/versions/1', 1, None),
    (['yshahir/notebook7535f4c07b/v2'], 'yshahir/input', None, 'different parent'),
    (['yshahir/unrelated'], 'yshahir/input', None, 'different parent'),
    (['yshahir/notebook7535f4c07b', 'yshahir/unrelated'], 'yshahir/input', None, 'one exact parent'),
    ([], 'yshahir/input', None, 'one exact parent'),
    (['yshahir/notebook7535f4c07b'], 'yshahir/another-input', None, 'same private input'),
])
def test_watch_prepared_resume_binds_exact_parent_before_preservation(
        prepared_w0, tmp_path, monkeypatch, attachments, dataset, reported_parent_version, error):
    import sys
    from types import SimpleNamespace

    handoff, receipt, item, _ = prepared_w0
    ref = watch.W0_YSHAHIR_REF
    selected = watch.w0_selection(ref, 2, None, use_yshahir=True)
    bound = watch.resume_selection('4class', item, handoff, selected, receipt['path'])
    code = watch.Path(watch.read(receipt['path'])['notebook']['path']).read_text(encoding='utf-8')
    response = SimpleNamespace(blob=SimpleNamespace(source=code), metadata=SimpleNamespace(
        ref=ref, current_version_number=2, is_private=True, enable_gpu=True, enable_tpu=False,
        machine_shape='NvidiaTeslaT4', dataset_data_sources=[dataset], kernel_data_sources=attachments,
        competition_data_sources=[], model_data_sources=[]))
    calls = []

    def get_kernel(request):
        calls.append(('get', request.user_name, request.kernel_slug, request.version_label))
        return response

    def backup(job, saved, _root):
        calls.append(('backup', job['profile'], saved['version_number']))
        return dict(ref=ref, version_number=2, status='awaiting_publication', session_status='QUEUED',
                    checked_at='2026-11-16T18:00:00Z')

    client = SimpleNamespace(kernels=SimpleNamespace(kernels_api_client=SimpleNamespace(get_kernel=get_kernel)))
    monkeypatch.setitem(sys.modules, 'kagglesdk.kernels.types.kernels_api_service',
                        SimpleNamespace(ApiGetKernelRequest=SimpleNamespace))
    monkeypatch.setattr(watch, 'account_client', lambda *_a, **_k: nullcontext(client))
    monkeypatch.setattr(watch, 'verify_payload', lambda *_a: calls.append('private_input') or dict(is_private=True))
    monkeypatch.setattr(watch, 'one', backup)
    output = tmp_path/'watch'
    if error:
        with pytest.raises(ValueError, match=error):
            watch.observe_task('4class', item, handoff, output, bound)
        assert not (output/'exact_saved_run.json').exists()
        assert len(calls) == 1
        return
    first = watch.observe_task('4class', item, handoff, output, bound)
    second = watch.observe_task('4class', item, handoff, output, bound)
    assert first == second
    assert first['status'] == 'QUEUED' and first['resume_lineage_verified'] is False
    exact = watch.read(first['exact_saved_run']['path'])
    assert exact['resume_preparation'] == receipt
    assert exact['parent_kernel_attachment'] == dict(ref=ref, version=reported_parent_version)
    assert calls == [('get', 'yshahir', 'notebook7535f4c07b', 'v2'), 'private_input',
                     ('backup', 'yshahir', 2), ('backup', 'yshahir', 2)]
    with pytest.raises(ValueError, match='different exact version or resume'):
        watch.observe_task('4class', item, handoff, output, selected)
