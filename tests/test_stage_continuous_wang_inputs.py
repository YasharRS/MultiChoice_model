from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from tools import stage_continuous_wang_inputs as stage


class Missing(Exception):
    pass


@pytest.fixture
def publication(tmp_path, monkeypatch):
    path = tmp_path / 'W0_wang_fit_v50_input.bin'
    path.write_bytes(b'frozen')
    source = stage.bind(path)
    plan = dict(source=source, file=dict(remote_name=path.name, bytes=6, sha256=source['sha256']),
                account='hmohammadi03', profile='hmohammadi03', dataset='hmohammadi03/w0-wang-v50-hash')
    journal = tmp_path / '4class.json'
    calls = []
    api = SimpleNamespace()
    client = SimpleNamespace(datasets=SimpleNamespace(dataset_api_client=api))
    monkeypatch.setattr(stage, 'sdk_types', lambda: {'ApiDatasetNewFile': SimpleNamespace})
    monkeypatch.setattr(stage, 'account_client', lambda *_a, **_k: nullcontext(client))
    monkeypatch.setattr(stage, 'http_code', lambda error: 404 if isinstance(error, Missing) else None)
    monkeypatch.setattr(stage, 'request', lambda _types, _name, **kwargs: SimpleNamespace(**kwargs))
    monkeypatch.setattr(stage, 'absent_from_owner_list', lambda *_: True)
    monkeypatch.setattr(stage, 'upload_file', lambda _client, _path, file: calls.append(file['remote_name']) or 'test')
    return plan, journal, api, calls


def test_existing_private_checksum_verified_without_create(publication, monkeypatch):
    plan, journal, _, calls = publication
    monkeypatch.setattr(stage, 'verify_readback', lambda *args: dict(remote=dict(is_private=True, version=1)))
    report = stage.stage_one(plan, journal)
    assert report['status'] == 'verified_private_v1'
    assert report['notebook_submissions'] == 0
    assert calls == []


def test_private_create_persists_intent_before_exact_readback(publication, monkeypatch):
    plan, journal, api, calls = publication
    published = False

    def create(command):
        nonlocal published
        assert stage.read(journal)['creation_requested'] is True
        assert command.is_private is True and command.owner_slug == plan['account']
        calls.append(command.slug)
        published = True
        return SimpleNamespace(error='')

    def verify(*_):
        if not published:
            raise Missing()
        return dict(remote=dict(is_private=True, version=1), readback=plan['file'])

    api.create_dataset = create
    monkeypatch.setattr(stage, 'verify_readback', verify)
    report = stage.stage_one(plan, journal)
    assert report['status'] == 'verified_private_v1'
    assert report['readback'] == plan['file']
    assert calls == [plan['file']['remote_name'], 'w0-wang-v50-hash']


def test_ambiguous_create_is_never_repeated(publication, monkeypatch):
    plan, journal, api, calls = publication

    def create(command):
        calls.append(command.slug)
        raise TimeoutError('unknown create')

    def verify(*_):
        raise Missing()

    api.create_dataset = create
    monkeypatch.setattr(stage, 'verify_readback', verify)
    first = stage.stage_one(plan, journal)
    second = stage.stage_one(plan, journal)
    assert first['status'] == second['status'] == 'requires_reconciliation'
    assert second['creation_requested'] is True
    assert calls == [plan['file']['remote_name'], 'w0-wang-v50-hash']
