"""Augmented visual TRAIN derivatives cannot cross source or noise identities."""
from types import SimpleNamespace
import pytest
from vision.noisy_train_cache import existing_noisy_lookup,digest,noise_spec


def fixture(tmp_path):
    entries=[]
    for cls in ('cow','dog'):
        folder=tmp_path/'4-class/4-class/train_noisy'/cls;folder.mkdir(parents=True)
        for noise in (0.,.68,.74,.8,.86,.92):
            name=f'{cls}1-000-000.png' if noise==0 else f'{cls}1-000-000-{noise:.2f}.jpg'
            path=folder/name;path.write_bytes(b'known-train-source')
            entries.append([path.relative_to(tmp_path).as_posix(),path.stat().st_size])
    audit=dict(source_ids=['cow/cow1-000-000','dog/dog1-000-000'],forbidden_source_ids=['cow/cow1-test'],
        existing_file_count=12,existing_files_digest=digest(sorted(entries)),noise_levels=[.68,.74,.8,.86,.92])
    return SimpleNamespace(data_subdir='4-class/4-class',classes=('cow','dog')),audit


def test_lookup_requires_complete_pinned_train_sources(tmp_path):
    spec,audit=fixture(tmp_path);lookup=existing_noisy_lookup(tmp_path,spec,audit)
    assert len(lookup)==12 and lookup['cow/cow1-000-000',.8].name.endswith('-0.80.jpg')
    path=tmp_path/'4-class/4-class/train_noisy/cow/cow1-test-0.68.jpg';path.write_bytes(b'test')
    with pytest.raises(ValueError,match='source leakage'):existing_noisy_lookup(tmp_path,spec,audit)


def test_duplicate_clean_alias_is_not_a_second_training_source(tmp_path):
    spec,audit=fixture(tmp_path)
    (tmp_path/'4-class/4-class/train_noisy/cow/cow1-000-000-0.00.jpg').write_bytes(b'duplicate')
    with pytest.raises(ValueError,match='Duplicate'):existing_noisy_lookup(tmp_path,spec,audit)


def test_noise_protocol_audit_fields_do_not_change_generation_settings():
    spec=noise_spec(.68,dict(mode='cumulative',seed=42,gray=127,jpeg_quality=95,seed_uses_absolute_path=False))
    assert spec.level==.68 and spec.mode=='cumulative' and spec.seed==42
