import pytest
from tools.visual_memory_slot import reserve


def test_heavy_visual_work_is_serialized_and_stale_lock_files_do_not_reserve_memory(tmp_path):
    with reserve(tmp_path,timeout=1):
        with pytest.raises(TimeoutError):
            with reserve(tmp_path,timeout=.01):
                pytest.fail('A second multi-GB visual worker entered')
    with reserve(tmp_path,timeout=.01):
        pass


def test_worker_failure_releases_memory_slot_without_repeating_the_body(tmp_path):
    calls=[]
    with pytest.raises(RuntimeError,match='scientific failure'):
        with reserve(tmp_path,timeout=1):
            calls.append(1)
            raise RuntimeError('scientific failure')
    with reserve(tmp_path,timeout=.01):
        calls.append(2)
    assert calls==[1,2]
