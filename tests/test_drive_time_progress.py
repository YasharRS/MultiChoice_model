from tools.run_drive_time_bridge import progress_record
import pytest


def test_attempt_and_worker_clocks_coexist_without_keyword_collision():
    original=dict(elapsed_seconds=2.,loss=1.,evaluations=3)
    record=progress_record('3class',123,10.,0,original)
    assert record['elapsed_seconds']==10. and record['attempt_elapsed_seconds']==2.
    assert original['elapsed_seconds']==2. and record['evaluations']==3


def test_details_cannot_overwrite_actual_worker_identity():
    with pytest.raises(ValueError):progress_record('3class',123,10.,0,dict(pid=456))
