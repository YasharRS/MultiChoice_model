import hashlib
import json
from tools.wang_bo_dashboard import _time_scale_preparation_progress


def test_CPU_preparation_is_not_displayed_as_an_active_GPU_or_human_fit(tmp_path):
    path=tmp_path/'review.json'
    path.write_text(json.dumps(dict(status='verified_saved_CPU_arrays_CUDA_pending',
        checked=[dict(id=str(i)) for i in range(8)],CUDA_parity_verified=False)),encoding='utf-8')
    config=dict(CPU_review=dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    row=_time_scale_preparation_progress(config)[0]
    assert row['new_native_paths']==0
    assert not row['fit_complete'] and not row['process_liveness_verified']
    assert not row['full_human_fit_acceptance_met']
    assert 'not submitted' in row['phase'] and 'best unchanged' in row['phase']
    assert _time_scale_preparation_progress(dict(config,status='native_jobs_submitted'))==[]
    path.write_text('{}',encoding='utf-8')
    assert _time_scale_preparation_progress(config)==[]
