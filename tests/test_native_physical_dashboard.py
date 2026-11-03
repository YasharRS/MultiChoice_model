import hashlib
import json
from tools.wang_bo_dashboard import _physical_critic_progress


def test_native_helper_transfer_failure_never_appears_as_a_human_fit(tmp_path):
    proof=tmp_path/'TRAIN_verification.json'
    proof.write_text(json.dumps(dict(status='verified',tasks={
        '3class':dict(unique_fits_replayed=207,held_head_transfer=[dict(passed=False)]),
        '4class':dict(unique_fits_replayed=204,held_head_transfer=[])})))
    config=dict(TRAIN_review=dict(path=str(proof),sha256=hashlib.sha256(proof.read_bytes()).hexdigest()))
    rows=_physical_critic_progress(config)
    assert rows[0]['status']=='native_emulator_verified_head_transfer_failed'
    assert rows[1]['status']=='native_emulator_verified_reference_only'
    assert all(not r['full_human_fit_acceptance_met'] and not r['process_liveness_verified']
               and r['calibrations_complete']==0 and r['new_native_paths']==0 for r in rows)
    proof.write_text('{}')
    assert not any(r['independent_review_verified'] for r in _physical_critic_progress(config))
