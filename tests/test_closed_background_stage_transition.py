import hashlib
import json
from tools import wang_bo_dashboard as dashboard


def test_closed_background_job_stays_rejected_when_new_TRAIN_stage_starts(tmp_path, monkeypatch):
    ref='account/finished-background-v1'
    seal=tmp_path/'review.json'
    seal.write_text(json.dumps(dict(status='scientific_negative_independently_verified',
        actual_CPU_CUDA_old_anchor_concurrent_native_checks_passed_both_tasks=True,
        all_published_payloads_rehashed={'inventories':[{'ref':ref}]})))
    state=dict(status='evidence_deficits_verified_stage3_active',
        current_background_variance_review=dict(path=str(seal),sha256=hashlib.sha256(seal.read_bytes()).hexdigest()))
    monkeypatch.setattr(dashboard,'current',lambda root:state)
    def row(kernel,status='COMPLETE'):
        return dict(account='account',status=status,version=1,
                    job_spec=dict(current_background_variance_v29=True,kernel_slug=kernel,run_id='older'))
    result=dashboard.attach(dict(rows=[row(ref)]),tmp_path,lambda files:{})
    assert 'block rejected' in result['context']['research_stage']['name']
    assert 'control rejected' in result['rows'][0]['stage_line']
    assert result['context']['research_stage']['human_goal_complete'] is False
    future=dashboard.attach(dict(rows=[row('account/new-unreviewed-job')]),tmp_path,lambda files:{})
    assert 'stage_line' not in future['rows'][0]
    assert 'fit pending' in future['context']['research_stage']['name']


def test_unbound_result_cannot_mark_a_new_run_rejected(tmp_path,monkeypatch):
    seal=tmp_path/'unbound.json'
    seal.write_text(json.dumps(dict(status='scientific_negative_independently_verified',
        actual_CPU_CUDA_old_anchor_concurrent_native_checks_passed_both_tasks=True,
        all_published_payloads_rehashed={'inventories':[{'ref':'account/job'}]})))
    monkeypatch.setattr(dashboard,'current',lambda root:dict(status='evidence_deficits_verified_stage3_active',
        current_background_variance_review=dict(path=str(seal),sha256='not-the-hash')))
    row=dict(account='account',status='COMPLETE',version=1,
             job_spec=dict(current_background_variance_v29=True,kernel_slug='account/job',run_id='new'))
    result=dashboard.attach(dict(rows=[row]),tmp_path,lambda files:{})
    assert 'stage_line' not in result['rows'][0]


def test_verified_emulator_is_not_displayed_as_running_Wang_or_human_fit(tmp_path,monkeypatch):
    path=tmp_path/'native_critic.json'
    path.write_text(json.dumps(dict(status='verified_native_emulator_not_human_fit')))
    state=dict(current_native_critic_review=dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()),
               active_jobs=[],active_fitting_processes=[])
    monkeypatch.setattr(dashboard,'current',lambda root:state)
    value=dashboard.attach(dict(rows=[]),tmp_path,lambda files:{})
    assert 'await native preflight' in value['context']['research_stage']['name']
    assert value['context']['research_stage']['human_goal_complete'] is False
    state['active_jobs']=['a_real_new_job']
    other=dashboard.attach(dict(rows=[]),tmp_path,lambda files:{})
    assert 'await native preflight' not in other['context']['research_stage']['name']
