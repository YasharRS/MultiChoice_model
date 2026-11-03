from pathlib import Path
import json
from datetime import datetime,timezone
from rich.console import Console
from behavioral.pilot.common import read
from tools.watch_research import enrich
from tools.research_dashboard import attach_context,build_dashboard

ROOT=Path(__file__).resolve().parents[1]
RUN='20261031t201300z-wang-bo-init-20261103t005211z'

def test_current_parameters_and_previous_incumbents_are_not_new_fit_results():
    m=read(ROOT/'dist/kaggle_parallel_vision'/RUN/'jobs_manifest.json');work=ROOT.parent/'work/kaggle_parallel_vision'/RUN;state=read(work/'deployment.json');now=datetime.now(timezone.utc);rows=[]
    for j in m['jobs']:
        entry=dict(round_id=m['round_id'],job=j,saved=state['jobs'][j['job']],state_path=work/'deployment.json',stamp=state['jobs'][j['job']]['submitted_at'])
        row=dict(job=j['job'],account=j['account'],version=1,status=entry['saved']['status'],lines=[],url=entry['saved'].get('url',''))
        r=enrich(row,entry,now);assert 'parameter points' in r['role'] and 'human-fit score pending' in r['role'];rows.append(r)
    v=attach_context(dict(round_id=m['round_id'],related_rounds=[m['round_id']],rows=rows,local=[],updated_at=now,active_goal_stage='Goal29 initialization'),ROOT)
    assert v['context']['fit_report_kind']=='previous_reviewed_incumbents' and v['context']['Wang_added_value_established'] is False
    console=Console(record=True,width=180,height=55);console.print(build_dashboard(v,width=180,height=55,now=now,overview=True))
    text=console.export_text();assert 'yasharrs' in text and 'ibrainbytes' in text


def test_saved_observer_verification_is_not_live_process_or_human_acceptance(tmp_path):
    from tools.wang_bo_dashboard import observer_progress
    research=tmp_path/'research';research.mkdir();folder=tmp_path/'fits';folder.mkdir()
    task=folder/'3class';task.mkdir()
    (task/'TRAIN_task.json').write_text(json.dumps(dict(status='TRAIN_attempts_terminal',contexts=[dict(models={'reference':{'status':'TRAIN_calibration_locked'}})])))
    review=tmp_path/'review.json';review.write_text(json.dumps(dict(status='verified',observer_ledger={'path':str((folder/'outer_ledger.json').resolve())},checked=[{'task':'3class'}])))
    state=dict(ownTRAIN_observer_stage=dict(folder=str(folder),TRAIN_review={'path':str(review)},arms_per_context=1))
    (research/'GOAL_EXECUTION_20261103_v29.json').write_text(json.dumps(state))
    rows=observer_progress(tmp_path);r=rows[0]
    assert r['status']=='TRAIN_verified_not_held_evaluated' and r['process_liveness_verified'] is False
    assert r['full_human_fit_acceptance_met'] is False and r['outer_folds_complete']==1
    assert rows[1]['independent_review_verified'] is False


def test_adaptive_settings_keep_context_ownership_and_do_not_claim_a_new_fit(tmp_path):
    from tools.watch_research import current_wang_bo
    run='20261031t201300z-wang-gp-f1-20261103t022656z'
    m=read(ROOT/'dist/kaggle_parallel_vision'/run/'jobs_manifest.json')
    for j in m['jobs']:
        assert current_wang_bo(j) and not j['current_Wang_BO_initial_v29']
        row=dict(job=j['job'],account=j['account'],version=1,status='RUNNING',lines=[])
        entry=dict(round_id=m['round_id'],job=j,saved={},state_path=tmp_path/'deployment.json')
        enriched=enrich(row,entry,datetime.now(timezone.utc))
        assert 'physical settings' in enriched['role'] and 'context ownership' in enriched['role']
        assert 'acceptance pending' in enriched['role'] and enriched['gpu'] is None
