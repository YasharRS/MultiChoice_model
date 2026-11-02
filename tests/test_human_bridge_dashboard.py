import json
from pathlib import Path
from tools.watch_research import human_spike_bridge_progress


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value),encoding='utf-8')


def test_cpu_completion_never_claims_wang_or_accepted_human_fit(tmp_path):
    base=tmp_path/'work/pooled_human_fit_20261101/heads'
    save(base/'3class/result.json',dict(status='TRAIN_heads_locked',contexts=[{}]*10,
        source_contexts_qualified=2,ready_for_native_preparation=False))
    rows=human_spike_bridge_progress(dict(human_spike_bridge=dict(fit_folder=str(base))),tmp_path/'work')
    assert len(rows)==1 and rows[0]['fit_complete']
    assert rows[0]['new_neural_paths']==0 and not rows[0]['human_fit_accepted']
    assert not rows[0]['process_liveness_verified'] and not rows[0]['native_preparation_qualified']


def test_refinement_progress_overrides_old_completed_proxy(tmp_path):
    base=tmp_path/'work/pooled_human_fit_20261101'
    save(base/'ridge/3class/result.json',dict(status='TRAIN_heads_locked',contexts=[{}]*10))
    save(base/'likelihood/3class/progress.json',dict(context='source_1',inner_fold=2,alpha=.01,
        phase_detail='bounded_likelihood_fit'))
    rows=human_spike_bridge_progress(dict(human_spike_bridge=dict(fit_folder=str(base/'ridge'),
        likelihood_folder=str(base/'likelihood'))),tmp_path/'work')
    assert len(rows)==1 and not rows[0]['fit_complete']
    assert rows[0]['phase']=='bounded_likelihood_fit' and rows[0]['alpha']==.01


def test_outside_workspace_and_invalid_json_are_not_displayed(tmp_path):
    root=tmp_path/'outside'
    save(root/'3class/result.json',dict(status='TRAIN_heads_locked',contexts=[{}]*10))
    assert human_spike_bridge_progress(dict(human_spike_bridge=dict(fit_folder=str(root))),tmp_path/'work')==[]


def test_independent_review_distinguishes_native_qualification_from_human_fit(tmp_path):
    import hashlib
    base=tmp_path/'work/pooled_human_fit_20261101';fit=base/'likelihood'
    save(fit/'outer_ledger.json',dict(status='incomplete_or_invalid'))
    save(fit/'3class/result.json',dict(status='TRAIN_likelihood_heads_locked',contexts=[{}]*10))
    save(fit/'4class/result.json',dict(status='incomplete_or_invalid',contexts=[{}]*10))
    tasks={}
    for task,valid,gates in [('3class',10,3),('4class',8,0)]:
        tasks[task]=dict(ready_for_native_preparation=task=='3class',contexts=[
            dict(status='verified' if i<valid else 'invalid',grouping='source' if i<5 else 'subject',ownTRAIN_gate_qualified=i<gates)
            for i in range(10)])
    review=base/'review/TRAIN_verification.json'
    save(review,dict(status='verified',tasks=tasks,fitted_ledger=dict(path=str(fit/'outer_ledger.json'),
        sha256=hashlib.sha256((fit/'outer_ledger.json').read_bytes()).hexdigest())))
    spec=dict(path=str(review),sha256=hashlib.sha256(review.read_bytes()).hexdigest())
    config=dict(human_spike_bridge=dict(fit_folder=str(fit),likelihood_folder=str(fit),likelihood_TRAIN_review=spec))
    rows=human_spike_bridge_progress(config,tmp_path/'work')
    assert len(rows)==2 and all(r['independent_TRAIN_review_verified'] for r in rows)
    assert rows[0]['native_preparation_qualified'] and not rows[1]['native_preparation_qualified']
    assert rows[1]['status']=='reviewed_with_invalid_contexts'
    assert all(not r['human_fit_accepted'] and r['new_neural_paths']==0 for r in rows)


def test_terminal_progress_can_have_no_active_inner_fold():
    from tools.watch_research import local_label
    label=local_label(dict(phase='Independently reviewed TRAIN heads',fold=None,inner_fold=None,
        fit_complete=True,independent_review_verified=True))
    assert 'inner fold' not in label and 'independent review verified' in label


def test_verified_R1_and_passing_means_do_not_turn_failed_choices_into_accepted_fit(tmp_path):
    import hashlib
    from tools.watch_research import human_bridge_native_progress
    base=tmp_path/'work/pooled_human_fit_20261101'
    report=base/'comparison/report.json';save(report,dict(status='complete'))
    digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    path=base/'review/seal.json'
    save(path,dict(schema='sealed_human_TRAIN_bridge_native_human_comparison_v1',status='verified_not_accepted_human_fit',
        comparison=dict(path=str(report),sha256=digest(report)),human_fit_accepted=False,goal_complete=False,
        primary_source_ratios=dict(choice_jsd=6.75),actual_native_image_paths=2160,final_R10_confirmation=False))
    config=dict(human_spike_bridge=dict(native_human_review=dict(path=str(path),sha256=digest(path))))
    rows=human_bridge_native_progress(config,tmp_path/'work')
    assert len(rows)==1 and rows[0]['status']=='reviewed_not_accepted'
    assert rows[0]['new_neural_paths']==2160 and rows[0]['calibrations_complete']==28
    assert not rows[0]['human_fit_accepted'] and not rows[0]['goal_complete']
    assert '6.75x' in rows[0]['phase'] and not rows[0]['final_R10_confirmation']
    report.write_text('{}')
    assert human_bridge_native_progress(config,tmp_path/'work')==[]


def test_native_choice_surrogate_qualification_is_not_actual_native_fit(tmp_path):
    import hashlib
    from tools.watch_research import native_choice_link_progress
    base=tmp_path/'work/pooled_human_fit_20261101'
    digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    config={}
    for scope in ('source','subject'):
        result=base/scope/'result.json';save(result,dict(status='complete'))
        path=base/scope/'review.json';proof=dict(status='verified',fitted_result=dict(path=str(result),sha256=digest(result)))
        proof[scope+'_gates']=5
        if scope=='subject':proof['ready_for_registered_native_preparation']=True
        save(path,proof);config[scope+'_review']=dict(path=str(path),sha256=digest(path))
    section=dict(human_spike_bridge=dict(native_choice_link=config))
    rows=native_choice_link_progress(section,tmp_path/'work')
    assert len(rows)==1 and rows[0]['native_preparation_qualified']
    assert rows[0]['new_neural_paths']==0 and not rows[0]['human_fit_accepted'] and not rows[0]['actual_native_benefit_verified']
    result.write_text('{}')
    assert native_choice_link_progress(section,tmp_path/'work')==[]
