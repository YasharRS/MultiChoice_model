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
