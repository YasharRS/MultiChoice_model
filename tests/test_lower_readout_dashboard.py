import hashlib
import json
from tools.watch_research import lower_readout_progress


def test_offline_dashboard_requires_bound_review_and_never_claims_live_gpu_or_accepted_fit(tmp_path):
    workspace = tmp_path/'work'; base = workspace/'pooled_human_fit_20261101'
    fit = base/'fit'; task = fit/'3class'; task.mkdir(parents=True)
    (task/'result.json').write_text(json.dumps(dict(status='own_TRAIN_selection_locked', contexts=[{}]*10)))
    config = tmp_path/'registration.json'
    config.write_text(json.dumps(dict(fit_output=str(fit), comparison_output=str(base/'review'))))
    section = dict(lower_readout_followup=dict(path=str(config), sha256=hashlib.sha256(config.read_bytes()).hexdigest()))
    row = lower_readout_progress(section, workspace)[0]
    assert row['fit_complete'] and row['new_neural_paths'] == 0
    assert not row['held_outcomes_evaluated'] and not row['process_liveness_verified'] and not row['human_fit_accepted']
    review = base/'review/comparison.json'; review.parent.mkdir()
    review.write_text(json.dumps(dict(schema='lower_causal_readout_human_R1_comparison_v1',
        binding=dict(ledger_sha256='wrong'), independent_selection_review=dict(status='verified'))))
    assert not lower_readout_progress(section, workspace)[0]['held_outcomes_evaluated']
    ledger = fit/'outer_ledger.json'; ledger.write_text('{}')
    review.write_text(json.dumps(dict(schema='lower_causal_readout_human_R1_comparison_v1',
        binding=dict(ledger_sha256=hashlib.sha256(ledger.read_bytes()).hexdigest()),
        independent_selection_review=dict(status='verified'), retained_local_fit_seconds=dict({'3class': 79.}))))
    row = lower_readout_progress(section, workspace)[0]
    assert row['held_outcomes_evaluated'] and row['remaining_seconds'] == 79.
    assert not row['human_fit_accepted'] and not row['process_liveness_verified']
