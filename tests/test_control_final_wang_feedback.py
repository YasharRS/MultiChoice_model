from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from tools import run_final_wang_candidates as launcher
from decision.synaptic_precision import SynapticCircuit
from tools.control_final_wang_feedback import CHOICE_GUARDS, OUTCOMES, native_repeat_scale, rank_for_R3
from tools.join_final_wang_R1_feedback import feedback_inputs
from tools.propose_final_wang_fit import save


def measurement(name, delta, **guards):
    score = dict(J=1 + delta, arms=dict(candidate={'objective': {'J': 1 + delta}},
                                       reference={'objective': {'J': 1.}}),
                 guard_deltas={**dict.fromkeys(CHOICE_GUARDS, 0.), **guards},
                 candidate_setting={'circuit': SynapticCircuit().to_dict()})
    return {'sha256': name}, score


def test_R3_preserves_marginal_R1_and_rejects_material_deterioration():
    scores = [measurement('improved', -.1), measurement('near', .01, max_response_bias=.01),
              measurement('worse', -.03, max_response_bias=.06)]
    picked = {item['score']['sha256']: item for item in rank_for_R3(scores,dict.fromkeys(OUTCOMES,.02))}
    assert picked['improved']['promote_to_R3']
    assert picked['near']['promote_to_R3']
    assert picked['near']['additional_repeat_ids'] == [1,2]
    assert not picked['worse']['promote_to_R3']


def test_reference_with_no_ties_does_not_define_tie_variance_for_other_circuits():
    guide = native_repeat_scale([dict(J=j, **dict.fromkeys(CHOICE_GUARDS,0.)) for j in (1.,1.01,1.02)])
    [out] = rank_for_R3([measurement('one_tie',-.01,tie_fraction=1/720)],guide)
    assert guide['tie_fraction'] == 0.
    assert out['promote_to_R3'] and out['status'] == 'unresolved_near_R1_boundary'


def test_missing_own_reference_variance_keeps_a_bounded_unresolved_shortlist():
    rows = rank_for_R3([measurement('a', -.02, accuracy_mae=.01),
                       measurement('b', -.01, accuracy_mae=.01), measurement('c', .03)],None)
    assert [r['promote_to_R3'] for r in rows] == [True, True, False]
    assert [r['status'] for r in rows] == ['unresolved_no_task_specific_repeat_guide',
                                          'unresolved_no_task_specific_repeat_guide',
                                          'no_R1_improvement_to_confirm']


def test_parallel_feedback_preserves_score_receipts_and_failed_bank(tmp_path):
    objective = save(tmp_path/'objective.json', {'observer': 'frozen'})
    score = save(tmp_path/'score.json', {'J': .9})
    bank = save(tmp_path/'failed_bank.json', {'status': 'verified_terminal_technical_failure'})
    history = {'objective_registration': objective}
    a = save(tmp_path/'feedback_a.json', dict(task='3class', objective=objective, archive_replay=False,
             status='R1_feedback_reviewed', newly_received_real_costs=[score], unusable_results=[]))
    b = save(tmp_path/'feedback_b.json', dict(task='3class', objective=objective, archive_replay=False,
             status='R1_feedback_reviewed', newly_received_real_costs=[], unusable_results=[{'bank': bank}]))
    rows = [(tmp_path/name, dict(task='3class', status='feedback_preserved', feedback=ref))
            for name, ref in (('status_a.json', a), ('status_b.json', b))]
    receipts, options, unresolved = feedback_inputs(history, '3class', rows)
    assert receipts == [a, b]
    assert options == ['--score', score['path'], '--bank', bank['path']]
    assert not unresolved


def test_busy_account_does_not_interrupt_another_shard(monkeypatch, capsys):
    @contextmanager
    def state_lock(path):
        if path.name.endswith('_busy'):
            raise RuntimeError('Another process is using this deployment state')
        yield

    completed = []

    def controller(shard):
        completed.append(shard.job['account'])
        return SimpleNamespace(record={'status': 'native_artifacts_preserved', 'terminal': {}, 'inventory': {}})

    monkeypatch.setattr(launcher, 'state_lock', state_lock)
    monkeypatch.setattr(launcher, 'CandidateController', controller)
    monkeypatch.setattr(launcher, 'checked', lambda receipt: receipt)
    monkeypatch.setattr(launcher, 'forecast_storage', lambda shards: {'enough': True})
    shards = [SimpleNamespace(job={'account': account, 'kernel_slug': f'{account}/native'})
              for account in ('busy', 'free')]
    assert launcher.run(shards) is False
    assert completed == ['free']
    assert 'account_dispatch_unavailable' in capsys.readouterr().out


def test_status_429_defers_only_the_exact_status_call(monkeypatch):
    at = datetime.now(timezone.utc)
    error = dict(action='status', http=429, at=at.isoformat(), retry_after_seconds=90)
    controller = launcher.CandidateController.__new__(launcher.CandidateController)
    controller.shard = SimpleNamespace(saved=lambda: {'last_error': error})
    controller.record = {'status': 'official_private_v1_verified'}
    controller.stamp = lambda status, **fields: controller.record.update(status=status, **fields)
    calls = []
    monkeypatch.setattr(launcher.ExactController, 'action', lambda self, action: calls.append(action) or 0)
    assert controller.action('status') == 75
    assert controller.record['status_retry_after_at'] == (at+timedelta(seconds=90)).isoformat()
    assert not calls
    assert controller.action('download') == 0
    error['at'] = (at-timedelta(seconds=120)).isoformat()
    assert controller.action('status') == 0
    assert controller.record['status_retry_after_at'] is None
    assert calls == ['download', 'status']


def test_monitor_only_uses_audited_version_without_submission(monkeypatch):
    actions = []
    controller = SimpleNamespace(
        record={'submission_intent': True, 'official_server_audit': {'sha256': 'existing'}},
        exact_saved=lambda: actions.append('identity'),
        audit=lambda: actions.append('audit'),
        monitor=lambda lock: actions.append('monitor') or True,
    )

    @contextmanager
    def state_lock(path):
        assert path.name == 'final_wang_account_private_gpu'
        yield

    monkeypatch.setattr(launcher, 'state_lock', state_lock)
    monkeypatch.setattr(launcher, 'CandidateController', lambda shard: controller)
    shard = SimpleNamespace(job={'account': 'private_gpu'}, saved=lambda: {'version_number': 1})
    assert launcher.monitor_existing(shard) is True
    assert actions == ['identity', 'audit', 'monitor']


def test_paired_rejection_prevents_repeating_the_same_circuit():
    entry = measurement('R1', -.1)
    physical = entry[1]['candidate_setting']['circuit']
    review = {'sha256': 'R3'}
    [record] = rank_for_R3([entry],dict.fromkeys(OUTCOMES,.02),verified_rejections=[(physical,review)])
    assert record['status'] == 'paired_R3_ineligible'
    assert record['archived_R3_review'] == review
    assert not record['promote_to_R3']
