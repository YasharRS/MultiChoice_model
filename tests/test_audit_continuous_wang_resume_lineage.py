from copy import deepcopy

import pytest

from tools import audit_continuous_wang_resume_lineage as audit


def checkpoint():
    return dict(schema=audit.loop.SCHEMA, task='4class', incarnation='input', specification='objective',
                waves=[dict(number=1, proposals=[{'w_plus': 1.7}], records=[{'J': 1.4}]),
                       dict(number=2, proposals=[{'w_plus': 1.8}], records=[])],
                R3=[{'proposed_at': 1, 'J': 1.41}], R10_attempts=[], final=None)


def test_recovered_checkpoint_can_resolve_only_the_prior_outstanding_wave():
    parent = checkpoint()
    child = deepcopy(parent)
    child['waves'][1]['records'] = [{'J': 1.2}]
    child['waves'].append(dict(number=3, proposals=[{'w_plus': 1.83}], records=[]))
    audit.checkpoint_prefix(parent, child)
    child['waves'][0]['records'][0]['J'] = 1.1
    with pytest.raises(ValueError, match='previous wave'):
        audit.checkpoint_prefix(parent, child)


def test_recovered_checkpoint_cannot_replace_a_paired_result():
    parent, child = checkpoint(), checkpoint()
    child['R3'][0]['J'] = 1.1
    with pytest.raises(ValueError, match='saved paired confirmation'):
        audit.checkpoint_prefix(parent, child)


def test_preservation_covers_partial_activity_and_all_evaluations_but_allows_new_progress():
    case = 'wang_fit/native/trials/same-repeat/partial-activity.npz'
    report = 'wang_fit/optimization/evaluations/original.json'
    previous = {'wang_fit/source_identity.json': dict(sha256='a'), case: dict(sha256='b'),
                report: dict(sha256='c'), 'wang_fit/progress.json': dict(sha256='d')}
    current = dict(previous)
    current['wang_fit/progress.json'] = dict(sha256='new')
    current['wang_fit/native/trials/same-repeat/complete.json'] = dict(sha256='new')
    assert audit.preserved_prefix(previous, current) == (3, 1)
    current.pop(case)
    with pytest.raises(ValueError, match='lost or rewrote a previously saved artifact'):
        audit.preserved_prefix(previous, current)
