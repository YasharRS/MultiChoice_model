"""Readout nuisance views must not exclude genuine Wang parameter candidates."""
from behavioral.research.screen_bank import nominate_physical


def case(identity,loss,physical=None):
    setting=dict(id=identity,gain=8.,contrast=1.,window_ms=1000.)
    if physical is not None:setting['physical_candidate_id']=physical
    return dict(setting=setting,threshold_hz=25.,confidence='parametric',aggregate=dict(total=loss))


def test_two_reference_readouts_cannot_fill_both_intrinsic_refinement_slots():
    rows=[case('reference-gate050',.20,'reference'),case('reference-gate075',.21,'reference'),
          case('new-circuit-gate025',.22,'new-circuit'),case('new-circuit-gate050',.23,'new-circuit')]
    selected=nominate_physical(rows)
    assert [r['setting']['id'] for r in selected]==['reference-gate050','new-circuit-gate025']
    assert len({r['setting']['physical_candidate_id'] for r in selected})==2


def test_legacy_physical_candidates_remain_distinct_and_failed_fits_have_no_score():
    rows=[case('first',.2),case('second',.3),dict(setting=dict(id='failed'),status='incomplete_or_invalid')]
    assert [r['setting']['id'] for r in nominate_physical(rows)]==['first','second']
    assert [r['setting']['id'] for r in nominate_physical(rows,count=1)]==['first']
