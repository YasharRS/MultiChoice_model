from collections import Counter
import pytest
from tests.test_repeated_wang_plan import Capsule
from behavioral.research.intrinsic_control_grid import make_plan,candidates,STAGE
from behavioral.pilot.gpu import validate_plan
from tools.collect_robust_wang import reconstruct_plan
from tools.review_intrinsic_control_grid import shortlist


@pytest.mark.parametrize('k',[3,4])
def test_joint_compensations_keep_full_native_controls_and_never_become_image_trials(k):
    capsule=Capsule(k);task=f'{k}class';values=candidates(task,'locked');plan=make_plan(capsule,task,values)
    validate_plan(plan)
    assert plan['stage']==STAGE and len(plan['batches'])==24 and plan['coverage']['native_control_paths']==480
    assert plan['coverage']['image_trials']==0 and not plan['full_human_fit_acceptance_met']
    assert all('control' in row and 'split' not in row for b in plan['batches'] for row in b['items'])
    assert Counter(b['setting']['id'] for b in plan['batches'])=={v['id']:2 for v in values}
    assert reconstruct_plan(dict(native_plan=plan,tasks=[task]),capsule)==plan
    assert {c['circuit']['tau_nmda_ms'] for c in values}=={75. if k==3 else 150.}
    assert all(len({v['circuit'][key] for v in values})>1 for key in ('w_plus','inhibition_scale','background_scale','selective_recurrence_scale','excitatory_tau_ms'))


def test_constraint_nomination_is_not_an_invented_human_fit_score():
    rows=[dict(id='near',eligible_gates=[.5],distance_from_original=.1,unit_point=[.1,0.]),
          dict(id='close',eligible_gates=[.5],distance_from_original=.2,unit_point=[.2,0.]),
          dict(id='diverse',eligible_gates=[.75],distance_from_original=.5,unit_point=[.1,.5]),
          dict(id='failed',eligible_gates=[],distance_from_original=0.,unit_point=[0.,0.])]
    assert [r['id'] for r in shortlist(rows)]==['near','diverse']
    assert shortlist([rows[-1]])==[]
