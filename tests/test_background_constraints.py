from copy import deepcopy
import pytest
from tools.background_constraints import restrict_views


def test_background_filter_preserves_original_and_excludes_failed_or_changed_physics():
    p=dict(id='h40-m0-d50',rule='sustained_same_winner',threshold_hz=40.,margin_hz=0.,dwell_ms=50.,gate_fraction=0.)
    original=dict(setting={'id':'reference'},readout_id='legacy',rule='legacy_threshold_gate',threshold_hz=30.,margin_hz=None,dwell_ms=0.,gate_fraction=.75)
    good=dict(setting={'id':'candidate'},readout_id=p['id'],**{k:v for k,v in p.items() if k!='id'})
    failed={**good,'readout_id':'h30-m0-d50','threshold_hz':30.}
    other_physics={**good,'setting':{'id':'different'}}
    views=[original,good,failed,other_physics]
    constraint=dict(reference_view=original,controlled_setting={'id':'candidate'},allowed_policies=[p])
    controls=[dict(index=i,controls_eligible=True) for i in range(4)]
    assert restrict_views(views,controls,constraint)==[0,1]
    bad=deepcopy(controls);bad[1]['controls_eligible']=False
    assert restrict_views(views,bad,constraint)==[0]
    bad[0]['controls_eligible']=False
    with pytest.raises(ValueError,match='original comparator'):restrict_views(views,bad,constraint)
    altered={**good,'dwell_ms':0.}
    assert restrict_views([original,altered],controls[:2],constraint)==[0]
