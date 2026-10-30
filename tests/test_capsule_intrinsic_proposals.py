"""This experiment varies real Wang dynamics, with the visual connector fixed."""
import numpy as np
import pytest
from behavioral.pilot.common import read,write
from tools import propose_capsule_intrinsic as module
from behavioral.research.extended_plan import PARAMETER_ORDER,BOUNDS


def test_eight_predeclared_six_dimensional_points_keep_all_sensory_inputs_fixed(tmp_path,monkeypatch):
    repo=tmp_path/'repo';repo.mkdir();monkeypatch.setattr(module,'ROOT',repo)
    bank=tmp_path/'bank.json';prior=tmp_path/'prior.json'
    write(bank,dict(status='prepared',human_data_included=False,test_training=False,tasks={task:dict(cases={'robust-linear_temporal':{}}) for task in ('3class','4class')}))
    settings={'3class':dict(gain=32,contrast=2,window_ms=1000),'4class':dict(gain=32,contrast=1,window_ms=500)}
    write(prior,dict(tasks={task:dict(original=dict(setting=value)) for task,value in settings.items()}))
    first=read(module.prepare('round','s1',bank,prior,start=0,count=4,include_default=True))
    second=read(module.prepare('round','s2',bank,prior,start=4,count=4))
    for task in settings:
        a=first['candidates_by_task'][task];b=second['candidates_by_task'][task]
        assert a[0]['id']=='original-circuit'
        points=a[1:]+b;assert [p['id'] for p in points]==[f'sobol-{i:02d}' for i in range(8)]
        values=np.array([[p['circuit'][key] for key in PARAMETER_ORDER] for p in points])
        assert np.all(np.ptp(values,axis=0)>0) and np.all(values>=BOUNDS[:,0]) and np.all(values<=BOUNDS[:,1])
        for p in a+b:
            assert p['evidence_case']=='robust-linear_temporal'
            assert all(p[key]==value for key,value in settings[task].items())
    with pytest.raises(FileExistsError):module.prepare('round','s1',bank,prior)
    assert not first['sensory_parameters_fitted'] and first['full_native_validation_required']
