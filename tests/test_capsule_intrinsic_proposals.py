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
    from behavioral.pilot.common import sha
    stop=repo.parent/'work/iterative_human_fit/round/fixed_evidence_search_review.json'
    write(stop,dict(stop_further_proposals=True,evidence_manifest_sha256=sha(bank),allowed_existing_stages=['s1','s2']))
    with pytest.raises(ValueError,match='Scientific review stopped'):module.prepare('round','b1',bank,prior)
    assert not (stop.parent/'proposals_b1.json').exists()


def test_explicit_activation_controls_allow_new_evidence_but_never_change_with_circuit(tmp_path,monkeypatch):
    from behavioral.pilot.common import sha
    repo=tmp_path/'repo';repo.mkdir();monkeypatch.setattr(module,'ROOT',repo)
    bank=tmp_path/'bank.json';prior=tmp_path/'prior.json';spec=tmp_path/'controls.json'
    tasks=('3class','4class')
    write(bank,dict(sensory_family='frozen_gray_activation',status='prepared',human_data_included=False,test_training=False,
        tasks={task:dict(cases={'activation-linear_temporal':{}}) for task in tasks}))
    write(prior,dict(tasks={task:dict(original=dict(setting=dict(gain=32,contrast=2,window_ms=500))) for task in tasks}))
    controls={task:dict(evidence_case='activation-linear_temporal',gain=8.,contrast=1.,window_ms=1000.) for task in tasks}
    write(spec,dict(schema='fixed_wang_sensory_controls_v1',parameters_fitted=False,evidence_manifest_sha256=sha(bank),tasks=controls))
    with pytest.raises(ValueError,match='explicit, locked'):module.prepare('r','s0',bank,prior)
    result=read(module.prepare('r','a-s1',bank,prior,sensory_spec=spec,include_default=True))
    for task in tasks:
        assert all(all(c[key]==value for key,value in controls[task].items()) for c in result['candidates_by_task'][task])
        assert len({tuple(c['circuit'][p] for p in PARAMETER_ORDER) for c in result['candidates_by_task'][task]})==5
    value=read(spec);value['evidence_manifest_sha256']='changed';write(spec,value)
    with pytest.raises(ValueError,match='identity differs'):module.prepare('r','a-s2',bank,prior,sensory_spec=spec)
