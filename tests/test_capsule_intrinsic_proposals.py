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
    value['evidence_manifest_sha256']=sha(bank);write(spec,value)
    review=repo.parent/'work/iterative_human_fit/r'/('fixed_evidence_review_'+sha(bank)[:12]+'.json')
    write(review,dict(stop_further_proposals=True,evidence_manifest_sha256=sha(bank),allowed_existing_stages=['a-s1'],reason='assess causal readout timing first'))
    with pytest.raises(ValueError,match='causal readout timing'):module.prepare('r','a-b1',bank,prior,sensory_spec=spec)


def test_profiled_acquisition_is_bound_to_native_paths_and_immutable_cv(tmp_path,monkeypatch):
    from behavioral.pilot.common import sha
    from behavioral.research.gated_readout import GATE_FRACTIONS
    from decision.extended import ExtendedCircuit
    repo=tmp_path/'repo';repo.mkdir();monkeypatch.setattr(module,'ROOT',repo)
    root=repo.parent/'work/iterative_human_fit/r';bank=tmp_path/'bank.json';prior=tmp_path/'prior.json'
    tasks=('3class','4class');sensory=dict(evidence_case='robust-linear_temporal',gain=8,contrast=1,window_ms=1000)
    write(bank,dict(status='prepared',human_data_included=False,test_training=False,tasks={t:dict(cases={sensory['evidence_case']:{}}) for t in tasks}))
    write(prior,dict(tasks={t:dict(original=dict(setting=sensory)) for t in tasks}))
    proof=repo.parent/'work/kaggle_parallel_vision/r-s1/verified/comparison.json';write(proof,dict(status='verified'))
    derived=tmp_path/'gated.json';write(derived,dict(native_source_proof_sha256=sha(proof)))
    profile=dict(schema='profiled_wang_search_history_v1',round_id='r',stages=['s1'],evidence_manifest_sha256=sha(bank),gate_fractions=list(GATE_FRACTIONS),tasks={})
    profiled_reports=[]
    for task in tasks:
        fitted=root/'cpu'/task/'s1/result.json';write(fitted,dict(status='complete',bank_sha256=sha(proof)))
        coarse=fitted.parent/'coarse/comparison.json';write(coarse,dict(binding=dict(bank_sha256=sha(proof)),cases=[dict(setting=sensory)]))
        report=tmp_path/(task+'-profiled.json');write(report,dict(cases=[dict(setting=sensory)]));profiled_reports.append(report)
        entry={}
        for key,path in (('report',report),('coarse',coarse),('fit',fitted),('native_proof',proof),('gated_proof',derived)):
            entry[key]=str(path);entry[key+'_sha256']=sha(path)
        profile['tasks'][task]={'s1':entry}
    path=tmp_path/'profile.json';write(path,profile)
    seen=[]
    def acquire(reports,*args):
        seen.extend(reports)
        return dict(history=[dict(id=f'sobol-{i:02d}') for i in range(8)],candidates=[dict(id='bayes-00',circuit=ExtendedCircuit().to_dict())])
    monkeypatch.setattr(module,'propose',acquire)
    result=read(module.prepare('r','b1',bank,prior,count=1,history=['s1'],profiled_history=path))
    assert seen==profiled_reports and result['profiled_readout_history']['acquisition_only']
    write(profiled_reports[0],dict(changed=True))
    with pytest.raises(ValueError,match='source changed'):module.prepare('r','b2',bank,prior,count=1,history=['s1'],profiled_history=path)
