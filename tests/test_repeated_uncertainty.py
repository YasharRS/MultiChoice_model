"""Conditional intervals use real-path clusters, fixed fits and saved CV scores."""
from copy import deepcopy
import numpy as np
import pytest
from behavioral.pilot.common import read,write,sha
from behavioral.pilot.observation import make_target,make_native
from behavioral.research.fast_observation import score
from behavioral.research.native_resampling import NativeResamplingLayout
from tools import summarize_repeated_uncertainty as uncertainty


def synthetic_model():
    # Computational fixture only: these rows never count as research trials.
    human=[];native=[];sources={};subjects={str(i):i%5 for i in range(10)}
    for label in range(3):
        for image in range(10):
            source=f'{label}/{image}';sources[source]=image%5
            for ni,noise in enumerate((.68,.74,.8,.86,.92)):
                for repeat in range(10):
                    slot=(label*7+image*3+ni+repeat)%20;batch=len(native)
                    choice=(label+(slot%3==0))%3
                    native.append(dict(source_id=source,label=label,noise_level=noise,
                        phase='full_repeated_evaluation',candidate='fixed',setting=dict(id='fixed'),
                        threshold_hz=25.,readout_gate_fraction=.75,repeat=repeat,slot=slot,
                        expected_slot=slot,batch=batch,native_seed=20261031,
                        physical_native_path=dict(ref='fixture/exact-v1',version=1,batch=batch,slot=slot,seed=20261031),
                        choice=choice,tie=False,timeout=False,L_s=.3+.02*slot,gap_hz=5+.5*slot))
                    choice=(label+(repeat%4==0))%3;dt=.5+.025*repeat+.01*image
                    human.append(dict(subject_id=str(repeat),source_id=source,true_label_vision=label,
                        noise_level=noise,choice_vision=choice,correct=choice==label,
                        decision_time_s=dt,reaction_time_s=dt+.2,confidence_0_100=50+repeat))
    maps=dict(source=sources,subject=subjects);records={};losses=[]
    calibration=dict(status='converged',theta=[0.,.2,-1.,.2,0.,1.,.5],confidence=dict(kind='parametric'))
    for kind,mapping in maps.items():
        field='source_id' if kind=='source' else 'subject_id'
        for fold in range(5):
            train=[r for r in human if mapping[r[field]]!=fold]
            target=make_target([r for r in human if mapping[r[field]]==fold],3,make_target(train,3).norms)
            n=make_native([r for r in native if kind!='source' or mapping[r['source_id']]==fold],3)
            loss=score(target,n,calibration);losses.append(loss)
            records[kind,fold]=dict(status='converged',calibration=deepcopy(calibration),validation=loss)
    aggregate={m:float(np.mean([r[m] for r in losses])) for m in uncertainty.METRICS}
    return dict(human=human,rows=native,layout=NativeResamplingLayout(native,3),records=records,
        binding=dict(cohort_sha256='fixture',trials_sha256='fixture',folds=maps,
            observation_sha256='fixture',calibration_sha256='fixture',exact_quantile_backend_sha256='fixture'),
        inputs=dict(fixture=True),result=dict(selected=dict(aggregate=aggregate)))


def test_identity_weights_reconstruct_all_ten_saved_cv_losses_and_paired_difference():
    model=synthetic_model();models=dict(model=model,reference=deepcopy(model))
    cases,central=uncertainty.contexts(models,3)
    result=uncertainty.evaluate(models,cases,model['human'],3,
        dict.fromkeys(model['layout'].source_labels,1),dict.fromkeys(model['binding']['folds']['subject'],1),
        {name:dict.fromkeys(m['layout'].streams,1) for name,m in models.items()})
    assert result==central and result['model']==result['reference']
    damaged=deepcopy(model);damaged['records']['source',0]['validation']['choice_jsd']+=.01
    with pytest.raises(ValueError,match='Saved held-out score'):uncertainty.contexts(dict(model=damaged),3)


def test_four_uncertainty_modes_resume_saved_draws_without_refitting_or_new_simulations(tmp_path,monkeypatch):
    model=synthetic_model();original=deepcopy(model['rows'])
    monkeypatch.setattr(uncertainty,'load_model',lambda *a:model)
    output=tmp_path/'conditional'
    result=uncertainty.run(None,None,None,'3class',output,reference_fit='r',reference_bank='b',repetitions=1,seconds=60)
    assert result['status']=='complete' and set(result['summary'])==set(uncertainty.MODES)
    assert result['paired_native_stream_resampling'] and result['new_neural_simulations']==0
    assert result['actual_native_paths']==dict(model=1500,reference=1500)
    for mode,summary in result['summary'].items():
        assert summary['completed']==1
        assert all(v['median']==0 for v in summary['model_minus']['reference'].values())
    assert model['rows']==original and not result['goal_achieved']
    before={p.name:sha(p) for p in (output/'records').iterdir()}
    monkeypatch.setattr(uncertainty,'evaluate',lambda *a:pytest.fail('Saved draws must not be recalculated'))
    resumed=uncertainty.run(None,None,None,'3class',output,reference_fit='r',reference_bank='b',repetitions=1,seconds=60,resume=True)
    assert resumed['summary']==result['summary']
    assert before=={p.name:sha(p) for p in (output/'records').iterdir()}
    with pytest.raises(FileExistsError):uncertainty.run(None,None,None,'3class',output)
    with pytest.raises(ValueError,match='inputs/code changed'):
        uncertainty.run(None,None,None,'3class',output,repetitions=1,seed=1,resume=True)
    path=output/'records'/'human_subjects_0000.json';record=read(path);record['rep']=99;write(path,record)
    with pytest.raises(ValueError,match='saved resampling record'):
        uncertainty.run(None,None,None,'3class',output,reference_fit='r',reference_bank='b',repetitions=1,resume=True)


def test_changed_numerical_sources_or_missing_converged_fold_never_make_intervals(tmp_path,monkeypatch):
    model=synthetic_model();root=tmp_path/'human';fit=tmp_path/'fit';proof=tmp_path/'bank.json'
    write(root/'cohort.json',{});(root/'trials.csv').write_text('fixture')
    write(proof,dict(fixture=True))
    binding=deepcopy(model['binding'])
    for key,name in [('cohort_sha256',root/'cohort.json'),('trials_sha256',root/'trials.csv'),
        ('observation_sha256',uncertainty.ROOT/'behavioral/pilot/observation.py'),
        ('calibration_sha256',uncertainty.ROOT/'behavioral/research/calibration.py'),
        ('exact_quantile_backend_sha256',uncertainty.ROOT/'behavioral/research/fast_observation.py')]:binding[key]=sha(name)
    selected=dict(setting=dict(id='fixed'),threshold_hz=25.,confidence='parametric',aggregate=model['result']['selected']['aggregate'])
    records=[dict(grouping=kind,fold=fold,**row) for (kind,fold),row in model['records'].items()]
    case=dict(selected,status='converged',folds=records)
    write(fit/'result.json',dict(schema='fixed_repeated_human_fit_v1',status='complete',task='3class',bank_sha256=sha(proof),selected=selected))
    cv=dict(binding=binding,cases=[case]);write(fit/'refined/comparison.json',cv)
    monkeypatch.setattr(uncertainty,'checked_inputs',lambda *a:({}, {}, model['human'],model['rows']))
    assert len(uncertainty.load_model(root,fit,proof,'3class')['records'])==10
    cv['cases'][0]['folds'].pop();write(fit/'refined/comparison.json',cv)
    with pytest.raises(ValueError,match='Ten real converged'):uncertainty.load_model(root,fit,proof,'3class')
    cv['binding']['observation_sha256']='changed';write(fit/'refined/comparison.json',cv)
    with pytest.raises(ValueError,match='numerical model changed'):uncertainty.load_model(root,fit,proof,'3class')
