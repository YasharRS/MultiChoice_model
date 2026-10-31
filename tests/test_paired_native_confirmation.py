"""Pairing must match real source/noise/repeat streams, not just array sizes."""
from copy import deepcopy
import pytest
from tests.test_repeated_wang_plan import Capsule
from tests.test_repeated_subset_plan import setting
from behavioral.research.repeated_plan import make_repeated_plan
from behavioral.research.repeated_subset_plan import make_subset_plan
from behavioral.research.paired_native import paired_streams
from tools import fit_paired_wang_subset as fitting


def rows(plan,ref):
    result=[]
    for batch in plan['batches'][2:]:
        for slot,item in enumerate(batch['items']):
            if item is not None:
                result.append(dict(item,task=plan['task'],phase=batch['phase'],slot=slot,batch=batch['index'],
                    native_seed=plan['neural_seed'],physical_native_path=dict(ref=ref,version=1,
                        seed=plan['neural_seed'],batch=batch['index'],slot=slot)))
    return result


def fixture(k=3):
    cap=Capsule(k);fixed=setting();ids=[f'{c}/{i}' for c in range(k) for i in range(10)]
    full=make_repeated_plan(cap,f'{k}class',fixed)
    subset=make_subset_plan(cap,f'{k}class',fixed,ids,neural_seed=20261031,pairing='full_reference_slots_v1')
    coverage=dict(scope='internal_noisy_search_subset',full_evaluation=False,native_pairing='full_reference_slots_v1',
        repetitions_per_image=10,source_ids=ids)
    return rows(full,'owner/reference'),rows(subset,'owner/candidate'),coverage


@pytest.mark.parametrize('k',[3,4])
def test_complete_noisy_subset_is_paired_without_counting_reference_views_as_new_repeats(k):
    reference,candidate,coverage=fixture(k)
    result,a,b=paired_streams(reference,candidate,coverage,k)
    assert result['paired_native_paths']==500*k and len(a)==len(b)==500*k
    assert not result['full_stimulus_evaluation'] and not result['goal_complete']


@pytest.mark.parametrize('damage',['missing','duplicate','old_seed','unpaired_slot','wrong_label','wrong_noise','fake_version','r1','unregistered_pairing'])
def test_fewer_unpaired_or_misaligned_native_paths_cannot_support_the_comparison(damage):
    reference,candidate,coverage=fixture()
    if damage=='missing':candidate.pop()
    elif damage=='duplicate':candidate[-1]=deepcopy(candidate[0])
    elif damage=='old_seed':candidate[0]['native_seed']=candidate[0]['physical_native_path']['seed']=1729
    elif damage=='unpaired_slot':
        for row in candidate:row['slot']=row['expected_slot']=row['physical_native_path']['slot']=(row['slot']+1)%20
    elif damage=='wrong_label':candidate[0]['label']=(candidate[0]['label']+1)%3
    elif damage=='wrong_noise':candidate[0]['noise_level']=.9
    elif damage=='fake_version':candidate[0]['physical_native_path']['version']=2
    elif damage=='r1':coverage['repetitions_per_image']=1
    else:coverage.pop('native_pairing')
    with pytest.raises(ValueError):paired_streams(reference,candidate,coverage,3)


def test_packed_subset_is_not_paired_with_the_full_reference_even_at_identical_seed():
    reference,_,coverage=fixture();cap=Capsule(3)
    packed=make_subset_plan(cap,'3class',setting(),coverage['source_ids'],neural_seed=20261031)
    with pytest.raises(ValueError,match='paired native streams'):
        paired_streams(reference,rows(packed,'owner/packed'),coverage,3)


def test_existing_paired_artifacts_cannot_be_overwritten_before_input_checks(tmp_path):
    keep=tmp_path/'preserve';keep.mkdir();sentinel=keep/'result.json';sentinel.write_text('preserved')
    with pytest.raises(FileExistsError):fitting.prepare('unused','unused','unused','3class',keep)
    with pytest.raises(FileExistsError):fitting.fit('unused','unused','3class',keep,'unused')
    assert sentinel.read_text()=='preserved'


@pytest.mark.parametrize('seconds',[0,-1,2701])
def test_fitting_cannot_silently_exceed_the_task_budget(tmp_path,seconds):
    with pytest.raises(ValueError,match='45minutes'):
        fitting.fit('unused','unused','3class',tmp_path/'new','unused',seconds)


def test_preparation_requires_an_actual_intrinsic_change_against_original_wang(tmp_path,monkeypatch):
    from decision.extended import ExtendedCircuit
    fixed=dict(id='reference',circuit=ExtendedCircuit().to_dict())
    reference=dict(cohort_sha256='same');entry=dict(locked_candidate=fixed)
    monkeypatch.setattr(fitting,'checked_inputs',lambda *a:(reference,entry,[],[]))
    monkeypatch.setattr(fitting,'checked_subset',lambda *a:(reference,dict(locked_candidate=dict(fixed,id='candidate')),[]))
    with pytest.raises(ValueError,match='actual circuit change'):
        fitting.checked_pair('unused','unused','unused','3class')


def test_choice_screen_does_not_need_or_fit_time_and_confidence_parameters():
    import numpy as np
    from behavioral.pilot.observation import make_target,make_native,summary_distance
    human=[];native=[];sources={};subjects={str(s):s%5 for s in range(20)}
    for label in range(3):
        for i in range(10):
            source=f'{label}/{i}';sources[source]=i%5
            for noise in (.68,.74,.8,.86,.92):
                for subject in subjects:
                    human.append(dict(source_id=source,subject_id=subject,true_label_vision=label,choice_vision=label,
                        noise_level=noise,correct=True,decision_time_s=1.,reaction_time_s=2.,confidence_0_100=70.))
                for repeat in range(10):
                    for model,choice in [('reference',label),('candidate',-1)]:
                        native.append(dict(source_id=source,label=label,choice=choice,candidate=model,noise_level=noise,
                            tie=False,timeout=choice<0,L_s=.5 if choice>=0 else None,gap_hz=20. if choice>=0 else None))
    models={r:dict(setting=dict(id=r)) for r in ('reference','candidate')}
    result=fitting.choice_screen(human,native,models,{'source':sources,'subject':subjects},3)
    assert result['models']['reference']['choice_jsd']==pytest.approx(0.)
    assert result['models']['candidate']['choice_jsd']==pytest.approx(1.)
    assert result['candidate_minus_reference']==pytest.approx(1.)
    assert result['time_and_confidence_not_yet_fitted'] and not result['goal_achieved']
