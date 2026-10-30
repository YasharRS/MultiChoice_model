"""Reused native RNG controls are not independent training observations."""
from behavioral.research.control_prior import deduplicate
from decision.extended import ExtendedCircuit


def record(task='3class',passed=True,signature='same'):
    return dict(task=task,circuit=ExtendedCircuit().to_dict(),window_ms=1000.,seed=1729,
        slot_protocol=[('background',None)],controls_eligible=passed,activity_signature=signature)


def test_identical_controls_across_snn_banks_are_only_one_observation():
    value=deduplicate([record(),record(),record(task='4class')])
    assert len(value)==2
    three=next(r for r in value if r['task']=='3class')
    assert three['physical_source_count']==2 and three['distinct_activity_signatures']==1
    assert not three['duplicate_runs_counted_as_independent_controls']


def test_discordant_same_parameter_controls_are_excluded_from_binary_prior():
    value=deduplicate([record(),record(passed=False,signature='changed')])[0]
    assert value['status']=='discordant_excluded' and value['controls_eligible'] is None


def test_control_surrogate_deduplicates_image_mappings_and_prior_sources():
    from behavioral.research.joint_search import features,nominal_training
    setting=dict(circuit=ExtendedCircuit().to_dict(),gain=8.,contrast=1.,window_ms=1000,evidence_case='a')
    history=[dict(features=features(setting,['a']).tolist(),controls_eligible=True)]*2
    prior=deduplicate([record(),record()])
    x,y,summary=nominal_training(history,prior)
    assert x.shape==(1,7) and y.tolist()==[True]
    assert summary['input_rows']==3 and summary['training_points']==1
