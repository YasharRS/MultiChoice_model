from copy import deepcopy
from pathlib import Path
import pytest
from decision.extended import ExtendedCircuit
from decision.synaptic_precision import SynapticCircuit
from decision.recurrence_ablation import RecurrenceCircuit
from bridge.synaptic_image_capsule import split_circuit as precision_split
from bridge.recurrence_image_capsule import split_circuit as recurrence_split
from behavioral.research.synaptic_image_plan import candidate,HEADS
from behavioral.research.recurrence_image_plan import selected_indices


def base(task):
    name='coupling_positive' if task=='3class' else 'causal-kernel'
    return dict(gain=16. if task=='3class' else 8.,contrast=.25 if task=='3class' else 1.,
        window_ms=1000.,evidence_case=name,mapping_sha256=HEADS[task][name],circuit=ExtendedCircuit().to_dict())


@pytest.mark.parametrize('task',['3class','4class'])
def test_initial_new_parameter_only_changes_sensory_event_size(task):
    for amplitude in (1.5,2.5):
        point=candidate(task,base(task),amplitude)
        p,unchanged=precision_split(point['circuit'])
        assert p==SynapticCircuit(sensory_event_scale=amplitude)
        assert unchanged==ExtendedCircuit()
    with pytest.raises(ValueError):candidate(task,base(task),3.)
    wrong=base(task);wrong['contrast']*=2
    with pytest.raises(ValueError):candidate(task,wrong,2.5)


def test_no_silent_loss_of_new_circuit_parameters_or_wrong_family():
    with pytest.raises(ValueError):precision_split(dict(SynapticCircuit().to_dict(),recurrent_E_switch=0.))
    with pytest.raises(ValueError):recurrence_split(dict(RecurrenceCircuit().to_dict(),sensory_event_scale=2.5))
    off,_=recurrence_split(RecurrenceCircuit(recurrent_E_switch=0.,recurrent_I_switch=0.).to_dict())
    assert off.recurrence_disabled if hasattr(off,'recurrence_disabled') else off.to_dict()['recurrence_disabled']


def test_balanced_source_selection_keeps_all_noise_levels_and_ignores_held_labels():
    class Capsule:
        classes=('a','b','c','d')
    capsule=Capsule();samples=[];train=[]
    for label in range(4):
        for source in range(14):
            name=f'c{label}s{source}'
            if source<12:train.append(name)
            for noise in (.68,.74,.80,.86,.92):samples.append(dict(source_id=name,label=label,noise_level=noise))
    capsule.samples={'test_noisy':samples}
    ids=selected_indices(capsule,train);sources={samples[i]['source_id'] for i in ids}
    assert len(ids)==200 and len(sources)==40 and sources<=set(train)
    changed=deepcopy(samples)
    for row in changed:
        if row['source_id'] not in train:row['label']=(row['label']+1)%4
    capsule.samples={'test_noisy':changed}
    assert selected_indices(capsule,train)==ids
    assert all(sum(samples[i]['source_id']==source for i in ids)==5 for source in sources)


def test_native_source_and_independent_review_derivations_remain_exact():
    from tools import recurrence_image_sources as r,synaptic_image_sources as s
    root=Path(__file__).resolve().parents[1]
    for module,paths in [(r,{'worker':'behavioral/research/recurrence_image_gpu.py',
        'validation':'behavioral/research/recurrence_image_validation.py','collector':'tools/collect_recurrence_images.py',
        'controller':'tools/monitor_recurrence_images.py'}),
        (s,{'worker':'behavioral/research/synaptic_image_gpu.py',
        'validation':'behavioral/research/synaptic_image_validation.py','collector':'tools/collect_synaptic_images.py'})]:
        for name,path in paths.items():assert getattr(module,name)(root)==(root/path).read_bytes()
    import tools.collect_recurrence_images
    import tools.collect_synaptic_images


def test_image_controller_label_does_not_call_image_pilots_nominal_or_fitted():
    from tools.watch_research import controller_label, current_wang_bo
    schema='finite_six_account_native_image_controller_v30'
    label=controller_label(dict(schema=schema,phase='monitoring_exact_versions'))
    assert 'image' in label and 'nominal' not in label
    assert 'pending' in controller_label(dict(schema=schema,phase='awaiting_ownTRAIN_choice_and_matched_observer_fitting'))
    assert current_wang_bo(dict(current_synaptic_image_v30=True))
    assert current_wang_bo(dict(current_recurrence_image_v30=True))
    assert not current_wang_bo(dict(current_synaptic_image_v30=False))
