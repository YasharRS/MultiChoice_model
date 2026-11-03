from pathlib import Path
from copy import deepcopy
import pytest
from decision.extended import ExtendedCircuit
from behavioral.research.nmda_charge_image_plan import candidate,HEADS,SCALE
from tools.nmda_charge_image_source import derive
from tools.nmda_charge_image_validation_source import derive as validation_source


def base(task,case):
    return dict(id='frozen',evidence_case=case,mapping_sha256=HEADS[task][case],
                gain=16. if task=='3class' else 8.,contrast=.25 if task=='3class' else 1.,
                window_ms=1000.,circuit=ExtendedCircuit().to_dict())


@pytest.mark.parametrize('task,case,point',[('3class','coupling_positive','75'),
    ('3class','causal-kernel','75'),('3class','causal-kernel','100'),('4class','causal-kernel','75')])
def test_only_declared_neuronal_parameters_change(task,case,point):
    original=base(task,case);before=deepcopy(original);new=candidate(task,original,point)
    assert original==before
    for name in ('gain','contrast','window_ms','evidence_case','mapping_sha256'):assert new[name]==original[name]
    for name,value in original['circuit'].items():
        if name!='tau_nmda_ms':assert new['circuit'][name]==value
    assert new['circuit']['tau_nmda_ms']==float(point)
    assert new['circuit']['nmda_conductance_scale']==(SCALE if point=='75' else 1.)


def test_rejected_or_unmatched_points_cannot_enter():
    with pytest.raises(ValueError):candidate('3class',base('3class','coupling_positive'),'150')
    with pytest.raises(ValueError):candidate('4class',base('4class','causal-kernel'),'100')
    b=base('3class','causal-kernel');b['contrast']=1.
    with pytest.raises(ValueError):candidate('3class',b,'75')


def test_neural_and_independent_replay_functions_retain_declared_derivation():
    root=Path(__file__).resolve().parents[1]
    assert (root/'behavioral/research/nmda_charge_image_gpu.py').read_bytes()==derive(root)
    assert (root/'behavioral/research/nmda_charge_image_validation.py').read_bytes()==validation_source(root)
