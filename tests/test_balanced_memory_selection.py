import copy
import pytest
from tools.prepare_balanced_memory import nominate


def candidate(name,**updates):
    value=dict(id=name,status='complete',mode='signed_integrated',class_rms_beta=1.,gain8_max_step_probability=.2,
        noisy_balanced_accuracy=.6,noisy_recall=[.5,.6,.7],late_support_recall=[.4,.5,.6],base_parameters=100,time_power=1)
    return dict(value,**updates)


def test_balance_and_persistent_support_both_required_without_looking_at_test():
    reference=candidate('ref',reference_input=True,mode='instant',class_rms_beta=0.)
    biased=candidate('biased',class_rms_beta=0.,late_support_recall=[.7,.8,.9])
    weak=candidate('weak',noisy_balanced_accuracy=.3)
    balanced=candidate('balanced')
    stronger=candidate('persistent',late_support_recall=[.5,.5,.5])
    values=[reference,biased,weak,balanced,stronger]
    assert nominate(values)['id']=='persistent'
    changed=copy.deepcopy(values)
    for r in changed:r['test_accuracy']=1 if r['id']=='biased' else 0
    assert nominate(changed)['id']=='persistent'
    with pytest.raises(ValueError):nominate([reference,biased,weak])
