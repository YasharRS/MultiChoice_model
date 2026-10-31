import copy
import pytest
from tools.build_intrinsic_readout_bank import scope,specs
from tools.prepare_targeted_wang_stage import candidates


def fixture():
    return dict(controlled_intrinsic=True,recurrent_fitting=True,varied_intrinsic_dimensions=['w_plus','inhibition_scale','tau_nmda_ms'],native_plan=dict(candidates=candidates('frozen')))


def test_only_actual_recurrent_changes_and_fixed_input_are_reported_as_intrinsic():
    job=fixture();assert scope(job)['varied_intrinsic_dimensions']==job['varied_intrinsic_dimensions']
    changed=copy.deepcopy(job);changed['native_plan']['candidates'][1]['gain']=9
    with pytest.raises(ValueError):scope(changed)
    changed=copy.deepcopy(job);changed['varied_intrinsic_dimensions']=['w_plus']
    with pytest.raises(ValueError):scope(changed)
    changed=copy.deepcopy(job);changed['native_plan']['candidates'][0]['circuit']['w_plus']=1.5
    with pytest.raises(ValueError):scope(changed)


def test_all_seven_thresholds_and_two_causal_dwell_rules_share_native_paths():
    configs=specs('4class')
    assert len(configs)==29 and configs[0]['id']=='legacy-gate075'
    assert {s['threshold_hz'] for s in configs[1:]}=={10,15,20,25,30,35,40}
    assert {s['dwell_ms'] for s in configs[1:]}=={50,100}
