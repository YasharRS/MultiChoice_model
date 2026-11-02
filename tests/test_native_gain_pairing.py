import copy
import pytest
from tools.screen_native_gain_train import require_paired_gain


def sample():
    old=[]
    for i in range(720):
        old.append(dict(index=i,slot=i%20,source_id=str(i//5),label=(i//180),noise_level=(i%5)/10,
            native_seed=2026110201,repeat=0,split='test_noisy',threshold_hz=20.,readout_rule='gated_sustained_same_winner',
            readout_gate_fraction=0.,readout_dwell_ms=50.,readout_margin_hz=0.,input_mean_hz=[0.,4.,40.,400.],
            setting=dict(gain=8.,contrast=1.,window_ms=1000.,circuit={'w_plus':1.6},mapping_sha256='frozen')))
    quarter=copy.deepcopy(old)
    for row in quarter:
        row['setting']['input_compression']={'gain_fraction':.25,'contrast_fraction':1.}
        row['input_mean_hz']=[0.,1.,10.,100.]
    return quarter,old


def test_quartergain_preserves_zero_and_unequal_class_rates():
    require_paired_gain(*sample())


@pytest.mark.parametrize('field,value',[('slot',19),('native_seed',0),('readout_gate_fraction',.25)])
def test_rejects_unpaired_stream_and_changed_readout(field,value):
    new,old=sample();new[0][field]=value
    with pytest.raises(ValueError):require_paired_gain(new,old)


def test_rejects_image_dependent_or_class_dependent_scaling():
    new,old=sample();new[719]['input_mean_hz'][2]=11.
    with pytest.raises(AssertionError):require_paired_gain(new,old)


def test_rejects_missing_or_duplicate_image():
    new,old=sample();new[-1]['index']=0
    with pytest.raises(ValueError):require_paired_gain(new,old)
