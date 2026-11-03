from copy import deepcopy
import pytest
from tools.simple_race_observer_inputs import validate_rows

def fixture():
    samples=[dict(source_id='image-A',label=0,noise_level=.8)]
    item=dict(id='race-init-00',setting=dict(gain=8.,contrast=.5,bound=3))
    meta=dict(stream_template=dict(sha256='frozen-stream'),slots=[[1,2,3]])
    rows=[dict(index=0,repeat=r,source_id='image-A',label=0,noise_level=.8,slot=r+1,
        candidate=item['id'],setting=item['setting'],CPU_stream_template_sha256='frozen-stream',
        full_native_Wang=False,model='independent_Bernoulli_race_control',choice=0,tie=False,timeout=False,L_s=.1,gap_hz=20.) for r in range(3)]
    return rows,[0],samples,3,item,meta

def test_explicit_control_does_not_receive_native_Wang_or_fake_missing_response_credit():
    args=fixture();validate_rows(*args)
    bad=deepcopy(args);bad[0][0]['full_native_Wang']=True
    with pytest.raises(ValueError):validate_rows(*bad)
    bad=deepcopy(args);bad[0][0].update(choice=-1,timeout=True)
    with pytest.raises(ValueError):validate_rows(*bad)
    bad[0][0].update(L_s=None,gap_hz=None);validate_rows(*bad)

def test_image_noise_label_and_slot_alignment_cannot_change_or_duplicate():
    for field,value in [('label',1),('noise_level',.7),('source_id','held-image'),('slot',19),('repeat',1)]:
        args=deepcopy(fixture());args[0][0][field]=value
        with pytest.raises(ValueError):validate_rows(*args)
    args=fixture();args[0].pop()
    with pytest.raises(ValueError):validate_rows(*args)
