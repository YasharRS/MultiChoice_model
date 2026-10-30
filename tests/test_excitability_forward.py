"""Threshold cascades preserve the original default path and real zero input."""
import torch
from vision.model import VisionModel
from vision.excitability import raw_variants,case_id
from vision.checkpoints import state_sha256


def test_threshold_variants_match_actual_model_and_do_not_change_weights():
    old_threads=torch.get_num_threads();torch.set_num_threads(1)
    try:
        torch.manual_seed(0);model=VisionModel().eval();before=state_sha256(model)
        x=(torch.rand(2,2,262,262)>.99).float().cummax(0).values;x[:,:,80:130,80:130]=1.
        with torch.no_grad():
            variants={(a,b):raw.clone() for a,b,raw,_ in raw_variants(model,x,[5,10],[15,60])}
            for a,b in ((10,60),(5,15)):
                model.conv1_t=a;model.conv2_t=b;expected=model.intermediate(x)[3][0]
                torch.testing.assert_close(variants[a,b],expected,atol=0,rtol=0)
            assert variants[10,60].shape==(2,400,15,15)
            assert not torch.equal(variants[10,60],variants[5,15])
            for _,_,raw,_ in raw_variants(model,torch.zeros_like(x),[5,10],[5,15,60]):assert not raw.any()
        assert state_sha256(model)==before and case_id(5,15,.5)=='c1-5-c2-15-c3-0p5'
    finally:torch.set_num_threads(old_threads)
