from copy import deepcopy
import pytest
from tools.audit_partial_intrinsic_pair import paired_partial


def rows(repeats,ref):
    return [dict(source_id='a',noise_level=.8,repeat=r,label=0,native_seed=20261031,slot=r,expected_slot=r,batch=r,
                 physical_native_path=dict(ref=ref,version=1,batch=r,slot=r,seed=20261031)) for r in repeats]


def test_partial_native_pairs_preserve_actual_streams_without_claiming_ten_paths():
    full=rows(range(10),'original');partial=rows([0,2,4,6,8],'tuned')
    assert len(paired_partial(full,partial))==5
    bad=deepcopy(partial);bad[0]['slot']=1
    with pytest.raises(ValueError,match='stream mismatch'):paired_partial(full,bad)
    with pytest.raises(ValueError,match='exactly five'):paired_partial(full,partial[:-1])
    with pytest.raises(ValueError,match='duplicated'):paired_partial(full,partial+[partial[0]])
