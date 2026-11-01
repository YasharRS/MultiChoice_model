from copy import deepcopy
import json
import numpy as np
import pytest
from behavioral.research.native_stream_precision import NativeStreamDesign,precision


def fixture():
    return [dict(index=5*c+j,repeat=r,source_id='source'+str(c),noise_level=.68+.06*j,label=c,
        choice=c if (c+r)%4 else -1,tie=False,L_s=.1+.01*r if (c+r)%4 else None,gap_hz=1.+r if (c+r)%4 else None,
        physical_native_path=dict(seed=123,slot=(r+c)%20))
        for c in range(3) for j in range(5) for r in range(10)]


def test_shared_stream_weights_preserve_fixed_images_and_sampling_correlations():
    rows=fixture();d=NativeStreamDesign(rows,3)
    counts=np.arange(1,len(d.streams)+1)
    weights=d.image_weights(counts)
    np.testing.assert_allclose(weights.sum(axis=1),1)
    # All noise versions of a source share exactly the same streams/weights.
    for c in range(3):
        for j in range(1,5):np.testing.assert_array_equal(weights[5*c],weights[5*c+j])
    point=d.aggregate();np.testing.assert_allclose(point['matrix'].sum(axis=1),1)
    manual=np.bincount([r['choice'] if r['choice']>=0 else 4 for r in rows if r['index']==0],minlength=5)/10
    np.testing.assert_allclose(point['matrix'][0],manual)
    altered=deepcopy(rows);altered[1]['physical_native_path']['slot']=altered[0]['physical_native_path']['slot']
    with pytest.raises(ValueError,match='reused'):NativeStreamDesign(altered,3)


def test_precision_never_counts_sobol_or_technical_replay_as_native_repeats():
    rows=fixture();d=NativeStreamDesign(rows,3)
    result=precision(rows,3,human_matrix=d.aggregate()['matrix'],iterations=20)
    assert result['native_paths']==150 and result['independent_stream_clusters']==12
    assert result['new_native_paths']==result['new_fits']==0
    assert [r['native_paths'] for r in result['nested_repeat_diagnostics']]==[15,45,75,150]
    assert result['fixed_human_metric_intervals']['choice_jsd']['point']==0
    duplicate=deepcopy(rows)+[deepcopy(rows[0])]
    with pytest.raises(ValueError):NativeStreamDesign(duplicate,3)
    silent=deepcopy(rows)
    for r in silent:
        if r['label']==0:r.update(choice=-1,L_s=None,gap_hz=None)
    missing=precision(silent,3,iterations=10)
    assert missing['point']['L_s'][0] is None and not missing['intervals']['L_s']['all_draws_defined'][0]
    json.dumps(missing,allow_nan=False)
