import numpy as np
from behavioral.research.neural_transfer_cv import scope_indices,partitions,split_indices,balanced_weights,qualify


def rows():
    return [dict(head_context=h,profile=h+'_'+str(p),image_label=c,noise_level=n,source_id=f'{c}/{s}',
        native_stream=f'123:{s%5}',choice_unique=True) for h in ('reference','source_0','source_1')
        for p in range(1 if h=='reference' else 2) for c in range(3) for s in range(10) for n in (1,2)]


def test_context_head_and_original_human_source_holdout_are_protected():
    m=rows();allowed={f'{c}/{s}' for c in range(3) for s in range(1,10)}
    ids=scope_indices(m,'source_0','source',allowed)
    assert {m[i]['head_context'] for i in ids}=={'reference','source_0'}
    assert all(m[i]['source_id'] in allowed for i in ids)


def test_neural_CV_keeps_all_noise_profiles_and_repeats_in_same_group():
    m=rows();ids=scope_indices(m,'source_0','subject',[])
    for axis,field in [('source','source_id'),('stream','native_stream')]:
        groups=partitions(m,ids,axis,3);seen=[]
        for p in groups:
            t=split_indices(m,ids,p,True);v=split_indices(m,ids,p,False)
            assert not {m[i][field] for i in t}&{m[i][field] for i in v}
            assert set(t)|set(v)==set(ids);seen.extend(v)
        assert sorted(seen)==sorted(ids)


def test_native_R10_does_not_dominate_own_human_profiles():
    m=rows();m.extend([dict(x) for x in m if x['head_context']=='reference']*9)
    ids=scope_indices(m,'source_0','subject',[]);w=balanced_weights(m,ids)
    assert np.isclose(sum(v for i,v in zip(ids,w) if m[i]['head_context']=='reference'),.5)
    assert np.isclose(sum(v for i,v in zip(ids,w) if m[i]['profile']=='source_0_0'),.25)


def test_both_source_and_stream_qualification_required():
    s=[dict(axis=a,full=1.,drive_time=.9) for a in ('source','stream') for i in range(5)]
    assert qualify(s)['qualified']
    s[0]['drive_time']=None;assert not qualify(s)['qualified']
    s[0]['drive_time']=.9
    for r in s:
        if r['axis']=='stream':r['drive_time']=.97
    assert not qualify(s)['qualified']
