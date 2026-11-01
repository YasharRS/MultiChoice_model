from copy import deepcopy
import pytest
from behavioral.research.staged_pooled_protocol import comparison_context,task_contexts


def fixture():
    classes=['cow','dog','horse'];subjects=['s'+str(i) for i in range(20)]
    sources=[c+'/'+str(i) for c in classes for i in range(10)]
    maps={'source':{s:int(s.split('/')[1])%5 for s in sources},'subject':{s:i%5 for i,s in enumerate(subjects)}}
    rows=[dict(task='3class',subject_id=s,source_id=src,noise_level=n,true_label_vision=classes.index(src.split('/')[0]),
        choice_vision=(classes.index(src.split('/')[0])+int(s[1:])%2)%3,
        decision_time_s=.3+.01*int(s[1:]),reaction_time_s=.7+.02*int(s[1:]),confidence_0_100=40.+int(s[1:]),
        trial_id=s+'|'+src+'|'+str(n),valid_choice=True,valid_DT=True,valid_RT=True,valid_C=True)
        for s in subjects for src in sources for n in (.68,.74,.8,.86,.92)]
    return rows,{'classes':classes,'fold_maps':maps},sources


def test_outer_held_out_outcomes_cannot_change_train_scales_or_signature():
    rows,parent,_=fixture();maps=parent['fold_maps']
    first=comparison_context(rows,3,maps,'source',0,context='fixed')
    changed=deepcopy(rows)
    for r in changed:
        if maps['source'][r['source_id']]==0:
            r.update(choice_vision=(r['choice_vision']+1)%3,decision_time_s=2.,reaction_time_s=4.,confidence_0_100=99.)
    second=comparison_context(changed,3,maps,'source',0,context='fixed')
    assert first==second and first['bootstrap']['iterations']==200


def test_subset_protocol_keeps_every_person_noise_and_original_group_membership():
    rows,parent,sources=fixture();value=task_contexts(rows,'3class',parent,sources)
    assert value['human_rows']==3000 and len(value['subjects'])==20
    assert value['source_folds']==parent['fold_maps']['source']
    for grouping,contexts in value['folds'].items():
        field='source_id' if grouping=='source' else 'subject_id'
        for outer in contexts:
            assert len(outer['inner'])==4
            for inner in outer['inner']:
                assert not set(inner['train_ids'])&set(outer['validation_ids'])
                assert not set(inner['validation_ids'])&set(outer['validation_ids'])
                actual=[r for r in rows if r[field] in inner['train_ids']]
                assert len(actual)==inner['train_rows']
    with pytest.raises(ValueError,match='exactly once'):task_contexts(rows[:-1],'3class',parent,sources)
