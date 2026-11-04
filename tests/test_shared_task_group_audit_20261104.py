from copy import deepcopy

from tools.audit_shared_task_groups_20261104 import audit


def make_protocol(shift=0):
    tasks={}
    for task in ('3class','4class'):
        all_ids={f'common-{i}' for i in range(5)} | {f'{task}-only-{i}' for i in range(5)}
        source=[];subject=[]
        for i in range(5):
            selected=(i+shift)%5 if task=='4class' else i
            held={f'common-{selected}',f'{task}-only-{i}'}
            source.append(dict(fold=i,validation_ids=sorted(held),train_ids=sorted(all_ids-held)))
            persons={f'{task}-person-{j}' for j in range(5)}
            subject.append(dict(fold=i,validation_ids=[f'{task}-person-{i}'],train_ids=sorted(persons-{f'{task}-person-{i}'})))
        tasks[task]={'folds':dict(source=source,subject=subject)}
    return {'tasks':tasks}


def test_opposite_task_held_group_is_purged_without_changing_old_splits():
    protocol=make_protocol(1);before=deepcopy(protocol)
    report=audit(protocol)
    assert protocol==before
    assert report['groupings']['source']['different_original_fold']==5
    for context in report['groupings']['source']['contexts']:
        for task in ('3class','4class'):
            r=context['tasks'][task]
            assert r['foreign_held_groups_in_original_TRAIN']==1
            assert r['proposed_purged_TRAIN_groups']==r['original_train_groups']-1
            assert r['original_validation_groups']==2


def test_aligned_task_groups_do_not_lose_extra_training_sources():
    r=audit(make_protocol(0))
    assert r['groupings']['source']['same_original_fold']==5
    assert all(t['foreign_held_groups_in_original_TRAIN']==0
               for c in r['groupings']['source']['contexts'] for t in c['tasks'].values())


def test_namespaced_subject_ids_do_not_claim_distinct_physical_people():
    r=audit(make_protocol(1))
    assert r['groupings']['subject']['exact_shared_ids']==0
    assert 'does not establish different people' in r['subject_identity_scope']
    assert r['new_human_outcomes_read'] is False
    assert r['old_separate_task_fits_invalidated'] is False
