"""TRAIN-only human comparison contexts for a registered native source subset.

Preserve all twenty people and the original source/subject fold memberships.
Nested inner contexts use the other four original folds; no source is reassigned.
This is a screen, not a replacement for full-stimulus Goal acceptance.
"""
from __future__ import annotations
from collections import Counter
from .pooled_protocol import NOISES,bootstrap_margins,training_signature,rank


def comparison_context(rows,k,maps,grouping,validation_fold,*,context,iterations=200):
    field='source_id' if grouping=='source' else 'subject_id'
    mapping=maps[grouping];validation=[r for r in rows if mapping[r[field]]==validation_fold]
    train=[r for r in rows if mapping[r[field]]!=validation_fold]
    train_ids=sorted({r[field] for r in train});validation_ids=sorted({r[field] for r in validation})
    if not train or not validation or set(train_ids)&set(validation_ids):raise ValueError('Disjoint nonempty original groups required')
    counts=[len({r['source_id'] for r in validation if r['true_label_vision']==c}) for c in range(k)]
    subjects=len({r['subject_id'] for r in validation})
    seed=int(rank(str(k)+'class',context)[:8],16)
    boot=bootstrap_margins(train,k,subject_draws=subjects,source_draws=counts,iterations=iterations,seed=seed)
    return dict(grouping=grouping,validation_fold=validation_fold,train_ids=train_ids,validation_ids=validation_ids,
        train_rows=len(train),validation_rows=len(validation),train_signature=training_signature(train),**boot)


def task_contexts(full_rows,task,parent_task,sources,*,iterations=200):
    if iterations!=200:raise ValueError('The registered200 TRAIN-only bootstrap repetitions are retained')
    k=len(parent_task['classes']);selected=set(sources)
    if task!=str(k)+'class' or len(sources)!=len(selected) or len(selected)!=10*k:
        raise ValueError('Registered balanced10sources/class subset required')
    maps=parent_task['fold_maps'];rows=[r for r in full_rows if r['task']==task and r['source_id'] in selected]
    full_subjects=set(maps['subject'])
    if {r['subject_id'] for r in rows}!=full_subjects or len(full_subjects)!=20:
        raise ValueError('All original20subjects must remain in the source subset')
    for c,name in enumerate(parent_task['classes']):
        for f in range(5):
            if sum(s.startswith(name+'/') and maps['source'][s]==f for s in selected)!=2:
                raise ValueError('Two sources/class/original source fold required')
    identities=Counter((r['subject_id'],r['source_id'],r['noise_level']) for r in rows)
    expected={(subject,source,noise) for subject in full_subjects for source in selected for noise in NOISES}
    if set(identities)!=expected or set(identities.values())!={1}:
        raise ValueError('Every original subject/source/noise observation required exactly once')
    for row in rows:
        if parent_task['classes'][row['true_label_vision']]!=row['source_id'].split('/',1)[0]:
            raise ValueError('Human/native category mapping changed')
    outer={'source':[],'subject':[]}
    for grouping in outer:
        field='source_id' if grouping=='source' else 'subject_id'
        for fold in range(5):
            context=comparison_context(rows,k,maps,grouping,fold,context=grouping+'|outer|'+str(fold),iterations=iterations)
            outer_train=[r for r in rows if maps[grouping][r[field]]!=fold]
            context['inner']=[comparison_context(outer_train,k,maps,grouping,inner,
                context=grouping+'|outer|'+str(fold)+'|inner|'+str(inner),iterations=iterations)
                for inner in range(5) if inner!=fold]
            outer[grouping].append(context)
    return dict(task=task,classes=parent_task['classes'],sources=sorted(selected),subjects=sorted(full_subjects),
        human_rows=len(rows),source_folds={s:maps['source'][s] for s in sorted(selected)},
        subject_folds=maps['subject'],source_subset_signature=training_signature(rows),folds=outer,
        bootstrap_iterations=iterations,validation_scope='Registered subset; original fivefold identities; nested four-fold training contexts',
        full_presented_stimulus_coverage=False,goal_complete=False,raw_values_changed=False)
