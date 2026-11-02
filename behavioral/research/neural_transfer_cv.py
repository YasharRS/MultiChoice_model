"""Native-response calibration partitions; no human outcomes are inspected."""
from collections import defaultdict
import hashlib
import numpy as np


def scope_indices(metadata, context, grouping, train_ids):
    allowed=set(train_ids)
    return np.array([i for i,m in enumerate(metadata)
        if m['head_context'] in ('reference',context)
        and (grouping!='source' or m['source_id'] in allowed)],dtype=int)


def partitions(metadata, indices, axis, k):
    key='source_id' if axis=='source' else 'native_stream'
    blocks=[set() for _ in range(5)]
    rank=lambda x:hashlib.sha256(('native-link-seed0|'+x).encode()).hexdigest()
    ids={metadata[i][key] for i in indices}
    if axis=='source':
        labels=defaultdict(set)
        for i in indices:labels[metadata[i][key]].add(metadata[i]['image_label'])
        if any(len(v)!=1 for v in labels.values()):raise ValueError('A source changes class')
        for label in range(k):
            ordered=sorted((x for x,v in labels.items() if v=={label}),key=rank)
            if len(ordered)<5:raise ValueError('Five sources/class are needed for native validation')
            for j,x in enumerate(ordered):blocks[j%5].add(x)
    elif axis=='stream':
        if len(ids)<5:raise ValueError('Five physical streams are needed')
        for j,x in enumerate(sorted(ids,key=rank)):blocks[j%5].add(x)
    else:raise ValueError('Unknown native validation axis')
    return [dict(fold=j,axis=axis,train_ids=sorted(ids-b),validation_ids=sorted(b)) for j,b in enumerate(blocks)]


def split_indices(metadata, indices, partition, training):
    field='source_id' if partition['axis']=='source' else 'native_stream'
    ids=set(partition['train_ids' if training else 'validation_ids'])
    return np.array([i for i in indices if metadata[i][field] in ids],dtype=int)


def balanced_weights(metadata, indices):
    """Equal reference/human family, profile, class-noise, source, native paths.

    Conditional on actual unique responses. R10 reference does not overwhelm
    R1 human heads. Validation weights are recomputed within its own scope.
    """
    nested=defaultdict(lambda:defaultdict(lambda:defaultdict(lambda:defaultdict(list))))
    for j,i in enumerate(indices):
        m=metadata[i]
        if not m['choice_unique']:raise ValueError('Conditional model cannot invent a decision')
        family='reference' if m['head_context']=='reference' else 'own_human_head'
        nested[family][m['profile']][(m['image_label'],m['noise_level'])][m['source_id']].append(j)
    w=np.zeros(len(indices))
    for profiles in nested.values():
        for conditions in profiles.values():
            for sources in conditions.values():
                mass=1/(len(nested)*len(profiles)*len(conditions)*len(sources))
                for paths in sources.values():w[paths]=mass/len(paths)
    if not len(w) or not np.all(w>0) or not np.isclose(w.sum(),1):raise ValueError('Invalid native balancing')
    return w


def qualify(scores, minimum_relative_gain=.05, required_wins=3):
    result={}
    for axis in ('source','stream'):
        rows=[r for r in scores if r['axis']==axis]
        valid=len(rows)==5 and all(r['full'] is not None and r['drive_time'] is not None for r in rows)
        if valid:
            b=float(np.mean([r['full'] for r in rows]));e=float(np.mean([r['drive_time'] for r in rows]))
            gain=(b-e)/b if b>0 else 0.;wins=sum(r['drive_time']<r['full']-1e-12 for r in rows)
        else:b=e=gain=None;wins=0
        result[axis]=dict(valid=valid,baseline_nll=b,enhanced_nll=e,relative_gain=gain,fold_wins=wins,
            qualified=bool(valid and gain>=minimum_relative_gain and wins>=required_wins))
    return dict(qualified=all(v['qualified'] for v in result.values()),axes=result)
