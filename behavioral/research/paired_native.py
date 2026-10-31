"""Check paired native RNG streams without treating views as extra observations."""
from __future__ import annotations
from collections import Counter,defaultdict


def paired_streams(reference,candidate,coverage,k):
    if (coverage.get('scope')!='internal_noisy_search_subset' or coverage.get('full_evaluation') is not False
            or coverage.get('native_pairing')!='full_reference_slots_v1'
            or not 10<=coverage['repetitions_per_image']<=20):
        raise ValueError('An explicitly paired, complete repeated internal subset is required')
    repeats=coverage['repetitions_per_image'];sources=set(coverage['source_ids'])
    def index(rows):
        result={};paths=set();streams=defaultdict(set)
        for row in rows:
            if row['noise_level']<=0 or row['source_id'] not in sources:continue
            key=row['source_id'],float(row['noise_level']),row['repeat'];path=row['physical_native_path']
            physical=path['ref'],path['version'],path['batch'],path['slot'],path['seed']
            stream=path['seed'],path['slot'];image=key[:2]
            if (key in result or physical in paths or stream in streams[image]
                    or path['version']!=1 or path['seed']==1729 or path['seed']!=row['native_seed']
                    or path['slot']!=row['slot'] or row['slot']!=row['expected_slot']
                    or path['batch']!=row['batch'] or not 0<=row['slot']<20
                    or not 0<=row['repeat']<repeats):
                raise ValueError('Native observation duplicated or its actual stream identity changed')
            result[key]=row;paths.add(physical);streams[image].add(stream)
        if not result or any(len(v)!=repeats for v in streams.values()):
            raise ValueError('Ten actual native paths per noisy stimulus are required')
        return result
    left,right=index(reference),index(candidate)
    if set(left)!=set(right):raise ValueError('Reference and candidate image/noise/repetition coverage differs')
    labels={};noise=defaultdict(set)
    for key,a in left.items():
        b=right[key]
        if (a['label']!=b['label'] or a['task']!=b['task']
                or (a['native_seed'],a['slot'])!=(b['native_seed'],b['slot'])):
            raise ValueError('Competing models do not use paired native streams and aligned classes')
        source,level,_=key;labels[source]=a['label'];noise[source].add(level)
    if (set(labels)!=sources or Counter(labels.values())!={c:10 for c in range(k)}
            or any(len(v)!=5 or min(v)<=0 for v in noise.values())
            or len({tuple(sorted(v)) for v in noise.values()})!=1
            or len(left)!=50*k*repeats):
        raise ValueError('The registered ten sources per class and all five noisy images are required')
    return dict(status='verified',sources=len(sources),noisy_images=50*k,repetitions_per_image=repeats,
        paired_native_paths=len(left),native_pairing='full_reference_slots_v1',
        source_ids=sorted(sources),common_random_streams_across_images=True,
        paired_streams_do_not_mean_independent_images=True,full_stimulus_evaluation=False,goal_complete=False),list(left.values()),list(right.values())
