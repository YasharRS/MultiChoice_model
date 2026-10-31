"""Fresh neural repetitions on a locked search subset, never full evaluation.

This diagnostic separates native sampling variability from a circuit mismatch.
The full-coverage planner and its acceptance checks remain unchanged. Every
chosen source retains all five original noisy images; no human response or TEST
label chooses a source, its slot, or its random stream here.
"""
from __future__ import annotations
from copy import deepcopy
from collections import Counter
from behavioral.pilot.common import fingerprint
from .repeated_plan import make_repeated_plan


def make_subset_plan(capsule,task,candidate,source_ids,*,repeats=10,
                     shard_index=0,shard_count=1,neural_seed=20261101,pairing='packed_subset_v1'):
    if pairing not in ('packed_subset_v1','full_reference_slots_v1'):
        raise ValueError('Explicit registered native stream pairing required')
    source_ids=list(source_ids)
    if not source_ids or len(source_ids)!=len(set(source_ids)):
        raise ValueError('An explicit nonduplicated source subset is required')
    if not 1<=shard_count<=20 or not 0<=shard_index<shard_count:
        raise ValueError('Invalid subset shard')
    sources=set(source_ids);samples=capsule.samples['test_noisy']
    indices=[i for i,row in enumerate(samples) if row['source_id'] in sources]
    counts=Counter(samples[i]['source_id'] for i in indices)
    levels={samples[i]['noise_level'] for i in indices}
    if set(counts)!=sources or set(counts.values())!={5} or len(levels)!=5 or 0. in levels:
        raise ValueError('Every chosen source must retain all five original noise levels')
    for source in sources:
        if {samples[i]['noise_level'] for i in indices if samples[i]['source_id']==source}!=levels:
            raise ValueError('Noise levels are incomplete for a subset source')
    # Reuse the full plan's validation, deterministic identity ordering and
    # controls. Pack the selected images before repetition to avoid spending
    # almost full-evaluation time on mostly padded subset batches. This is a
    # fresh stream experiment; it does not claim to reuse old search paths.
    full=make_repeated_plan(capsule,task,candidate,repeats=repeats,
                           shard_count=1,neural_seed=neural_seed)
    selected=[deepcopy(item) for b in full['batches'][2:] for item in b['items']
              if item is not None and item['repeat']==0 and item['split']=='test_noisy'
              and item['source_id'] in sources]
    # Restore full-plan identity ordering after its replica-slot representation.
    import hashlib
    selected.sort(key=lambda r:hashlib.sha256(('0|full-repeated|'+r['split']+'|'+r['source_id']+'|'+format(r['noise_level'],'.12g')).encode()).hexdigest())
    groups=[list(enumerate(selected[start:start+20])) for start in range(0,len(selected),20)]
    if pairing=='full_reference_slots_v1':
        # Keep each image's full-evaluation base slot. Pack only images with
        # different base slots together; grouping changes neither native RNG
        # stream nor model input. This allows an honest paired comparison
        # against the independently executed full reference, without running
        # that reference again or treating its readout views as new trials.
        buckets={s:[] for s in range(20)}
        for item in selected:buckets[item['expected_slot']].append(item)
        groups=[[(slot,items[j]) for slot,items in buckets.items() if j<len(items)]
                for j in range(max(map(len,buckets.values())))]
    batches=deepcopy(full['batches'][:2]);global_index=0
    for repeat in range(repeats):
        for group in groups:
            if global_index%shard_count==shard_index:
                values=[None]*20
                for offset,item in group:
                    slot=(offset+repeat)%20
                    values[slot]=dict(item,repeat=repeat,expected_slot=slot,
                                      role='subset_repeated_evaluation')
                batches.append(dict(index=len(batches),items=values,
                    setting=deepcopy(full['batches'][0]['setting']),
                    phase='subset_repeated_evaluation',global_batch_index=global_index))
            global_index+=1
    result=deepcopy(full)
    result.update(stage='robust_subset_repeated',batches=batches,
        coverage=dict(scope='internal_noisy_search_subset',full_evaluation=False,
            source_ids=sorted(sources),source_ids_sha256=fingerprint(sorted(sources)),
            selected_noisy_indices=indices,selected_noisy_images=len(indices),
            noise_levels=sorted(levels),native_repeats_per_image=repeats,
            shard_index=shard_index,shard_count=shard_count,
            subset_data_batches=global_index,shard_data_batches=len(batches)-2,
            shard_native_trials=sum(i is not None for b in batches[2:] for i in b['items'])),
        confirmation_scope='Sampling diagnostic on a predeclared search subset; not complete noisy/clean TEST coverage.',
        full_human_fit_acceptance_met=False)
    if pairing!='packed_subset_v1':result['coverage']['native_pairing']=pairing
    result.pop('plan_sha256');result['plan_sha256']=fingerprint(result)
    return result
