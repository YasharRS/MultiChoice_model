"""Validate internal subset repetitions without certifying full evaluation."""
from __future__ import annotations
from collections import defaultdict
from behavioral.pilot.common import fingerprint


def validate_subset_rows(rows,capsule,candidate,readout,coverage,*,neural_seed):
    repeats=coverage['native_repeats_per_image'];indices=coverage['selected_noisy_indices']
    sources=set(coverage['source_ids'])
    if coverage['scope']!='internal_noisy_search_subset' or coverage['full_evaluation'] is not False:
        raise ValueError('Explicit internal subset scope required')
    if (not 10<=repeats<=20 or neural_seed==1729 or
            coverage['source_ids_sha256']!=fingerprint(sorted(sources)) or
            len(indices)!=coverage['selected_noisy_images']):
        raise ValueError('Invalid repeated subset provenance')
    expected_indices=[i for i,r in enumerate(capsule.samples['test_noisy'])
                      if r['source_id'] in sources]
    if indices!=expected_indices:raise ValueError('Registered subset differs from source images')
    expected={(i,r) for i in indices for r in range(repeats)}
    pairing=coverage.get('native_pairing','packed_subset_v1')
    if pairing not in ('packed_subset_v1','full_reference_slots_v1'):
        raise ValueError('Unknown native pairing protocol')
    full_slots={}
    if pairing=='full_reference_slots_v1':
        from .repeated_plan import make_repeated_plan
        full=make_repeated_plan(capsule,str(len(capsule.classes))+'class',candidate,repeats=repeats,neural_seed=neural_seed)
        full_slots={(item['index'],item['repeat']):slot for batch in full['batches'][2:]
                    for slot,item in enumerate(batch['items']) if item is not None and item['split']=='test_noisy'}
    seen=set();streams=defaultdict(set);paths=set();selected=[]
    for row in rows:
        if row['phase']!='subset_repeated_evaluation':continue
        key=row['index'],row['repeat']
        if row['split']!='test_noisy' or key not in expected or key in seen:
            raise ValueError('Missing, duplicated or unexpected subset image repetition')
        sample=capsule.samples['test_noisy'][row['index']]
        if any(row[p]!=sample[p] for p in ('source_id','label','noise_level')):
            raise ValueError('Subset image/class/noise alignment differs')
        if row['setting']!=candidate or row['candidate']!=candidate['id']:
            raise ValueError('Locked subset circuit changed')
        if row['threshold_hz']!=readout['threshold_hz'] or row['readout_gate_fraction']!=readout['gate_fraction']:
            raise ValueError('Locked subset decision readout changed')
        path=row['physical_native_path']
        if (row['native_seed']!=neural_seed or path['seed']!=neural_seed or
                path['version']!=1 or path['slot']!=row['slot'] or path['batch']!=row['batch'] or
                not 0<=row['slot']<20 or row['expected_slot']!=row['slot']):
            raise ValueError('Actual subset native path identity differs')
        physical=path['ref'],path['version'],path['batch'],path['slot'],path['seed']
        stream=neural_seed,row['slot']
        if full_slots and full_slots[key]!=row['slot']:
            raise ValueError('Paired subset changed the full-reference native stream')
        if physical in paths or stream in streams[row['index']]:
            raise ValueError('A neural stream or readout view was reused as a repetition')
        seen.add(key);paths.add(physical);streams[row['index']].add(stream);selected.append(row)
    if seen!=expected or any(len(v)!=repeats for v in streams.values()):
        raise ValueError('Registered noisy subset repeated coverage is incomplete')
    result=dict(status='verified',scope='internal_noisy_search_subset',full_evaluation=False,
        noisy_images=len(indices),clean_images=0,repetitions_per_image=repeats,
        fresh_native_seed=neural_seed,native_data_paths=len(paths),
        streams_per_stimulus=repeats,readout_views_counted_as_repetitions=False,
        common_random_streams_across_different_images=True,goal_complete=False)
    if pairing!='packed_subset_v1':result['native_pairing']=pairing
    return result,selected
