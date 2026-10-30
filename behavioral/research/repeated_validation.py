"""Full image coverage requires distinct native streams, not readout views."""
from __future__ import annotations
from collections import defaultdict


def validate_rows(rows,capsule,candidate,readout,*,repeats,neural_seed):
    if not 10<=repeats<=20 or neural_seed==1729:raise ValueError('Fresh native confirmation with at least ten repetitions required')
    expected={(split,index,repeat) for split in ('test_clean','test_noisy')
        for index in range(len(capsule.samples[split])) for repeat in range(repeats)}
    seen=set();streams=defaultdict(set);paths=set();selected=[]
    for row in rows:
        if row['phase']!='full_repeated_evaluation':continue
        key=row['split'],row['index'],row['repeat']
        if key not in expected or key in seen:raise ValueError('Missing, duplicated or out-of-plan image repetition')
        sample=capsule.samples[row['split']][row['index']]
        if any(row[p]!=sample[p] for p in ('source_id','label','noise_level')):raise ValueError('Image/class/noise alignment differs')
        if row['setting']!=candidate or row['candidate']!=candidate['id']:raise ValueError('A supposedly locked circuit changed during confirmation')
        if row['threshold_hz']!=readout['threshold_hz'] or row['readout_gate_fraction']!=readout['gate_fraction']:raise ValueError('The selected decision readout changed')
        path=row['physical_native_path']
        if row['native_seed']!=neural_seed or path['seed']!=neural_seed or path['version']!=1 or path['slot']!=row['slot'] or path['batch']!=row['batch']:
            raise ValueError('Actual native random path identity differs')
        if not 0<=row['slot']<20 or row['expected_slot']!=row['slot']:raise ValueError('Native slot/padding identity differs')
        physical=path['ref'],path['version'],path['batch'],path['slot'],path['seed']
        if physical in paths:raise ValueError('One physical native path was counted as multiple responses')
        stream=neural_seed,row['slot'];image=row['split'],row['index']
        if stream in streams[image]:raise ValueError('Repeated native stream for one stimulus; readout views are not independent repetitions')
        seen.add(key);paths.add(physical);streams[image].add(stream);selected.append(row)
    if seen!=expected or any(len(v)!=repeats for v in streams.values()):raise ValueError('Full clean/noisy repeated coverage is incomplete')
    return dict(status='verified',clean_images=len(capsule.samples['test_clean']),noisy_images=len(capsule.samples['test_noisy']),
        repetitions_per_image=repeats,native_data_paths=len(paths),fresh_native_seed=neural_seed,
        streams_per_stimulus=repeats,readout_views_counted_as_repetitions=False,
        common_random_streams_across_different_images=True),selected
