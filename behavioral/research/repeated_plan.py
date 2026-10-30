"""Complete noisy/clean evaluation with distinct native RNG slots per image.

The native executable resets its documented seed for every isolated batch.
Moving an image through distinct replica slots supplies distinct native paths;
keeping placement identical between competing circuits supplies paired streams.
No Sobol report-layer integration point is counted as a neural repetition.
"""
from __future__ import annotations
import hashlib
import numpy as np
from behavioral.pilot.common import fingerprint
from behavioral.pilot.protocol import contrast
from decision.extended import ExtendedCircuit


def make_repeated_plan(capsule,task,candidate,*,repeats=10,shard_index=0,shard_count=1,neural_seed=20261031):
    if not 10<=repeats<=20:raise ValueError('Ten to twenty distinct native replica slots per stimulus required')
    if not 1<=shard_count<=20 or not 0<=shard_index<shard_count:raise ValueError('Invalid explicit native shard')
    if not isinstance(neural_seed,int) or not 0<=neural_seed<2**32 or neural_seed==1729:raise ValueError('Confirmation must use an explicit fresh native seed')
    k=int(task[0]);name=candidate['evidence_case']
    if len(capsule.classes)!=k or name not in capsule.cases or candidate['window_ms'] not in (250,500,1000,1500) or candidate['contrast'] not in (1,1.5,2,3):raise ValueError('Invalid locked evaluation setting')
    setting=dict(candidate,circuit=ExtendedCircuit.from_dict(candidate['circuit']).to_dict(),mapping_sha256=capsule.cases[name]['mapping_sha256'])
    gain=capsule.gain_hz(name,candidate['gain'])
    if not np.isfinite(gain) or gain<=0:raise ValueError('Positive global sensory gain required')
    items=[]
    for split,expected in (('test_clean',36*k),('test_noisy',180*k)):
        rows=capsule.samples[split]
        if len(rows)!=expected:raise ValueError('Full original clean/noisy coverage required')
        for index,row in enumerate(rows):
            item=dict(split=split,index=index,source_id=row['source_id'],label=row['label'],noise_level=row['noise_level'],role='full_repeated_evaluation')
            e=contrast(capsule.evidence(name,item)[None],candidate['contrast'])
            if e.max()*gain*.0001>1:raise ValueError('Evaluation sensory rate exceeds native Poisson domain')
            items.append(item)
    # Image identity alone sets placement. TEST labels and human observations
    # never set order, repeat count, settings, neural stream or padding.
    items.sort(key=lambda r:hashlib.sha256(('0|full-repeated|'+r['split']+'|'+r['source_id']+'|'+format(r['noise_level'],'.12g')).encode()).hexdigest())
    batches=[]
    def add(values,phase,**extra):
        batches.append(dict(index=len(batches),items=values,setting=setting,phase=phase,**extra))
    add([dict(control='background',source_id='control/background',label=-1,noise_level=0.,repeat=s) for s in range(20)],'background_control')
    add([dict(control='equal' if s%(k+1)==0 else 'preferred',preferred=s%(k+1)-1,source_id=f'control/{s%(k+1)-1}',label=-1,noise_level=0.,repeat=s//(k+1)) for s in range(20)],'rotating_control')
    global_index=0
    for repeat in range(repeats):
        for start in range(0,len(items),20):
            if global_index%shard_count==shard_index:
                slots=[None]*20
                for offset,item in enumerate(items[start:start+20]):
                    slot=(offset+repeat)%20;slots[slot]=dict(item,repeat=repeat,expected_slot=slot)
                add(slots,'full_repeated_evaluation',global_batch_index=global_index)
            global_index+=1
    result=dict(schema='human_pilot_native_plan_v1',task=task,stage='robust_full_repeated',seed=1729,neural_seed=neural_seed,batch_size=20,batches=batches,
        candidates=[candidate],human_outcomes_included=False,independent_final_test=False,sensory_kind='prepared_evidence_capsule',
        coverage=dict(test_clean_images=36*k,test_noisy_images=180*k,native_repeats_per_image=repeats,shard_index=shard_index,shard_count=shard_count,
            full_data_batches=global_index,shard_data_batches=len(batches)-2,shard_native_trials=sum(i is not None for b in batches[2:] for i in b['items'])),
        native_random_policy=f'Twenty independent native replica slots, fresh seed{neural_seed}; image repeat r rotates its base slot by r, so all repeats use distinct native streams. Identical placements pair competing circuits. Control streams repeated across shards are not additional independent controls.',
        control_paths_reused_across_shards=True)
    result['plan_sha256']=fingerprint(result);return result
