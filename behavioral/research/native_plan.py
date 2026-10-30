"""Full noisy-image native plans for the original frozen SNN checkpoints."""
from __future__ import annotations
import math
import numpy as np
from behavioral.pilot.common import fingerprint,NOISES


def full_noisy_plan(cohort,data,task,stage='frozen_full_noisy',selected=None):
    """Human observations/roles are deliberately unused; labels only audit alignment."""
    if stage!='frozen_full_noisy' or not selected or len(selected)!=1:
        raise ValueError('Require one locked full-noisy input setting')
    k=int(task[0]);rows=data['samples']['test_noisy'];expected=540 if k==3 else 720
    if k not in (3,4) or len(rows)!=expected or len(data['classes'])!=k:
        raise ValueError('Full original noisy TEST coverage required')
    seen=set()
    for row in rows:
        key=(row['source_id'],row['noise_level'])
        if key in seen or row['noise_level'] not in NOISES or not 0<=row['label']<k:
            raise ValueError('Duplicate, invalid class or unexpected noise')
        seen.add(key)
    for label in range(k):
        for noise in NOISES:
            if sum(r['label']==label and r['noise_level']==noise for r in rows)!=36:
                raise ValueError('Require 36 source images/class/noise')
    sources={r['source_id'] for r in rows}
    if len(sources)!=36*k or any(sum(r['source_id']==s for r in rows)!=5 for s in sources):
        raise ValueError('Every source requires all five noise levels')
    setting=dict(selected[0])
    if (not np.isfinite([setting['gain'],setting['contrast'],setting['window_ms']]).all()
        or setting['gain']<=0 or setting['contrast'] not in (1.,2.) or setting['window_ms'] not in (500.,1000.)):
        raise ValueError('Input outside the validated frozen-bank domain')
    order=np.random.default_rng(0).permutation(len(rows));items=[]
    for index in order:
        row=rows[index]
        items.append(dict(split='test_noisy',index=int(index),source_id=row['source_id'],label=row['label'],
                          role='pooled_full_diagnostic',repeat=0,noise_level=row['noise_level']))
    batches=[]
    for start in range(0,len(items),20):
        part=items[start:start+20]
        batches.append(dict(index=len(batches),items=part+[None]*(20-len(part)),setting=setting,phase=stage))
    assert len(batches)==math.ceil(expected/20)
    result=dict(schema='human_pilot_native_plan_v1',task=task,stage=stage,seed=1729,batch_size=20,batches=batches,
        human_outcomes_included=False,native_random_policy='independent slots; fixed native seed; CRN across replayed settings',
        coverage=dict(test_noisy=expected,sources=36*k,noises=list(NOISES),native_repeats_per_image=1),
        independent_final_test=False)
    result['plan_sha256']=fingerprint(result)
    return result
