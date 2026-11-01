"""One fresh native path per presented image for a locked trained model.

This is a full-stimulus R1 diagnostic, never an R10 confirmation. Human
outcomes do not determine image order, slot, stream, input or readout policy.
"""
from __future__ import annotations
from copy import deepcopy
import hashlib

import numpy as np

from behavioral.pilot.common import fingerprint
from behavioral.pilot.protocol import contrast
from behavioral.research.case_locked_readout import require_row_policy, validate_policy
from decision.extended import ExtendedCircuit

STAGE = 'robust_locked_full_pilot'
NATIVE_SEED = 2026110101


def make_plan(capsule, task, candidate, *, neural_seed=NATIVE_SEED):
    k = int(task[0])
    if (task not in ('3class', '4class') or len(capsule.classes) != k
            or type(neural_seed) is not int or not 0 <= neural_seed < 2**32
            or neural_seed in (1729, 20261031, 20261101)):
        raise ValueError('Exact task and fresh unsigned32 native seed required')
    setting = deepcopy(candidate)
    name = setting['evidence_case']
    if (name not in capsule.cases or setting['window_ms'] not in (250,500,1000,1500)
            or setting['contrast'] not in (1,1.5,2,3)
            or setting['mapping_sha256'] != capsule.cases[name]['mapping_sha256']
            or setting['circuit'] != ExtendedCircuit().to_dict()):
        raise ValueError('Locked connector and original full Wang circuit required')
    samples = capsule.samples['test_noisy']
    if len(samples) != 180*k:
        raise ValueError('Every original human-presented noisy image required')
    gain = capsule.gain_hz(name, setting['gain'])
    if not np.isfinite(gain) or gain <= 0:
        raise ValueError('One finite positive task-wide sensory gain required')
    items = []
    for index, row in enumerate(samples):
        item = dict(split='test_noisy',index=index,source_id=row['source_id'],
                    label=row['label'],noise_level=row['noise_level'],repeat=0,
                    role='full_locked_noisy_pilot')
        e = contrast(capsule.evidence(name,item)[None],setting['contrast'])
        if not np.isfinite(e).all() or np.any(e < 0) or e.max()*gain*.0001 > 1:
            raise ValueError('Input outside nonnegative native Poisson domain')
        items.append(item)
    sources = {r['source_id'] for r in items}
    expected = {(source, noise) for source in sources for noise in (.68,.74,.8,.86,.92)}
    if len(sources) != 36*k or {(r['source_id'],r['noise_level']) for r in items} != expected:
        raise ValueError('Complete source/noise alignment required')
    items.sort(key=lambda r:hashlib.sha256(('seed0|locked-full-pilot|'+r['source_id']+'|'+
                    format(r['noise_level'],'.12g')).encode()).hexdigest())
    batches = []
    def add(values,phase):
        batches.append(dict(index=len(batches),items=values,setting=deepcopy(setting),phase=phase))
    add([dict(control='background',source_id='control/background',label=-1,
              noise_level=0.,repeat=s) for s in range(20)],'background_control')
    add([dict(control='equal' if s%(k+1)==0 else 'preferred',preferred=s%(k+1)-1,
              source_id=f'control/{s%(k+1)-1}',label=-1,noise_level=0.,repeat=s//(k+1))
         for s in range(20)],'rotating_control')
    for start in range(0,len(items),20):
        values=[dict(item,expected_slot=slot) for slot,item in enumerate(items[start:start+20])]
        add(values+[None]*(20-len(values)),'locked_noisy_evaluation')
    result = dict(schema='human_pilot_native_plan_v1',task=task,stage=STAGE,seed=1729,
        neural_seed=neural_seed,batch_size=20,batches=batches,candidates=[deepcopy(setting)],
        human_outcomes_included=False,independent_final_test=False,
        sensory_kind='prepared_evidence_capsule',
        coverage=dict(scope='all_presented_noisy_R1',noisy_images=180*k,source_images=36*k,
            clean_images_simulated=0,native_repeats_per_image=1,native_data_paths=180*k,
            full_presented_stimulus_coverage=True,final_R10_confirmation=False),
        native_random_policy='Fresh seed and20 independent replica slots; no reused stream within an image. Different images reuse slot streams. Not precise per-image probabilities.',
        goal_complete=False)
    result['plan_sha256']=fingerprint(result)
    return result


def reconstruct_plan(job,capsule):
    if (job.get('recurrent_fitting') is not False or job.get('snn_training') is not False
            or job['native_plan']['stage'] != STAGE or job['native_seed'] != NATIVE_SEED
            or job.get('full_pilot') is not True):
        raise ValueError('Explicit fixed-model R1 pilot identity required')
    validate_policy(job['decision_readout'])
    candidate = job['native_plan']['candidates']
    if len(candidate)!=1:
        raise ValueError('One locked candidate; no search')
    result=make_plan(capsule,job['tasks'][0],candidate[0],neural_seed=job['native_seed'])
    if job['native_plan'] != result:
        raise ValueError('Registered full image/slot plan changed')
    return result


def validate_rows(rows, capsule, candidate, policy, *, neural_seed=NATIVE_SEED):
    validate_policy(policy)
    expected=set(range(len(capsule.samples['test_noisy'])))
    seen=set();paths=set()
    for row in rows:
        if row['phase']!='locked_noisy_evaluation':
            continue
        index=row['index']
        if row['split']!='test_noisy' or index not in expected or index in seen or row['repeat']!=0:
            raise ValueError('Missing, duplicated or unregistered R1 image')
        sample=capsule.samples['test_noisy'][index]
        if any(row[key]!=sample[key] for key in ('source_id','label','noise_level')):
            raise ValueError('Image/label/noise alignment changed')
        if row['setting']!=candidate or row['candidate']!=candidate['id']:
            raise ValueError('Locked model changed')
        require_row_policy(row,policy)
        p=row['physical_native_path']
        if (row['native_seed']!=neural_seed or p['seed']!=neural_seed or p['version']!=1
                or row['slot']!=row['expected_slot'] or p['slot']!=row['slot']
                or p['batch']!=row['batch'] or not 0<=row['slot']<20):
            raise ValueError('Actual native stream/slot differs')
        path=(p['ref'],p['version'],p['batch'],p['slot'],p['seed'])
        if path in paths:
            raise ValueError('One physical native path counted twice')
        seen.add(index);paths.add(path)
    if seen!=expected:
        raise ValueError('Full human-presented stimulus coverage incomplete')
    return dict(status='verified',noisy_images=len(seen),native_data_paths=len(paths),
                native_repeats_per_image=1,full_presented_stimulus_coverage=True,
                final_R10_confirmation=False,goal_complete=False)


def runtime_overlay(intrinsic, connector):
    """Extend only stage guards and use the existing exact gated-policy helper."""
    original="('robust_full_repeated','robust_subset_repeated')"
    revised="('robust_full_repeated','robust_subset_repeated','"+STAGE+"')"
    if intrinsic.count(original)!=2 or connector.count(original)!=2:
        raise ValueError('Unexpected immutable executor stage guards')
    anchor='from .locked_readout import apply_policy'
    legacy_import='from .gated_readout import gated_readout'
    legacy_call="selected=gated_readout(rates,t,threshold_hz=readout_spec['threshold_hz'],window_ms=setting['window_ms'],gate_fraction=readout_spec['gate_fraction'])"
    new_import='from .case_locked_readout import apply_policy'
    new_call="selected=apply_policy(rates,t,readout_spec,window_ms=setting['window_ms'])"
    legacy=connector.count(legacy_import)==1 and connector.count(legacy_call)==1
    if not legacy and connector.count(anchor)!=1:
        raise ValueError('Unexpected selected-readout dispatcher')
    changed_intrinsic=intrinsic.replace(original,revised)
    changed_connector=connector.replace(original,revised)
    if legacy:
        changed_connector=changed_connector.replace(legacy_import,new_import).replace(legacy_call,new_call)
    else:
        changed_connector=changed_connector.replace(anchor,new_import)
    # A measured first-image forecast is a scheduling guard, not a model change.
    at="times.append(time.monotonic()-tick)"
    if changed_connector.count(at)!=1:
        raise ValueError('Unexpected batch timing checkpoint')
    forecast=at+"\n            if batch['phase']=='locked_noisy_evaluation' and len(times)==3:\n                forecast=(len(plan['batches'])-len(times))*times[-1]*1.25\n                result['measured_remaining_forecast_seconds']=forecast\n                if forecast>payload['work_deadline']-time.monotonic():raise TimeoutError('Measured batch forecast exceeds retained work budget')"
    changed_connector=changed_connector.replace(at,forecast)
    if changed_intrinsic.replace(revised,original)!=intrinsic:
        raise ValueError('Executor change escaped its declared guard')
    restored=changed_connector.replace(forecast,at).replace(revised,original)
    if legacy:
        restored=restored.replace(new_import,legacy_import).replace(new_call,legacy_call)
    else:
        restored=restored.replace(new_import,anchor)
    if restored!=connector:
        raise ValueError('Native evaluator changed outside declared scheduling/readout adaptation')
    compile(changed_intrinsic,'intrinsic_gpu.py','exec')
    compile(changed_connector,'connector_gpu.py','exec')
    return changed_intrinsic,changed_connector
