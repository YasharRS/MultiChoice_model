"""Explicit counter-model endpoint adapter; never impersonates native Wang."""
from pathlib import Path
import math
from behavioral.pilot.common import read,sha
from tools.fit_wang_bo_observers import checked_inputs as original_inputs
from tools.fit_pooled_observation import read_native

ROOT=Path(__file__).resolve().parents[1]

def bind(path):return dict(path=str(Path(path).resolve()),sha256=sha(path))

def bound(value):
    if bind(value['path'])!=value:raise ValueError('Frozen counter/report input changed')
    return read(value['path'])

def validate_rows(rows,ids,samples,k,item,meta):
    expected={(i,r) for i in ids for r in (0,1,2)};seen=set();positions={i:n for n,i in enumerate(ids)}
    for row in rows:
        key=row['index'],row['repeat']
        if key not in expected or key in seen:raise ValueError('Missing/duplicate counter repetition')
        seen.add(key);i,r=key
        if (row.get('full_native_Wang') is not False or row.get('model')!='independent_Bernoulli_race_control'
                or 'physical_native_path' in row or row['candidate']!=item['id'] or row['setting']!=item['setting']
                or row['CPU_stream_template_sha256']!=meta['stream_template']['sha256']
                or any(row[n]!=samples[i][n] for n in ('source_id','label','noise_level'))
                or row['slot']!=meta['slots'][positions[i]][r]):raise ValueError('Counter identity/sample/stream alignment changed')
        choice,tie,timeout=row['choice'],row['tie'],row['timeout']
        if (type(choice) is not int or not -1<=choice<k or type(tie) is not bool or type(timeout) is not bool
                or int(choice>=0)+int(tie)+int(timeout)!=1):raise ValueError('Overlapping/invented counter response')
        if choice<0:
            if row['L_s'] is not None or row['gap_hz'] is not None:raise ValueError('Unresolved response got invented time/confidence')
        elif (row['L_s'] is None or row['gap_hz'] is None or not math.isfinite(row['L_s'])
                or not math.isfinite(row['gap_hz']) or not 0<=row['L_s']<=1. or row['gap_hz']<0):
            raise ValueError('Counter latency/gap domain changed')
    if seen!=expected:raise ValueError('Incomplete counter R3 coverage')

def checked_inputs(reg,task):
    obs=bound(reg['observation_registration']);protocol,ids,samples,_=original_inputs(obs,task)
    proof=bound(reg['counter_bank_review']);bank=bound(reg['counter_bank'])
    if (proof['status']!='verified' or proof['schema']!='independent_simpler_counter_bank_verification_v29'
            or proof['bank']!=reg['counter_bank'] or proof['held_outcomes_used']
            or proof['counter_paths_replayed']!=10080 or bank['new_Wang_paths']!=0):
        raise ValueError('Independent scalar counter replay required')
    meta=bound(next(b for b in bank['tasks'] if Path(b['path']).parent.name==task))
    goal=bound(reg['goal'])['tasks'][task]
    if (meta['full_native_Wang'] is not False or meta['image_indices']!=ids
            or meta['samples']!=[samples[i] for i in ids] or meta['checkpoint_sha256']!=goal['identity']['checkpoint_sha256']):
        raise ValueError('Frozen same-support counter task differs')
    if sha(meta['stream_template']['path'])!=meta['stream_template']['sha256']:raise ValueError('Counter stream template changed')
    arms={}
    for item in meta['candidates']:
        if item['endpoint'] is None:
            if item['status']!='invalid_model_domain_preserved':raise ValueError('Unexplained missing counter endpoint')
            arms[item['id']]=dict(eligible=False,setting=item['setting']);continue
        if not any(x['task']==task and x['candidate']==item['id'] and x['endpoint']==item['endpoint'] and x['status']=='verified_scalar_event_replay' for x in proof['checked']):
            raise ValueError('Counter candidate lacks independent replay')
        if bind(item['endpoint']['path'])!=item['endpoint']:raise ValueError('Counter endpoint changed')
        rows=read_native(item['endpoint']['path']);validate_rows(rows,ids,samples,int(task[0]),item,meta)
        arms[item['id']]=dict(eligible=True,rows=rows,setting=item['setting'],endpoint=item['endpoint'])
    if set(arms)!={f'race-init-{i:02d}' for i in range(8)}:raise ValueError('Original eight counter initial settings required')
    return protocol,ids,samples,arms
