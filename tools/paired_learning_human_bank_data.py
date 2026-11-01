"""Load the1678-policy K3 extension without changing any historical1336 row.

SG/class-STDP paths are actual full-circuit observations, not synthetic
replicates. Technical background/preferred controls are recomputed per policy.
"""
from pathlib import Path
import numpy as np
from behavioral.pilot.common import read,sha
from behavioral.pilot.fitting import read_endpoints
from tools.control_image_human_bank_data import load_bank as load_base
from tools.build_paired_learning_human_bank import (SCHEMA,CASES,BASE_COUNT,NEW_COUNT,TOTAL_COUNT,
    BASE_MODELS,NEW_MODELS,checked_parent,checked_new_source)
from tools.build_control_image_human_bank import policy_specs,runtime_setting
from tools.build_frozen_case_human_bank import FIELDS
from tools.frozen_case_human_bank_data import check_arrays
from tools.build_coupling_readout_bank import assert_matched,stimulus_key
from tools.fit_sustained_readout_humans import derived_rows,control_report

ROOT=Path(__file__).resolve().parents[1]


def validate_header(m):
    if (m.get('schema')!=SCHEMA or m.get('status')!='derived' or m.get('task')!='3class'
            or m.get('base_view_count')!=BASE_COUNT or m.get('added_view_count')!=NEW_COUNT
            or m.get('added_views_per_model')!=57 or len(m.get('views',[]))!=TOTAL_COUNT
            or len(m.get('models',[]))!=BASE_MODELS+NEW_MODELS or len(m.get('new_models',[]))!=NEW_MODELS
            or m.get('rows_per_model')!=190 or m.get('neural_repeats_per_image')!=1
            or m.get('new_neural_trials')!=0 or m.get('new_simulations_during_derivation')!=0
            or m.get('additional_verified_native_paths')!=1140 or m.get('human_outcomes_used') is not False
            or m.get('human_fit_accepted') is not False or m.get('goal_complete') is not False
            or m.get('views_are_not_neural_repetitions') is not True):
        raise ValueError('Complete explicit K3/1678-policy adaptive R1 scope required')
    for field,path in [('base_bank_sha256',m['base_bank']),('base_review_sha256',m['base_review']),
                       ('outcomes_sha256',m['outcomes']),('physical_rows_sha256',m['physical_rows']),
                       ('hypothesis_sha256',m['hypothesis'])]:
        if sha(path)!=m[field]:raise ValueError('Changed paired bank source: '+field)
    for field,name in [('code_sha256','tools/build_paired_learning_human_bank.py'),
                       ('base_loader_sha256','tools/control_image_human_bank_data.py'),
                       ('readout_code_sha256','behavioral/research/gap_integral_readout.py'),
                       ('native_readout_sha256','decision/readout.py'),
                       ('collector_sha256','tools/collect_paired_learning_wang.py'),
                       ('parallel_verifier_sha256','tools/verify_paired_parallel_native.py'),
                       ('parent_reviewer_sha256','tools/review_control_image_humans.py')]:
        if sha(ROOT/name)!=m[field]:raise ValueError('Changed paired interpretation: '+name)


def check_prefix(m,base,arrays,physical):
    historical=read(base['physical_rows'])
    if (m['task']!=base['task'] or m['cohort_sha256']!=base['cohort_sha256']
            or m['rows_per_model']!=base['rows_per_model']
            or m['models'][:BASE_MODELS]!=base['models'] or m['models'][BASE_MODELS:]!=m['new_models']
            or m['views'][:BASE_COUNT]!=base['views']
            or any(m['components'].get(c)!=base['components'][c] or physical.get(c)!=historical[c]
                   for c in base['models'])):
        raise ValueError('A historical1336-policy model/row/readout changed')
    with np.load(base['outcomes'],allow_pickle=False) as old:
        if any(arrays[f].dtype!=old[f].dtype or arrays[f][:BASE_COUNT].tobytes()!=old[f].tobytes() for f in FIELDS):
            raise ValueError('Historical1336 outcomes must remain bit-for-bit identical')


def load_bank(path,human_root):
    path,human_root=Path(path).resolve(),Path(human_root).resolve();m=read(path);validate_header(m)
    base,parent=checked_parent(m['base_bank'],m['base_review'])
    if parent!=m['parent_review']:raise ValueError('Historical independently reviewed replay changed')
    loaded,human,natives,_,coverage=load_base(m['base_bank'],human_root)
    if loaded!=base:raise ValueError('Historical native/human bank identity changed')
    with np.load(m['outcomes'],allow_pickle=False) as a:arrays={f:a[f].copy() for f in a.files}
    check_arrays(arrays,TOTAL_COUNT,m['rows_per_model'],3);physical=read(m['physical_rows'])
    check_prefix(m,base,arrays,physical);assert_matched(physical)
    if set(physical)!=set(m['models']) or set(m['components'])!=set(m['models']):
        raise ValueError('Missing or extra paired physical candidate rows')
    expected=[];case_refs={}
    for case in CASES:
        names=[c for c in m['new_models'] if m['components'][c]['snn_case']==case]
        refs={m['components'][c]['proof'] for c in names}
        if len(names)!=3 or len(refs)!=1:raise ValueError('Three actual settings per SG/class-STDP case required')
        job,entry,_,binding=checked_new_source(next(iter(refs)),m['task'],base)
        if job['snn_case']!=case:raise ValueError('Paired learning arm was substituted')
        case_refs[case]=job['kernel_slug']
        if names!=[case+'__'+s['id'] for s in job['native_plan']['candidates']]:
            raise ValueError('Paired coordinate/gain order changed')
        canonical=[r for r in read_endpoints(entry['endpoint_path']) if r['threshold_hz']==25.]
        for candidate,name in zip(job['native_plan']['candidates'],names):
            setting=runtime_setting(job,candidate);component=m['components'][name]
            if (any(component.get(f)!=v for f,v in binding.items()) or component['setting']!=setting
                    or component['registered_candidate']!=candidate or component['snn_case']!=case
                    or component['snn_case_identity']!=job['snn_case_identity'] or component['views']!=57):
                raise ValueError('Paired SNN/mapping/physical source differs')
            actual=[dict(r,physical_native_path=dict(ref=job['kernel_slug'],version=1,batch=r['batch'],slot=r['slot'],seed=1729))
                    for r in canonical if r['setting']==setting]
            actual.sort(key=stimulus_key)
            if len(actual)!=190 or actual!=physical[name]:
                raise ValueError('Actual paired image/control/noise/label/slot paths changed')
            expected.extend(policy_specs(m['task'],name,case,setting))
    if len(set(case_refs.values()))!=2 or m['views'][BASE_COUNT:]!=expected:
        raise ValueError('All342 distinct paired policy/source views required')
    for i,spec in enumerate(m['views'][BASE_COUNT:],start=BASE_COUNT):
        if spec['rule']=='gap_integral_same_winner':
            missing=arrays['choice'][i]<0
            if any(not np.isnan(arrays[f][i,missing]).all() for f in ('neural_latency_ms','confidence_rate_gap_hz')):
                raise ValueError('Missing paired responses cannot receive fabricated report inputs')
    ids=[i for i,r in enumerate(physical['reference']) if r['noise_level']>0]
    small={f:a[:,ids] for f,a in arrays.items()}
    controls=control_report(physical['reference'],arrays,m['views'],3)
    for v,spec in enumerate(m['views'][BASE_COUNT:],start=BASE_COUNT):
        rows=derived_rows([physical[spec['physical_candidate']][i] for i in ids],small,v)
        for row in rows:
            row.update(readout_id=spec['readout_id'],threshold_hz=spec['threshold_hz'],readout_rule=spec['rule'],
                readout_gate_fraction=spec['gate_fraction'],readout_dwell_ms=spec['dwell_ms'],readout_margin_hz=spec['margin_hz'],
                snn_case=spec['snn_case'],snn_case_identity=m['components'][spec['physical_candidate']]['snn_case_identity'])
            if 'area_hz_s' in spec:row['readout_area_hz_s']=spec['area_hz_s']
        natives[v]=rows
    coverage=dict(coverage,physical_candidates=30,readout_views=TOTAL_COUNT,base_readout_views=BASE_COUNT,
        paired_learning_views=NEW_COUNT,paired_learning_native_paths=m['additional_verified_native_paths'],
        new_simulations_during_derivation=0,
        note='Adaptive internal K3/R1 screen on the same noisy sources: historical1336 policies preserved plus SG/class-modulated-STDP x3 actual full-Wang settings x57 policies. SNN/mapping nomination used visual TRAIN only. All20-subject source/subject nested human CV remains internal; no full-stimulus or independent final acceptance.')
    return m,human,natives,controls,coverage
