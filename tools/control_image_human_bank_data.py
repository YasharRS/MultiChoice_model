"""Load1336 source-bound policies while preserving the original880 bank.

New controls are evaluated for every derived policy. A qualifying instantaneous
threshold does not automatically qualify a gated or integral human candidate.
"""
from pathlib import Path
import numpy as np
from behavioral.pilot.common import read,sha
from behavioral.pilot.fitting import read_endpoints
from tools.gap_integral_human_bank_data import load_bank as load_base
from tools.build_control_image_human_bank import (SCHEMA,BASE_COUNT,NEW_COUNT,TOTAL_COUNT,
    checked_new_source,policy_specs,runtime_setting)
from tools.build_frozen_case_human_bank import FIELDS
from tools.build_gap_integral_human_bank import compare_arrays
from tools.frozen_case_human_bank_data import check_arrays
from tools.build_coupling_readout_bank import assert_matched,stimulus_key
from tools.fit_sustained_readout_humans import derived_rows,control_report

ROOT=Path(__file__).resolve().parents[1]


def validate_header(m):
    if (m.get('schema')!=SCHEMA or m.get('status')!='derived' or m.get('task') not in ('3class','4class')
            or m.get('base_view_count')!=BASE_COUNT or m.get('added_view_count')!=NEW_COUNT
            or m.get('added_views_per_model')!=57 or len(m.get('views',[]))!=TOTAL_COUNT
            or len(m.get('models',[]))!=24 or len(m.get('new_models',[]))!=8
            or m.get('neural_repeats_per_image')!=1 or m.get('new_neural_trials')!=0
            or m.get('new_simulations_during_derivation')!=0
            or m.get('additional_verified_native_paths')!=8*(50*int(m.get('task','0')[0])+40)
            or m.get('human_outcomes_used') is not False or m.get('human_fit_accepted') is not False
            or m.get('goal_complete') is not False or m.get('views_are_not_neural_repetitions') is not True):
        raise ValueError('Complete explicit1336-policy internalR1 scope required')
    for field,path in [('base_bank_sha256',m['base_bank']),('outcomes_sha256',m['outcomes']),
                       ('physical_rows_sha256',m['physical_rows']),('hypothesis_sha256',m['hypothesis'])]:
        if sha(path)!=m[field]:raise ValueError('Changed bank source: '+field)
    for field,name in [('code_sha256','tools/build_control_image_human_bank.py'),
                       ('base_loader_sha256','tools/gap_integral_human_bank_data.py'),
                       ('readout_code_sha256','behavioral/research/gap_integral_readout.py'),
                       ('native_readout_sha256','decision/readout.py'),
                       ('collector_sha256','tools/collect_case_control_images.py')]:
        if sha(ROOT/name)!=m[field]:raise ValueError('Changed bound interpretation: '+name)


def check_prefix(m,base,arrays,physical):
    old_rows=read(base['physical_rows'])
    if (m['task']!=base['task'] or m['cohort_sha256']!=base['cohort_sha256']
            or m['rows_per_model']!=base['rows_per_model']
            or m['models'][:16]!=base['models'] or m['models'][16:]!=m['new_models']
            or m['views'][:BASE_COUNT]!=base['views']
            or any(m['components'].get(c)!=base['components'][c] or physical.get(c)!=old_rows[c]
                   for c in base['models'])):
        raise ValueError('An original physical model/row/policy changed')
    with np.load(base['outcomes'],allow_pickle=False) as old:
        if any(arrays[f].dtype!=old[f].dtype or arrays[f][:BASE_COUNT].tobytes()!=old[f].tobytes() for f in FIELDS):
            raise ValueError('Original880 outputs must remain bit-for-bit identical')


def load_bank(path,human_root):
    path,human_root=Path(path).resolve(),Path(human_root).resolve();m=read(path);validate_header(m)
    base,human,natives,_,coverage=load_base(m['base_bank'],human_root);k=int(m['task'][0])
    with np.load(m['outcomes'],allow_pickle=False) as a:arrays={f:a[f].copy() for f in a.files}
    check_arrays(arrays,TOTAL_COUNT,m['rows_per_model'],k);physical=read(m['physical_rows'])
    check_prefix(m,base,arrays,physical);assert_matched(physical)
    if set(physical)!=set(m['models']) or set(m['components'])!=set(m['models']):
        raise ValueError('Missing or extra physical candidate rows')
    replay=m['base_replay'];prior=read(replay['manifest'])
    if (sha(replay['manifest'])!=replay['manifest_sha256']
            or replay.get('original_models_replayed')!=16 or replay.get('original_views_replayed')!=880
            or replay.get('physical_rows_exact') is not True or replay.get('new_simulations_during_replay')!=0
            or prior['models']!=base['models'] or prior['views']!=base['views']
            or read(prior['physical_rows'])!=read(base['physical_rows'])
            or sha(prior['outcomes'])!=prior['outcomes_sha256']
            or compare_arrays(base['outcomes'],prior['outcomes'])!=replay['max_absolute_errors']):
        raise ValueError('Original880 numerical replay changed')
    expected=[];source_cache={};case_sources={}
    for case in ('original','trained'):
        names=[c for c in m['new_models'] if m['components'][c]['snn_case']==case]
        if len(names)!=4:raise ValueError('Exactlyfour actual new settings per original/trained SNN required')
        refs={m['components'][c]['proof'] for c in names}
        if len(refs)!=1:raise ValueError('One actual source per new SNN case required')
        proof=next(iter(refs));source_cache[proof]=checked_new_source(proof,m['task'],base)
        job,entry,_,binding=source_cache[proof];case_sources[case]=job['kernel_slug']
        expected_names=[case+'__'+s['id'] for s in job['native_plan']['candidates']]
        if names!=expected_names:raise ValueError('New native coordinate/gain order changed')
        canonical=[r for r in read_endpoints(entry['endpoint_path']) if r['threshold_hz']==25.]
        for candidate,name in zip(job['native_plan']['candidates'],names):
            setting=runtime_setting(job,candidate)
            component=m['components'][name]
            if (any(component.get(f)!=v for f,v in binding.items()) or component['setting']!=setting
                    or component.get('registered_candidate')!=candidate
                    or component['snn_case_identity']!=job['snn_case_identity'] or component['views']!=57):
                raise ValueError('New SNN/mapping/source/physical identity differs')
            actual=[dict(r,physical_native_path=dict(ref=job['kernel_slug'],version=1,batch=r['batch'],slot=r['slot'],seed=1729))
                    for r in canonical if r['setting']==setting]
            actual.sort(key=stimulus_key)
            if len(actual)!=50*k+40 or actual!=physical[name]:
                raise ValueError('Actual image/control/noise/label/native-slot paths changed')
            expected.extend(policy_specs(m['task'],name,case,setting))
    if len(set(case_sources.values()))!=2 or m['views'][BASE_COUNT:]!=expected:
        raise ValueError('All456 distinct registered policy/source views required')
    # All new unique responses must be valid; area ties/timeouts are missing.
    for i,spec in enumerate(m['views'][BASE_COUNT:],start=BASE_COUNT):
        if spec['rule']=='gap_integral_same_winner':
            missing=arrays['choice'][i]<0
            if any(not np.isnan(arrays[f][i,missing]).all() for f in ('neural_latency_ms','confidence_rate_gap_hz')):
                raise ValueError('Integral missing responses cannot receive fabricated report inputs')
    ids=[i for i,r in enumerate(physical['reference']) if r['noise_level']>0]
    small={f:a[:,ids] for f,a in arrays.items()};controls=control_report(physical['reference'],arrays,m['views'],k)
    for v,spec in enumerate(m['views'][BASE_COUNT:],start=BASE_COUNT):
        rows=derived_rows([physical[spec['physical_candidate']][i] for i in ids],small,v)
        for row in rows:
            row.update(readout_id=spec['readout_id'],threshold_hz=spec['threshold_hz'],readout_rule=spec['rule'],
                readout_gate_fraction=spec['gate_fraction'],readout_dwell_ms=spec['dwell_ms'],readout_margin_hz=spec['margin_hz'],
                snn_case=spec['snn_case'],snn_case_identity=m['components'][spec['physical_candidate']]['snn_case_identity'])
            if 'area_hz_s' in spec:row['readout_area_hz_s']=spec['area_hz_s']
        natives[v]=rows
    coverage=dict(coverage,physical_candidates=24,readout_views=1336,base_readout_views=880,
        control_qualified_image_views=456,additional_verified_native_paths=m['additional_verified_native_paths'],
        new_simulations_during_derivation=0,
        note='Adaptive internalR1 screen on the same sources: original880 policies preserved plus8 independently simulated intrinsic/gain cases x57 policies. Coordinate feasibility used controls only. Human selection stays nested. Not full-stimulus or independent final acceptance.')
    return m,human,natives,controls,coverage
