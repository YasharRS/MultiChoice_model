"""Load an original496-view bank plus384 raw-spike gap-integral views.

The old loader validates the untouched base first. This layer validates exact
prefix preservation and the new family's source/hypothesis identities; the new
independent reviewer numerically replays both the base and area extension.
"""
from pathlib import Path
import numpy as np
from behavioral.pilot.common import read,sha
from tools.frozen_case_human_bank_data import load_bank as load_base,check_arrays
from tools.build_gap_integral_human_bank import added_specs,check_hypothesis,compare_arrays
from tools.build_frozen_case_human_bank import FIELDS
from tools.fit_sustained_readout_humans import derived_rows,control_report

ROOT=Path(__file__).resolve().parents[1]


def load_bank(path,human_root):
    path,human_root=Path(path).resolve(),Path(human_root).resolve();m=read(path)
    if (m.get('schema')!='gap_integral_extended_human_bank_v1' or m.get('status')!='derived'
            or m.get('task') not in ('3class','4class') or m['base_view_count']!=496
            or m['added_view_count']!=384 or m['added_views_per_model']!=24
            or m['neural_repeats_per_image']!=1 or m['new_neural_trials']!=0 or m['human_outcomes_used']
            or not m['views_are_not_neural_repetitions'] or m['human_fit_accepted'] or m['goal_complete']
            or sha(m['base_bank'])!=m['base_bank_sha256'] or sha(m['outcomes'])!=m['outcomes_sha256']
            or sha(m['physical_rows'])!=m['physical_rows_sha256']
            or sha(m['hypothesis'])!=m['hypothesis_sha256']
            or m['code_sha256']!=sha(ROOT/'tools/build_gap_integral_human_bank.py')
            or m['readout_code_sha256']!=sha(ROOT/'behavioral/research/gap_integral_readout.py')
            or m['native_readout_sha256']!=sha(ROOT/'decision/readout.py')
            or m['base_loader_sha256']!=sha(ROOT/'tools/frozen_case_human_bank_data.py')):
        raise ValueError('Complete unchanged gap-integral bank/hypothesis required')
    check_hypothesis(m['hypothesis'])
    base,human,natives,_,coverage=load_base(m['base_bank'],human_root);k=int(m['task'][0])
    if (m['task']!=base['task'] or m['cohort_sha256']!=base['cohort_sha256']
            or m['models']!=base['models'] or m['components']!=base['components']
            or m['rows_per_model']!=base['rows_per_model']
            or m['physical_rows_sha256']!=base['physical_rows_sha256']
            or read(m['physical_rows'])!=read(base['physical_rows'])
            or m['views']!=base['views']+added_specs(base) or len(m['views'])!=880):
        raise ValueError('An original model, row, setting or policy view changed')
    replay=m['base_replay'];replay_path=Path(replay['manifest'])
    if sha(replay_path)!=replay['manifest_sha256']:
        raise ValueError('Original496-view numerical replay changed')
    checked=read(replay_path)
    if (sha(checked['outcomes'])!=checked['outcomes_sha256']
            or sha(checked['physical_rows'])!=checked['physical_rows_sha256']):
        raise ValueError('Original replay outcome/physical-row files changed')
    fields=('schema','status','task','models','components','views','rows_per_model','cohort_sha256',
            'gated_algorithm_sha256','legacy_readout_sha256','native_readout_sha256')
    if (any(checked[field]!=base[field] for field in fields)
            or read(checked['physical_rows'])!=read(base['physical_rows'])
            or replay.get('original_models_replayed')!=16 or replay.get('original_policy_views_replayed')!=496
            or replay.get('physical_rows_exact') is not True or replay.get('new_neural_trials')!=0):
        raise ValueError('Original physical bank was not reproduced exactly')
    errors=compare_arrays(base['outcomes'],checked['outcomes'])
    if errors!=replay['max_absolute_errors']:raise ValueError('Stored original replay errors differ')
    with np.load(m['outcomes'],allow_pickle=False) as a:arrays={field:a[field].copy() for field in a.files}
    check_arrays(arrays,880,m['rows_per_model'],k)
    with np.load(base['outcomes'],allow_pickle=False) as a:
        if any(arrays[field].dtype!=a[field].dtype or not np.array_equal(arrays[field][:496],a[field],equal_nan=True) for field in FIELDS):
            raise ValueError('An archived base496 output array changed')
    # Legacy ties can retain a diagnostic crossing clock. The separately
    # registered new rule instead leaves both quantities missing whenever no
    # unique decision occurred; never transport a fabricated report input.
    missing=arrays['choice'][496:]<0
    if any(not np.isnan(arrays[field][496:][missing]).all()
            for field in ('neural_latency_ms','confidence_rate_gap_hz')):
        raise ValueError('Gap-integral ties/timeouts require missing neural latency and rate gap')
    physical=read(m['physical_rows']);first=physical['reference'];controls=control_report(first,arrays,m['views'],k)
    ids=[i for i,r in enumerate(first) if r['noise_level']>0];small={field:value[:,ids] for field,value in arrays.items()}
    for view,spec in enumerate(m['views'][496:],start=496):
        source=[physical[spec['physical_candidate']][i] for i in ids]
        rows=derived_rows(source,small,view)
        for row in rows:
            row.update(readout_id=spec['readout_id'],threshold_hz=spec['threshold_hz'],readout_rule=spec['rule'],
                readout_gate_fraction=0.,readout_dwell_ms=spec['dwell_ms'],readout_margin_hz=spec['margin_hz'],
                readout_area_hz_s=spec['area_hz_s'],snn_case=spec['snn_case'],
                snn_case_identity=m['components'][spec['physical_candidate']]['snn_case_identity'])
        natives[view]=rows
    coverage=dict(coverage,readout_views=880,base_readout_views=496,gap_integral_views=384,
        note='Adaptive internal R1 screen: untouched496base policies plus384gap-integral policies on the same16physical models and native paths. No new neural repetitions. Hypothesis motivated by previous decision-floor diagnosis; not an independent final test.')
    return m,human,natives,controls,coverage
