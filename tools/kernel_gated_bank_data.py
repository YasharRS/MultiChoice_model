"""Load only complete, preserved two-model R10 gate/dwell views."""
from pathlib import Path
import numpy as np
from behavioral.pilot.common import read,sha
from behavioral.pilot.cohort import load_rows
from tools.kernel_sampling_data import checked_subset
from tools.build_coupling_readout_bank import assert_matched
from tools.build_sustained_readout_bank import native_key
from tools.fit_sustained_readout_humans import derived_rows,control_report

ROOT=Path(__file__).resolve().parents[1]


def load_bank(path,human_root):
    path,human_root=Path(path).resolve(),Path(human_root).resolve();m=read(path)
    if (m.get('schema')!='kernel_R10_gated_readout_bank_v1' or m.get('status')!='derived'
            or m['task']!='4class' or m['neural_repeats_per_image']!=10 or m['new_neural_trials']!=0
            or m['human_outcomes_used'] or m['cohort_sha256']!=sha(human_root/'cohort.json')
            or sha(m['physical_rows'])!=m['physical_rows_sha256'] or sha(m['outcomes'])!=m['outcomes_sha256']
            or sha(m['hypothesis'])!=m['hypothesis_sha256']
            or m['code_sha256']!=sha(ROOT/'tools/build_kernel_gated_bank.py')
            or m['gated_algorithm_sha256']!=sha(ROOT/'behavioral/research/gated_sustained_readout.py')
            or m['native_readout_sha256']!=sha(ROOT/'decision/readout.py')
            or m['locked_policy_sha256']!=sha(ROOT/'behavioral/research/locked_readout.py')):
        raise ValueError('Complete unchanged R10 gate/dwell derivation required')
    rows=read(m['physical_rows']);assert_matched(rows);views=m['views'];first=rows[m['models'][0]]
    if m['models']!=['reference','kernel'] or len(first)!=2040 or len({v['id'] for v in views})!=len(views):
        raise ValueError('Two matched physical models and unique policy views required')
    ids=[i for i,r in enumerate(first) if r['noise_level']>0]
    for component in m['models']:
        part=m['components'][component]
        if sha(part['source_bank'])!=part['source_bank_sha256']:raise ValueError('Raw R10 bank changed')
        proof,entry,canonical=checked_subset(part['source_bank'],m['task'])
        lookup={native_key(r):r for r in canonical};actual=[rows[component][i] for i in ids]
        if (len(actual)!=2000 or len({native_key(r) for r in actual})!=2000 or
                any(native_key(r) not in lookup or r!=lookup[native_key(r)] for r in actual)
                or entry['locked_candidate']!=part['setting'] or entry['decision_readout']!=part['locked_policy']):
            raise ValueError('Readout bank changed an actual native path, input, label or physical model')
        if any(v['setting']!=part['setting'] for v in views if v['physical_candidate']==component):
            raise ValueError('A policy view silently changed the circuit or input')
    with np.load(m['outcomes'],allow_pickle=False) as a:arrays={key:a[key].copy() for key in a.files}
    if any(a.shape!=(len(views),len(first)) for a in arrays.values()):raise ValueError('Readout array/path dimensions differ')
    if arrays['tie'].dtype!=bool or arrays['timeout'].dtype!=bool or arrays['choice'].dtype.kind not in 'iu':
        raise ValueError('Decision/tie/timeout types differ')
    controls=control_report(first,arrays,views,4)
    expected={(r['source_id'],r['noise_level']) for r in first if r['noise_level']>0}
    human=[r for r in load_rows(human_root,'4class') if (r['source_id'],r['noise_level']) in expected]
    if len(expected)!=200 or len(human)!=4000 or len({r['subject_id'] for r in human})!=20:
        raise ValueError('Exactly20 people and200 registered noisy stimuli required')
    labels={r['source_id']:r['true_label_vision'] for r in human}
    if any(labels[r['source_id']]!=r['label'] for r in first if r['noise_level']>0):
        raise ValueError('Vision/experiment class order differs')
    small={key:val[:,ids] for key,val in arrays.items()}
    natives={}
    for v,spec in enumerate(views):
        source=[rows[spec['physical_candidate']][i] for i in ids]
        natives[v]=derived_rows(source,small,v)
        for r in natives[v]:
            r.update(readout_id=spec['readout_id'],threshold_hz=spec['threshold_hz'],readout_rule=spec['rule'],
                readout_gate_fraction=spec['gate_fraction'],readout_dwell_ms=spec['dwell_ms'],readout_margin_hz=spec['margin_hz'])
        if spec.get('baseline_component'):
            for a,b in zip(source,natives[v]):
                if (a['choice'],a['tie'],a['timeout'])!=(b['choice'],b['tie'],b['timeout']):
                    raise ValueError('Locked baseline decisions changed')
                for key in ('L_s','gap_hz'):
                    if (a[key] is None)!=(b[key] is None) or a[key] is not None and not np.isclose(a[key],b[key],rtol=1e-10,atol=1e-12):
                        raise ValueError('Locked baseline times/gaps changed')
    coverage=dict(subjects=20,covered_human_trials=4000,full_human_trials=14400,sources=40,sources_per_class=10,
        noisy_images=200,native_repeats_per_image=10,physical_candidates=2,readout_views=len(views),noisy_paths_per_candidate=2000,
        full_stimulus_evaluation=False,views_are_not_neural_repetitions=True,
        note='Conditional internal validation on previously used stimuli; timing hypothesis motivated by prior whole-subset diagnostics; not a fresh independent final test.')
    return m,human,natives,controls,coverage
