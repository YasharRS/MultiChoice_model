"""Load a complete matched SNN/full-Wang R1 bank for local human validation.

All fifteen new physical settings and the fixed historical linear reference
must be present. Canonical rows are checked against independently verified
native endpoints; derived arrays retain their producer and source digests.
Raw-spike numerical replay is a separate review step, not a new neural run.
"""
from pathlib import Path
import numpy as np
from behavioral.pilot.common import read,sha
from behavioral.pilot.cohort import load_rows
from behavioral.pilot.fitting import read_endpoints
from tools.build_frozen_case_human_bank import checked_source,policies,FIELDS,verify_historical_reference
from behavioral.research.frozen_case_protocol import candidates
from behavioral.research.gated_sustained_readout import configurations
from tools.build_coupling_readout_bank import assert_matched
from tools.fit_sustained_readout_humans import derived_rows,control_report

ROOT=Path(__file__).resolve().parents[1]
CASES=('original','physical_initial','trained')


def check_arrays(arrays,nviews,nrows,k):
    if set(arrays)!=set(FIELDS) or any(a.shape!=(nviews,nrows) for a in arrays.values()):
        raise ValueError('Declared policy views and native columns differ')
    choice,tie,timeout=arrays['choice'],arrays['tie'],arrays['timeout']
    if choice.dtype.kind not in 'iu' or tie.dtype!=bool or timeout.dtype!=bool:
        raise ValueError('Decision/tie/timeout types differ')
    valid=choice>=0
    if (np.any((choice < -1)|(choice>=k)) or np.any(tie & timeout)
            or np.any(valid & (tie|timeout)) or np.any(~valid & ~(tie|timeout))):
        raise ValueError('Each native path requires one disjoint decision/tie/timeout outcome')
    latency,gap=arrays['neural_latency_ms'],arrays['confidence_rate_gap_hz']
    if (not np.isfinite(latency[valid]).all() or not np.isfinite(gap[valid]).all()
            or np.any((latency[valid]<0)|(latency[valid]>3000)) or np.any(gap[valid]<0)):
        raise ValueError('Unique responses require valid neural time/rate gap')


def check_human_alignment(human,subset,k):
    expected={(r['source_id'],r['noise_level']) for r in subset}
    subjects={r['subject_id'] for r in human};sources={r['source_id'] for r in human}
    if len(subjects)!=20 or len(human)!=20*len(expected) or len(sources)!=10*k:
        raise ValueError('Exactly twenty humans and matched source images required')
    labels={r['source_id']:r['label'] for r in subset}
    if any(labels[r['source_id']]!=r['true_label_vision'] for r in human):
        raise ValueError('Human/Vision class order differs')
    keys=[(r['subject_id'],r['source_id'],r['noise_level']) for r in human]
    if len(set(keys))!=len(keys) or set(keys)!={(s,source,noise) for s in subjects for source,noise in expected}:
        raise ValueError('A subject/image/noise observation is missing or duplicated')
    return subjects,sources


def load_bank(path,human_root):
    path,human_root=Path(path).resolve(),Path(human_root).resolve();m=read(path)
    task=m.get('task');k=int(task[0]) if task in ('3class','4class') else 0
    if (m.get('schema')!='matched_frozen_SNN_Wang_human_bank_v1' or m.get('status')!='derived'
            or not k or m['neural_repeats_per_image']!=1 or m['new_neural_trials']!=0
            or m['human_outcomes_used'] or not m['views_are_not_neural_repetitions']
            or m['cohort_sha256']!=sha(human_root/'cohort.json')
            or sha(m['physical_rows'])!=m['physical_rows_sha256'] or sha(m['outcomes'])!=m['outcomes_sha256']
            or sha(m['protocol'])!=m['protocol_sha256']
            or sha(m['gated_hypothesis'])!=m['gated_hypothesis_sha256']
            or m['code_sha256']!=sha(ROOT/'tools/build_frozen_case_human_bank.py')
            or m['gated_algorithm_sha256']!=sha(ROOT/'behavioral/research/gated_sustained_readout.py')
            or m['legacy_readout_sha256']!=sha(ROOT/'behavioral/research/locked_readout.py')
            or m['native_readout_sha256']!=sha(ROOT/'decision/readout.py')):
        raise ValueError('Complete unchanged matched SNN/Wang derivation required')
    protocol=read(m['protocol'])
    if protocol['schema']!='registered_matched_SNN_case_Wang_screen_v1' or protocol['native_settings']!=candidates():
        raise ValueError('Registered physical comparison changed')
    gate=read(m['gated_hypothesis'])
    if (gate['status']!='registered_hypothesis_no_human_fit_started' or gate['configs']!=configurations()
            or gate['code_sha256']!=m['gated_algorithm_sha256']):
        raise ValueError('Prior causal gate/dwell hypothesis changed')
    expected_models=['reference']+[case+'__'+c['id'] for case in CASES for c in candidates()]
    if m['models']!=expected_models or set(m['components'])!=set(expected_models):
        raise ValueError('Historical reference and all three SNN cases/five settings required')
    rows=read(m['physical_rows']);assert_matched(rows);views=m['views'];first=rows['reference']
    if (set(rows)!=set(expected_models) or len(first)!=50*k+40 or m['rows_per_model']!=len(first)
            or len({v['id'] for v in views})!=len(views)):
        raise ValueError('Physical rows or unique policy identities differ')
    source_cache={};expected_views=[];case_refs={}
    for component in expected_models:
        part=m['components'][component];proof=part['proof']
        if sha(proof)!=part['proof_sha256']:raise ValueError('Native source proof changed')
        if proof not in source_cache:source_cache[proof]=checked_source(proof,task)
        job,entry,_,binding=source_cache[proof]
        if any(part.get(key)!=value for key,value in binding.items()):raise ValueError('Native source/inventory/endpoint binding changed')
        if job['cohort_sha256']!=m['cohort_sha256']:raise ValueError('Physical source uses another human cohort')
        expanded=component!='reference'
        if not expanded:
            if (part['snn_case']!='reference' or job.get('kernel_comparison') is not True
                    or part['setting']['id']!='coupling-0' or part['setting']['evidence_case']!='reference-global-temporal'):
                raise ValueError('Historical linear reference changed')
        else:
            case=component.split('__',1)[0]
            if (part['snn_case']!=case or job.get('frozen_case_comparison') is not True or job['snn_case']!=case
                    or job['native_plan']['candidates']!=candidates() or job['native_plan']['sources_per_class']!=10
                    or part['snn_case_identity']!=job['snn_case_identity'] or job['snn_case_identity']['task']!=task):
                raise ValueError('Frozen SNN weight/activation identity or actual physical settings changed')
            if case in case_refs and case_refs[case]!=proof:raise ValueError('One SNN case changed its native source between settings')
            case_refs[case]=proof
            candidate=next(c for c in candidates() if component==case+'__'+c['id'])
            batch_settings=[b['setting'] for b in job['native_plan']['batches'] if b['setting']['id']==candidate['id']]
            if not batch_settings or any(s!=part['setting'] for s in batch_settings):raise ValueError('Policy changes its native input/circuit setting')
        allowed=[b for b in job['native_plan']['batches'] if b['setting']==part['setting']]
        if not allowed:raise ValueError('Actual native batches for physical setting are absent')
        batches={b['index'] for b in allowed}
        canonical=[r for r in read_endpoints(entry['endpoint_path']) if r['threshold_hz']==25. and r['batch'] in batches]
        lookup={(r['batch'],r['slot']):r for r in canonical}
        if len(lookup)!=len(canonical) or len(canonical)!=50*k+40 or len(rows[component])!=len(canonical):
            raise ValueError('Native canonical paths duplicated, missing or padded as data')
        for row in rows[component]:
            key=row['batch'],row['slot']
            if key not in lookup:raise ValueError('Native path not found in independently verified endpoints')
            actual=dict(lookup[key],physical_native_path=dict(ref=job['kernel_slug'],version=1,batch=row['batch'],slot=row['slot'],seed=1729))
            if row!=actual:raise ValueError('An actual native choice, image, noise, label or replica path changed')
        expected_views.extend(dict(p,id=component+'__'+p['id'],readout_id=p['id'],physical_candidate=component,
            snn_case='historical_reference' if not expanded else part['snn_case'],setting=part['setting'],
            **({'baseline_component':'reference'} if not expanded else {})) for p in policies(task,expanded))
    if len(set(case_refs.values()))!=3 or views!=expected_views or len(views)!=496:
        raise ValueError('All three independently bound cases and registered 496 policy views required')
    with np.load(m['outcomes'],allow_pickle=False) as a:arrays={key:a[key].copy() for key in a.files}
    check_arrays(arrays,len(views),len(first),k)
    historical=verify_historical_reference(task,rows['reference'],arrays,m['components']['reference'])
    if historical!=m['components']['reference']['reviewed_baseline']:
        raise ValueError('Reviewed historical baseline binding changed')
    controls=control_report(first,arrays,views,k)
    ids=[i for i,r in enumerate(first) if r['noise_level']>0];subset=[first[i] for i in ids]
    expected={(r['source_id'],r['noise_level']) for r in subset}
    if len(expected)!=len(subset) or len(subset)!=50*k or {sum(r['label']==c for r in subset) for c in range(k)}!={50}:
        raise ValueError('R1 requires one path for each of ten sources/class and five noisy versions')
    human_all=load_rows(human_root,task);human=[r for r in human_all if (r['source_id'],r['noise_level']) in expected]
    check_human_alignment(human,subset,k)
    small={key:value[:,ids] for key,value in arrays.items()};natives={}
    for v,spec in enumerate(views):
        source=[rows[spec['physical_candidate']][i] for i in ids];natives[v]=derived_rows(source,small,v)
        for r in natives[v]:r.update(readout_id=spec['readout_id'],threshold_hz=spec['threshold_hz'],readout_rule=spec['rule'],
            readout_gate_fraction=spec['gate_fraction'],readout_dwell_ms=spec['dwell_ms'],readout_margin_hz=spec['margin_hz'],
            snn_case=spec['snn_case'],snn_case_identity=m['components'][spec['physical_candidate']]['snn_case_identity'])
    coverage=dict(subjects=20,covered_human_trials=len(human),full_human_trials=len(human_all),sources=10*k,sources_per_class=10,
        noisy_images=len(expected),native_repeats_per_image=1,physical_candidates=16,readout_views=len(views),
        noisy_paths_per_candidate=len(subset),full_stimulus_evaluation=False,views_are_not_neural_repetitions=True,
        note='Conditional internal R1 screen on previously used stimuli; historical linear reference plus3frozen SNN cases x5physical settings. Readout views and Sobol points are not neural repeats; R10 confirmation and full-stimulus evaluation still required.')
    return m,human,natives,controls,coverage
