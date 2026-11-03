"""Preregister and inspect same-reference unfitted no-Wang choice controls.

OwnTRAIN only. No new fitting, neural simulation, raw subject reads or held
targets. A matched fitted dynamic no-Wang comparator remains a separate stage.
"""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[key] = '1'
from pathlib import Path
from datetime import datetime, timezone
import argparse, csv, json, sys, time
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
import numpy as np
from behavioral.pilot.common import read, sha
from behavioral.research.wang_added_value import direct_controls, native_frequencies, choice_metrics
from bridge.frozen_case_capsule import FrozenCaseEvidenceCapsule
from tools.kaggle_parallel_vision import write_json

LOCAL = ROOT.parent/'work/pooled_human_fit_20261103_v28'
REG = ROOT/'research/WANG_ADDED_VALUE_PROTOCOL_20261103_v29_02.json'

def bind(p): return dict(path=str(Path(p).resolve()), sha256=sha(p))

def bound(ref):
    if bind(ref['path']) != ref: raise ValueError('Registered immutable source changed')
    return read(ref['path'])

def register():
    if REG.exists(): raise FileExistsError('Keep the prospective registration')
    goal = read(ROOT/'research/HUMAN_FIT_GOAL_20261103_v29.json')
    if goal['status'] != 'active': raise ValueError('Explicitly resumed project required')
    old = read(ROOT/'research/NATIVE_PRECISION_CHOICE_REVIEW_20261103.json')
    value = dict(schema='prospective_Wang_incremental_value_protocol_v1',
        recorded_at=datetime.now(timezone.utc).isoformat(), goal_revision=29,
        source_sha256={n:sha(ROOT/n) for n in ('tools/audit_wang_added_value.py', 'behavioral/research/wang_added_value.py')},
        native_bank=bind(ROOT.parent/'work/kaggle_parallel_vision/20261031t201300z-current-r10-20261101t213001z/verified_01/comparison.json'),
        inputs=old['inputs'], protocol=goal['original_protocol'], tasks=goal['tasks'],
        old_K4_diagnostic=bind(ROOT.parent/'work/pooled_human_fit_20261101/K4_evidence_native_diagnosis_01.json'),
        question='Does full Wang add behavioral predictive value beyond the same frozen sensory evidence and a simpler decision rule?',
        immediate_scope='Unfitted choice-only diagnostic: complete actual reference R10 versus fixed integrated-evidence winner and fractions, all ten original ownTRAIN contexts/task. No held scoring or new calibration.',
        integration='Actual .1ms-grid widths of30bins over50-1050ms; final window only, no earlier causal availability claim.',
        outcomes='Exact maximum tie is explicit tie; all-zero evidence is explicit absence/timeout. Fraction control is analytic outcome mass, not actual Wang repetitions or sensory input.',
        comparison='Same source/noise/class evidence and ownTRAIN weights; fixed visual-only connector and fixed native reference, no optimizing or selecting the better bypass control from these scores.',
        prospective_full_comparison=dict(
            arms=['frozen connector + fitted simple temporal accumulator without Wang',
                  'same frozen connector + optimized full Wang',
                  'updated restricted connector + fitted simple temporal accumulator without Wang',
                  'same updated connector + optimized full Wang'],
            matched='Same ownTRAIN/inner folds, stimulus coverage, reporting family/capacity, calibration masks and endpoint weights; tune each architecture fairly and record model complexity/search cost.',
            confidence='Compare native dynamics versus evidence-only predictors under matched empirical observation mapping; matching a marginal histogram alone is insufficient.',
            recurrence_ablation='If claiming recurrent dynamics are necessary, add a separately validated recurrence-disabled or simplified decision control. The prior lower-bound selective_recurrence_scale=.2 is not recurrence removal.',
            validation='Freeze selection before own outerheld outcomes; original five-source plus five-subject folds and200TRAIN human-human margins unchanged.',
            uncertainty='Paired people/source and neural-stream uncertainty retained separately; overlapping folds are not ten independent experiments.',
            effect='Report delta error separately for choice/accuracy, meanDT, meanRT and meanconfidence; improvement must not hide worse choices or missing decisions.',
            decision='Predictive fit acceptance and evidence of Wang incremental value are separate. If a well-tuned simpler model matches or wins, report that result and do not claim recurrent necessity.'),
        current_primary_fitting_priority='Fixed visual connector Wang block first; initial six-account points must also support these matched simpler-control comparisons before final mechanism claims.',
        new_fits=0, new_native_paths=0, held_human_outcomes_read=False,
        human_fit_accepted=False, Wang_added_value_established=False, goal_complete=False,
        prior_ledger=goal['prior_local_ledger'],
        technical_predecessor=bind(ROOT.parent/'work/pooled_human_fit_20261103_v29/added_value_audit_failure_01/failure.json'))
    write_json(REG, value); return value

def audit(output):
    tick, cpu = time.monotonic(), time.process_time(); output = Path(output).resolve()
    if output.exists(): raise FileExistsError('Preserve every audit')
    reg = read(REG)
    for n,d in reg['source_sha256'].items():
        if sha(ROOT/n) != d: raise ValueError('Preregistered auditor changed')
    bank, inputs, protocol = bound(reg['native_bank']), bound(reg['inputs']), bound(reg['protocol'])
    if bank['status'] != 'verified': raise ValueError('Preserved independently verified native bank required')
    records, proofs = [], {}
    for task, spec in reg['tasks'].items():
        k = int(task[0]); entry = next(j for j in bank['jobs'] if j['task'] == task)
        if entry['status'] != 'verified' or sha(entry['endpoint_path']) != entry['endpoint_sha256']:
            raise ValueError('Actual native bank changed')
        capref = spec['capsule_manifest']
        if sha(capref['path']) != capref['sha256']: raise ValueError('Frozen evidence capsule changed')
        cap = FrozenCaseEvidenceCapsule(Path(capref['path']).parent, capref['sha256'], task, spec['identity']['checkpoint_sha256'])
        info = bound(inputs['tasks'][task]); samples = info['features']['samples']
        cap_samples=cap.samples['test_noisy']
        if (len(cap_samples) != len(samples)
                or any(c['split'] != 'test_noisy' or any(c[f] != s[f] for f in ('source_id','noise_level','label'))
                       for c,s in zip(cap_samples,samples))
                or entry['locked_candidate'] != spec['reference_candidate']):
            raise ValueError('Same frozen source/model required')
        rows = [json.loads(line) for line in Path(entry['endpoint_path']).read_text().splitlines() if line.strip()]
        p, proof = native_frequencies(rows, samples, k, entry['decision_readout'], entry['locked_candidate'])
        controls = direct_controls(cap.arrays['causal-kernel']['test_noisy']); proofs[task] = dict(proof, endpoint=bind(entry['endpoint_path']), capsule=capref)
        for context in info['contexts']:
            grouping, fold_id = context['grouping'], context['fold']
            fold = next(f for f in protocol['tasks'][task]['folds'][grouping] if f['fold'] == fold_id)
            if context['train_signature'] != fold['train_signature'] or sha(context['targets']['path']) != context['targets']['sha256']:
                raise ValueError('Original ownTRAIN targets changed')
            with np.load(context['targets']['path'], allow_pickle=False) as z: counts = z['full'].copy()
            if grouping == 'source' and any(counts[i].sum() > 0 for i,s in enumerate(samples) if s['source_id'] not in fold['train_ids']):
                raise ValueError('Held source outcome leaked')
            results = {name:choice_metrics(counts, q, samples) for name,q in dict(native=p, **controls).items()}
            mass = counts.sum(axis=1); unique = controls['winner'][:, :k].sum(axis=1) > 0
            ids = np.flatnonzero((mass > 0) & unique)
            agreement = float(np.sum(mass[ids]*np.sum(p[ids, :k]*controls['winner'][ids, :k], axis=1))/mass[ids].sum()) if len(ids) else None
            records.append(dict(task=task, context=context['name'], grouping=grouping,
                ownTRAIN_signature=context['train_signature'], TRAIN_targets=context['targets'], metrics=results,
                native_agreement_with_integrated_unique_winner=agreement,
                deltas={name:{m:results[name][m]-results['native'][m] for m in ('choice_jsd','accuracy_mae')}
                        for name in controls}, positive_delta_favors_native=True,
                time_confidence_comparison=None, fitted_comparator=False, held_evaluation=False))
    if len(records) != 20: raise ValueError('All20 task/context views required')
    summary = {}
    for task in reg['tasks']:
        summary[task] = {}
        for grouping in ('source','subject'):
            rr = [r for r in records if r['task'] == task and r['grouping'] == grouping]
            if len(rr) != 5: raise ValueError('No context may be dropped')
            summary[task][grouping] = {name:{m:float(np.mean([r['metrics'][name][m] for r in rr]))
                for m in ('choice_jsd','accuracy_mae','human_accuracy','model_accuracy','tie_fraction','timeout_fraction')}
                for name in ('native','winner','fraction')}
            summary[task][grouping]['native_agreement_with_unique_winner'] = float(np.mean([r['native_agreement_with_integrated_unique_winner'] for r in rr]))
    output.mkdir(parents=True)
    result = dict(schema='same_reference_Wang_unfitted_choice_ablation_audit_v1', status='verified_diagnostic_only',
        registration=bind(REG), native_proofs=proofs, records=records, summary=summary,
        new_fits=0, new_neural_paths=0, held_human_outcomes_read=False, raw_human_rows_read=False,
        same_input_identity_verified=True, actual_native_paths_recounted=sum(p['actual_paths'] for p in proofs.values()),
        matched_fitted_time_confidence_comparison_pending=True, Wang_added_value_established=False,
        limitation='This is ownTRAIN and unfitted choice-only. A better result against fractions cannot establish recurrent necessity; deterministic winner and native differ in sampling/decision timing. No bypass DT/RT/confidence fabricated.',
        prior_ledger=reg['prior_ledger'], all_prior_costs_retained=True,
        actual_process_seconds=time.process_time()-cpu, wall_seconds=time.monotonic()-tick,
        human_fit_accepted=False, goal_complete=False)
    write_json(output/'review.json', result)
    with (output/'summary.csv').open('x', newline='', encoding='utf-8') as stream:
        fields=('task','grouping','model','choice_jsd','accuracy_mae','human_accuracy','model_accuracy','tie_fraction','timeout_fraction')
        writer=csv.DictWriter(stream, fieldnames=fields);writer.writeheader()
        for task in summary:
            for group in summary[task]:
                for model in ('native','winner','fraction'):
                    writer.writerow(dict(task=task,grouping=group,model=model,**summary[task][group][model]))
    return result

if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--register', action='store_true');p.add_argument('--output',type=Path)
    a=p.parse_args();r=register() if a.register else audit(a.output)
    print(json.dumps({k:r[k] for k in ('schema','status','summary') if k in r}))
