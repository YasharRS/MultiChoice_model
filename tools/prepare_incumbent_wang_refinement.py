"""Prepare a separate best-K3 Wang-transfer control while visual-W0 jobs run.

No refit, human held scoring, source upload or neural simulation occurs. This
prepares paired R3 baseline and perturbation inputs and checks the exact old
incumbent input before any new native executor can be registered/submitted.
"""
import os
for _n in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[_n] = '1'
from pathlib import Path
from copy import deepcopy
from datetime import datetime, timezone
import argparse, json, sys, time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
from behavioral.pilot.common import read, sha
from bridge.incumbent_wang_capsule import EvidenceCapsule, batch_input, HEAD_SHA256
from bridge.human_head_contrast_capsule import batch_input as old_incumbent_input
from bridge.schedule import construct_schedule
from decision.config import WangConfig
from tools.kaggle_parallel_vision import write_json
from tools.fit_human_bridge_native import check_native
from tools.fit_pooled_observation import checked_protocol, read_native
from behavioral.research.human_native_comparison import training_rows, native_rows
from behavioral.research.pooled_protocol import read_rows, training_signature
from behavioral.research.pooled_observation import make_target
from tools.propose_wang_bo_contexts import metrics
from behavioral.research.wang_bo_search import CONSTRAINTS

MAIN_RUN = '20261031t201300z-wang-critic-20261103t101453z'


def bind(path):
    return dict(path=str(Path(path).resolve()), sha256=sha(path))


def bound(spec):
    if bind(spec['path']) != spec:
        raise ValueError('Frozen incumbent or prospective input changed')
    return read(spec['path'])


def prepare(output, registration):
    tick, cpu = time.monotonic(), time.process_time()
    output, registration = Path(output).resolve(), Path(registration).resolve()
    if output.exists() or registration.exists():
        raise FileExistsError('Preserve every incumbent preparation attempt')
    goal_path = ROOT/'research/HUMAN_FIT_GOAL_20261103_v29.json'
    goal = read(goal_path)
    best = read(ROOT/'research/CURRENT_BEST_FIT_DISPLAY_20261103.json')
    if best['selected']['3class']['pipeline'] != 'current_confidence_pipeline':
        raise ValueError('Protected incumbent identity changed')
    confidence_reg_path = ROOT/'research/MEAN_CONFIDENCE_TRANSFER_20261102.json'
    confidence = read(confidence_reg_path)
    selected_review = bound(confidence['tasks']['3class']['contrast_TRAIN_review'])
    if selected_review['status'] != 'verified' or selected_review['held_evaluation_performed']:
        raise ValueError('Original ownTRAIN incumbent selection must be sealed')
    selected = next(r for r in selected_review['selection'] if r['context'] == 'source_0')
    if not selected['pipeline_uses_human_head'] or selected['contrast_fraction'] != .25 or selected['held_outcomes_used']:
        raise ValueError('Source_0 incumbent must come from sealed TRAIN selection')
    main_manifest = ROOT/'dist/kaggle_parallel_vision'/MAIN_RUN/'jobs_manifest.json'
    job = next(j for j in read(main_manifest)['jobs'] if j['tasks'] == ['3class'])
    candidate = job['native_plan']['candidates'][0]
    reference = goal['tasks']['3class']['reference_candidate']
    original_job = read(ROOT/'dist/kaggle_parallel_vision/20261031t201300z-human-bridge-20261102t094400z/jobs_manifest.json')['jobs'][0]
    origin = Path(original_job['evidence_origin_manifest'])
    capsule = EvidenceCapsule(origin.parent, sha(origin), '3class', goal['tasks']['3class']['identity']['checkpoint_sha256'])
    baseline = deepcopy(reference)
    baseline.update(id='incumbent-K3-source0-baseline', evidence_case='source_0', contrast=.25)
    changed = deepcopy(baseline)
    changed.update(id='incumbent-K3-source0-paired-Wang-transfer', gain=candidate['gain'],
                   contrast=.25*candidate['contrast'], circuit=deepcopy(candidate['circuit']))
    image_batches = [b for b in job['native_plan']['batches'] if b['phase'] == 'Wang_critic_guided_GP_R3_images']
    ids = job['native_plan']['coverage']['image_indices']
    cfg = WangConfig(3, batch_size=20, seed=2026110201, stim_on_ms=50, stim_off_ms=1050)
    reg = dict(schema='registered_protected_incumbent_Wang_paired_transfer_pilot_v29',
        status='registered_before_input_check_not_native_submitted', recorded_at=datetime.now(timezone.utc).isoformat(),
        goal=bind(goal_path), protected_display=bind(ROOT/'research/CURRENT_BEST_FIT_DISPLAY_20261103.json'),
        original_incumbent_TRAIN_selection=confidence['tasks']['3class']['contrast_TRAIN_review'],
        human_capsule=bind(origin), human_head_sha256=HEAD_SHA256, context='source_0',
        source_of_transfer=bind(main_manifest), original_ownTRAIN_signature=job['native_plan']['coverage']['candidate_owners'][candidate['id']][0]['original_ownTRAIN_signature'],
        comparison=[baseline, changed], native_image_indices=ids,
        planned_native_paths_per_arm=3*len(ids), planned_new_native_paths=6*len(ids),
        native_seed=2026110201, paired_original_reference_R3_slots=True,
        registered_training_scope='Human-TRAIN-supervised source_0 connector; SNN/feature basis/cleanvisualTRAIN q95 frozen',
        hypothesis='Transfer the already proposed source_0 Wang perturbation as a paired mechanistic control onto the protected human-trained incumbent, retaining its selected .25 contrast baseline.',
        perturbation_rule='gain_new=gain_W0proposal; contrast_new=contrast_incumbent*contrast_W0proposal; w_plus/inhibition exactly the owned W0proposal; all other physical/reporting settings frozen.',
        this_is_a_new_H_Wang_control_not_H_GP_observation=True,
        W0_scores_or_surrogate_predictions_imported_into_H_history=False,
        absolute_four_arm_factorial_established=False,
        factorial_caveat='W0 and H use different baseline contrasts/scales; this tests a matched relative perturbation, not an identical absolute 2x2 factorial. Do not claim Wang added value from this alone.',
        selection='Each arm needs actual paired full-Wang native R3, background/preference/CPU-CUDA/old-anchor/concurrency gates, independent preservation and same ownTRAIN J/reporting family. Require all5 choice guards nonworse vs the paired incumbent baseline before reporter calibration. No promotion or head selection on held outcomes.',
        account_preference=dict(account='yshahir', profile='yshahir'),
        human_supervision_used=True, raw_humans_or_targets_may_upload=False,
        new_SNN_or_head_learning=False, raw_nonnegative_evidence_not_probabilities=True,
        scope='One source_0 pipeline component, not the whole fold pipeline or a single final R10 identity',
        current_native_jobs=0, new_human_fits=0, held_evaluation_allowed=False, goal_complete=False,
        source_sha256={n:sha(ROOT/n) for n in ('tools/prepare_incumbent_wang_refinement.py','bridge/incumbent_wang_capsule.py',
            'bridge/human_bridge_capsule.py','bridge/human_head_contrast_capsule.py','bridge/wang_bo_capsule_v2.py',
            'behavioral/research/connector_gpu.py','bridge/schedule.py')})
    write_json(registration, reg)
    output.mkdir(parents=True)
    # Reconstruct only original source_0 TRAIN targets, never held response scores.
    observer_plan = bound(confidence['tasks']['3class']['plan'])
    observer_reg = bound(observer_plan['registration'])
    protocol = checked_protocol(observer_reg['protocol']['path'])
    fold = next(f for f in protocol['tasks']['3class']['folds']['source'] if f['fold'] == 0)
    humans = [r for r in read_rows(protocol['dataset']['trials_path']) if r['task'] == '3class']
    train = training_rows(humans, fold, 'source')
    if fold['train_signature'] != reg['original_ownTRAIN_signature']:
        raise ValueError('Different human TRAIN fold')
    visual, _ = check_native(observer_plan['native_bank']['path'], observer_reg)
    contrast_plan = bound(confidence['tasks']['3class']['contrast_plan'])
    case = next(v for v in contrast_plan['cases'].values() if v['context'] == 'source_0' and v['contrast_fraction'] == .25)
    if bind(case['endpoint']['path']) != case['endpoint']:
        raise ValueError('Recorded native incumbent changed')
    incumbent = read_native(case['endpoint']['path'])
    h = make_target(train, 3, norms=fold['norms']).matrix
    raw_metrics = {name: metrics(native_rows(rows, fold, 'source'), 3, h)
                   for name, rows in (('visual_reference_R1', visual), ('incumbent_R1', incumbent))}
    differences = {n:raw_metrics['incumbent_R1'][n]-raw_metrics['visual_reference_R1'][n] for n in CONSTRAINTS}
    pilot_sources = {capsule.samples['test_noisy'][i]['source_id'] for i in ids}
    pilot = [r for r in train if r['source_id'] in pilot_sources]
    if len(pilot_sources) != 27 or len(ids) != 135 or any(s not in set(fold['train_ids']) for s in pilot_sources):
        raise ValueError('Pilot must remain inside its original TRAIN source groups')
    maxima, programs, batch_records = {}, {}, []
    for name, setting in (('baseline', baseline), ('paired_transfer', changed)):
        seen, ev = set(), []
        for original in image_batches:
            batch = deepcopy(original)
            batch['setting'] = setting
            e,g,valid,params,schedule,audit = batch_input(capsule,batch,cfg)
            if name == 'baseline':
                old = deepcopy(batch)
                old['setting'] = deepcopy(reference)
                old['setting'].update(evidence_case='source_0',input_compression=dict(gain_fraction=1.,contrast_fraction=.25))
                oe,og,ov,op,osched,_ = old_incumbent_input(capsule,old,cfg)
                if not np.array_equal(oe,e) or og!=g or ov!=valid or op!=params or not np.array_equal(osched,schedule):
                    raise ValueError('New input does not exactly reproduce the protected incumbent')
            if schedule.shape != (30000,20,3) or np.any(schedule[:500]) or np.any(schedule[10500:]):
                raise ValueError('Modeled evidence clock changed')
            for slot in valid:
                item = batch['items'][slot]
                raw = capsule.evidence('source_0',item)
                expected = setting['contrast']*raw+(1-setting['contrast'])*raw.mean(1,keepdims=True)
                if not np.array_equal(e[slot],expected) or not np.allclose(e[slot].sum(1),raw.sum(1),rtol=1e-12,atol=1e-12):
                    raise ValueError('Class-symmetric mean-preserving evidence differs')
                key=item['index'],item['repeat'],slot
                if key in seen or item['expected_slot']!=slot:
                    raise ValueError('Repeated or shifted physical trial')
                seen.add(key)
                ev.append(e[slot])
            maxima[name]=max(maxima.get(name,0.),float(e.max()*g))
            batch_records.append(dict(arm=name,batch_index=batch['index'],valid_slots=valid,
                                      gain_hz=g,maximum_Bernoulli_probability=float(e.max()*g*.0001),
                                      evidence_sha256=__import__('hashlib').sha256(e.tobytes()).hexdigest(),
                                      input_schedule_sha256=__import__('hashlib').sha256(schedule.tobytes()).hexdigest()))
        if {(i,r) for i,r,_ in seen} != {(i,r) for i in ids for r in (0,1,2)} or len(seen)!=405:
            raise ValueError('Every original R3 trial must remain distinct')
        programs[name]=seen
    if programs['baseline']!=programs['paired_transfer']:
        raise ValueError('Paired physical stream mismatch')
    zero=construct_schedule(np.zeros((20,30,3)),capsule.gain_hz('source_0',baseline['gain']),offset_ms=1050)
    future=e.copy();future[:,20:]=0
    altered=construct_schedule(future,g,offset_ms=1050)
    boundary=int(np.rint(np.linspace(500,10500,31)[20]))
    if np.any(zero) or not np.array_equal(altered[:boundary],schedule[:boundary]):
        raise ValueError('Zero anchoring or temporal causality violated')
    result=dict(status='incumbent_inputs_verified_native_executor_preparation_pending',
        registration=bind(registration), source=bind(__file__), task='3class', context='source_0',
        native_input_programs_checked=len(batch_records), planned_native_paths=810,
        weights_or_q95_changed=False, exact_old_incumbent_input_reproduced=True,
        human_supervision_explicit=True, zero_clock_causality=True, paired_original_reference_slots=True,
        static_clean_visual_TRAIN_q95=capsule.cases['source_0']['positive_scale95'],
        original_ownTRAIN_signature=training_signature(train), pilot_TRAIN_signature=training_signature(pilot),
        maximum_Hz=maxima, batch_programs=batch_records, cached_R1_TRAIN_metrics=raw_metrics,
        cached_R1_incumbent_minus_visual_reference=differences,
        cached_incumbent_all5_original_choice_guards=all(v<=1e-12 for v in differences.values()),
        diagnostic_R1_not_an_R3_or_new_fit_result=True,
        native_GPU_executor_and_collector_still_required=True, remote_jobs_submitted=0,
        new_human_fits=0, held_evaluation_performed=False, goal_complete=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(output/'input_preflight.json',result)
    return result


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--registration',type=Path,required=True)
    a=p.parse_args();r=prepare(a.output,a.registration)
    print(json.dumps({k:r[k] for k in ('status','planned_native_paths','remote_jobs_submitted','new_human_fits')}))
