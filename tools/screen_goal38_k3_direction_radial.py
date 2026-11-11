"""Separate direction and centered rate magnitude on exact K3 source_0 TRAIN."""

from argparse import ArgumentParser
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import time

for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np
from scipy.special import rel_entr

from tools.kaggle_parallel_vision import state_lock, write_json
from tools.prepare_goal38_k3_image_oracle import FEASIBILITY, FEASIBILITY_SHA, SALT, coarse_target
from tools.protected_kinetic_api import bind, read, sha


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent / 'work'
OUTPUT = WORK / 'pooled_human_fit_20261111_v38'
TASK = '3class'
CLASSES = ['cow', 'dog', 'horse']
NOISES = (.68, .74, .8, .86, .92)
SIGNATURE = 'c7a195f91c4bb112ed11280be60c8cbda40eaffb62c1cc2a8e6d403e74f8477d'
HEAD = '9506e75dee5b07623b66fcde7646c6b8a285ff5203bb350a0c99e801ed1f8591'
CHECKPOINT = '616ebd934558704b008775f0004190416cc52743733284bab47b030aded5a966'
PLAN = ROOT / 'research/GOAL37_K3_RESIDUAL_INFORMATION_20261111.json'
PLAN_SHA = '42f15f24cf89a3af61c0d5d0da45a0bf503127f487fd3114046a4b7467ad39c8'
HELPER = ROOT / 'tools/prepare_goal38_k3_image_oracle.py'
HELPER_SHA = '24725b74565a7bc25cfd1058fbbcc1f058358fe9134b222575475b378dc4f485'
PRIOR_SCORE = OUTPUT / 'K3_image_oracle_score_01.json'
PRIOR_SCORE_SHA = '8e121b0bf34adf63478a51c0ead4e32576180a867717c6efb9f2e9e55fef6be6'
GAIN = 40. * 16. / 1.0730018794008156
DOSE = .25
ATOL = 1e-10
TOL = 1e-12
PREFIXES = (300, 1000)
ARMS = ('identity', 'coarse_dose', 'direction_only', 'radial_only')
POLICY = dict(
    fraction_dose=DOSE, target_grid='eighths', tie_break_salt=SALT, prefix_ms=list(PREFIXES),
    original_contrast=.25, original_gain_hz=GAIN, comparison_atol=TOL, physical_atol_hz=ATOL,
    arms={
        'identity':'Original fixed physical 9506/t11 additional Hz.',
        'coarse_dose':'0.75*r0 + 0.25*sum(r0)*q; q is the preexisting K3 eighth-grid 20-person ownTRAIN aggregation.',
        'direction_only':'Keep original bin total and centered L2. Use the centered coarse-dose direction, falling back to the original vector if that direction is undefined.',
        'radial_only':'Keep original bin total and direction. Use the coarse-dose centered L2 where original direction exists, otherwise keep the original uniform vector.',
    },
    diagnostic_metrics='Tick-weighted class shares or one-hot integrated unique leaders. Ties and zeros are separate categories. Brier uses original balanced ownTRAIN image masses; JSD bits and accuracy MAE average 15 class/noise cells equally; response bias uses the maximum absolute marginal class-share error.',
    mechanism_support='All physical identities verified; direction retains at least 90% of coarse changed early unique leaders (count denominator only such coarse changes). Directional early fractional Brier strictly improves over identity and radial-only. Early hard-choice JSD, accuracy MAE and response bias do not worsen relative to identity. Cow92 early fractional dog-share discrepancy does not worsen.',
    limits='The same ownTRAIN responses define the target-informed dose and comparison. This is an algebraic input mechanism control, with resubstitution, not a native Wang choice/DT/RT/confidence result, predictive validation or a candidate to promote.',
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checked(ref):
    path = Path(ref['path']).resolve(strict=True)
    require(path.is_relative_to(WORK) or path.is_relative_to(ROOT), 'Bound path escaped the project')
    require(bind(path) == ref, 'Immutable input changed: ' + path.name)
    return path


def publish(output, record):
    output = output.resolve()
    require(output.is_relative_to(OUTPUT) and output.parent.is_dir(), 'Use a fresh Goal38 work result')
    require(len(json.dumps(record, allow_nan=False).encode()) < 2**20, 'Unexpected durable output size')
    with state_lock(output.with_suffix('.lock')):
        require(not output.exists(), 'Earlier registration or results remain immutable')
        write_json(output, record)
    return bind(output)


def register(output):
    cpu = time.process_time()
    scope_ref = dict(path=str(PLAN), sha256=PLAN_SHA)
    scope = read(checked(scope_ref))
    review = bind(ROOT/'research/GOAL37_K3_RESIDUAL_INFORMATION_REVIEW_20261111.json')
    proof = read(checked(review))
    prior_readout = bind(ROOT/'research/GOAL37_K3_T11_READOUT_BOUND_REVIEW_20261111.json')
    readout_proof = read(checked(prior_readout))
    require(proof['plan'] == scope_ref and proof['exact_input_reproduced'] is True
            and proof['outer_held_outcomes_scored'] is False and scope['fixed_TRAIN_signature'] == SIGNATURE
            and scope['fixed_head_sha256'] == HEAD, 'Original independently verified physical input scope required')
    inputs = {key:scope['inputs'][key] for key in ('protocol','worker_plan','phi','counts','frozen_input_report',
                                                  'frozen_inputs','head','t11_objective')}
    inputs.update(scope=scope_ref, frozen_input_independent_review=review, readout_archive_review=prior_readout,
                  oracle_feasibility=dict(path=str(FEASIBILITY),sha256=FEASIBILITY_SHA),
                  prior_descriptive_oracle_score=dict(path=str(PRIOR_SCORE),sha256=PRIOR_SCORE_SHA),
                  coarse_target_source=dict(path=str(HELPER),sha256=HELPER_SHA))
    require(readout_proof['status'] == 'verified_optimistic_headroom_for_cached_causal_readout_diagnostic'
            and readout_proof['held_human_outcomes_read'] is False, 'Independent original ownTRAIN readout proof required')
    inputs['archived_ownTRAIN_readout'] = readout_proof['producer']
    for ref in inputs.values():
        checked(ref)  # Hash data files only. The new target arrays are not opened before this registration.
    return publish(output, dict(schema='goal38_K3_direction_radial_registration_v1', status='sealed_before_new_outcomes',
                               recorded_at=datetime.now(timezone.utc).isoformat(), source=bind(__file__), task=TASK,
                               context='source_0', original_ownTRAIN_signature=SIGNATURE, ownTRAIN_images=420,
                               ownTRAIN_human_observations=8400, policy=POLICY, inputs=inputs,
                               human_target_arrays_opened=False, held_outcomes_allowed=False, new_native_paths=0,
                               local_process_seconds=time.process_time()-cpu))


def prepare_baseline(refs):
    protocol = read(checked(refs['protocol']))['tasks'][TASK]
    ctx = protocol['folds']['source'][0]
    plan = read(checked(refs['worker_plan']))
    local, = [r for r in plan['contexts'] if r['name'] == 'source_0']
    features = plan['features']
    require(ctx['train_signature'] == local['train_signature'] == SIGNATURE and local['targets'] == refs['counts']
            and local['train_rows'] == ctx['train_rows'] == 8400 and len(ctx['train_ids']) == 84
            and features['phi'] == refs['phi'] and features['classes'] == CLASSES
            and features['case_identity']['checkpoint_sha256'] == CHECKPOINT,
            'Original ownTRAIN selection or Conv3 provenance changed')
    ids = np.array([i for i,row in enumerate(features['samples']) if row['source_id'] in ctx['train_ids']])
    samples = [features['samples'][i] for i in ids]
    labels = np.array([r['label'] for r in samples])
    noise = np.array([r['noise_level'] for r in samples])
    sources = np.array([r['source_id'] for r in samples])
    require(len(ids) == 420 and not set(sources) & set(ctx['validation_ids'])
            and Counter(zip(labels,noise)) == Counter({(c,n):28 for c in range(3) for n in NOISES}),
            'Original balanced ownTRAIN cells changed')
    seal = read(checked(refs['frozen_input_report']))
    require(seal['status'] == 'TRAIN_input_diagnostic_no_model_selection' and seal['arrays'] == refs['frozen_inputs']
            and seal['mapping_sha256'] == refs['head']['sha256'] == HEAD and seal['SNN_checkpoint_sha256'] == CHECKPOINT
            and seal['ownTRAIN_signature'] == SIGNATURE and seal['held_outcomes_used'] is False
            and seal['static_clean_visual_TRAIN_q95'] == 1.0730018794008156 and seal['contrast'] == .25
            and seal['gain_multiplier'] == 16, 'Independently checked source_0 input report changed')
    for key in ('registration','objective_registration','capsule'):
        checked(seal[key])
    objective = read(checked(refs['t11_objective']))
    require(objective['status'] == 'valid' and objective['context'] == 'source_0'
            and objective['actual_output_head_sha256'] == HEAD and objective['original_TRAIN_signature'] == SIGNATURE
            and objective['ownTRAIN_native_paths'] == 420, 'Original verified t11 archive context changed')
    with np.load(checked(refs['frozen_inputs']), allow_pickle=False) as frozen:
        r0, raw, lengths = (frozen[key] for key in ('physical_additional_rates_Hz','raw_nonnegative_evidence','bin_lengths_seconds'))
        for key, expected in (('index',ids),('labels',labels),('noise',noise),('source_ids',sources)):
            np.testing.assert_array_equal(frozen[key], expected)
    phi = np.load(checked(refs['phi']), mmap_mode='r', allow_pickle=False)[ids]
    head = np.load(checked(refs['head']), allow_pickle=False)
    require(phi.shape == (420,30,256) and head.shape == (256,3) and r0.shape == raw.shape == (420,30,3)
            and all(v.dtype == np.float64 and np.isfinite(v).all() for v in (phi,head,r0,raw)),
            'Wrong original physical and feature geometry')
    np.testing.assert_array_equal(np.maximum(phi @ head, 0.), raw)
    np.testing.assert_array_equal((.25*raw+.75*raw.mean(axis=-1,keepdims=True))*GAIN, r0)
    ticks = np.rint(np.linspace(50.,1050.,31)/.1).astype(int)
    np.testing.assert_array_equal(lengths, np.diff(ticks)*.0001)
    return ids, labels, noise, sources, seal, r0, ticks


def original_targets(ref, ids, labels, noise, sources, seal):
    with np.load(checked(ref), allow_pickle=False) as z:
        full = z['full']
    require(full.shape == (540,3) and np.isfinite(full).all() and np.all(full >= 0.)
            and np.array_equal(np.flatnonzero(full.sum(1)), ids), 'Only source_0 ownTRAIN targets are admissible')
    owned = full[ids]
    weight = owned.sum(axis=1)
    shares = owned / weight[:,None]
    integer = np.rint(shares*20.).astype(np.int64)
    require(np.allclose(integer, shares*20., atol=ATOL, rtol=0.) and np.all(integer.sum(1)==20)
            and np.isclose(weight.sum(),1.,atol=TOL,rtol=0.), 'Integer 20-person target reconstruction failed')
    for i, row in enumerate(seal['per_image']):
        require((row['index'],row['label'],row['noise_level'],row['source_id']) == (ids[i],labels[i],noise[i],sources[i])
                and row['human_rows'] == row['human_valid_context_rows'] == row['human_valid_choice_count'] == 20
                and np.allclose(row['human_choice_fraction'],shares[i],rtol=0.,atol=TOL),
                'Original 20-person ownTRAIN identity or target fractions differ')
    require(len(seal['per_image']) == 420, 'Independent target support changed')
    coarse = np.asarray([coarse_target(row,(str(s),float(n),int(y))) for row,s,n,y in zip(integer,sources,noise,labels,strict=True)])
    require(np.array_equal(coarse.sum(1),np.ones(420)) and np.all(coarse >= 0.), 'The eighth-grid directions changed')
    return shares, weight, coarse


def center(values):
    centered = values - values.mean(axis=2,keepdims=True)
    centered[np.all(values == values[:,:,:1], axis=2)] = 0.
    return centered, np.linalg.norm(centered,axis=2)


def separate(r0, coarse):
    total = r0.sum(2,keepdims=True)
    shared = total/3.
    dose = (1.-DOSE)*r0 + DOSE*total*coarse[:,None,:]
    v0,n0 = center(r0)
    vd,nd = center(dose)
    direction = r0.copy()
    radial = r0.copy()
    have_direction = nd > 0.
    have_radial_axis = n0 > 0.
    direction[have_direction] = shared[have_direction] + vd[have_direction]*(n0[have_direction]/nd[have_direction])[:,None]
    radial[have_radial_axis] = shared[have_radial_axis] + v0[have_radial_axis]*(nd[have_radial_axis]/n0[have_radial_axis])[:,None]
    result = dict(zip(ARMS,(r0,dose,direction,radial),strict=True))
    proof = {}
    for name,rates in result.items():
        centered,spread = center(rates)
        target = n0 if name in ('identity','direction_only') else nd
        if name == 'radial_only':
            target = np.where(have_radial_axis, nd, n0)
        sum_error = float(np.max(np.abs(rates.sum(2)-total[...,0])))
        radius_error = float(np.max(np.abs(spread-target)))
        require(np.isfinite(rates).all() and np.all((rates >= 0.) & (rates*.0001 <= 1.))
                and np.array_equal(total[...,0] == 0., rates.sum(2) == 0.)
                and sum_error <= ATOL and radius_error <= ATOL, 'An arm failed total, radius, silence or Hz invariants')
        base, base_norm = (v0,n0) if name == 'radial_only' else (vd,nd)
        mask = (spread > ATOL) & (base_norm > ATOL)
        direction_error = float(np.max(np.abs(centered[mask] - base[mask]*(spread[mask]/base_norm[mask])[:,None]))) if np.any(mask) else 0.
        if name in ('direction_only','radial_only'):
            require(direction_error <= ATOL, 'Centered direction did not preserve its declared reference')
        proof[name] = dict(max_total_error_Hz=sum_error, max_centered_L2_error_Hz=radius_error,
                           max_centered_direction_reconstruction_error_Hz=direction_error if name in ('direction_only','radial_only') else None,
                           minimum_Hz=float(rates.min()), maximum_Hz=float(rates.max()),
                           max_native_tick_probability=float(rates.max()*.0001), silent_bins=int(np.sum(rates.sum(2)==0.)),
                           ordered_Hz_sha256=sha256(np.ascontiguousarray(rates,dtype='<f8').tobytes()).hexdigest())
    proof['singular_bins'] = dict(no_dose_direction=int((~have_direction).sum()),
                                  no_baseline_direction=int((~have_radial_axis).sum()),
                                  no_baseline_direction_but_dose_radius=int(((~have_radial_axis) & (nd>0.)).sum()))
    return result, proof


def readout(mass):
    total = mass.sum(1)
    positive = total > 0.
    peaks = mass.max(1)
    unique = positive & ((mass==peaks[:,None]).sum(1)==1)
    states = np.where(unique,mass.argmax(1),np.where(positive,3,4))
    hard = np.eye(5)[states]
    soft = np.pad(np.divide(mass,total[:,None],out=np.zeros_like(mass),where=positive[:,None]),((0,0),(0,2)))
    soft[~positive,4] = 1.
    return states, soft, hard


def report_choice(p, target, weights, labels, noise):
    brier = np.square(p-target).sum(1)
    cells = []
    for n in NOISES:
        for c in range(3):
            use = (labels==c)&(noise==n)
            require(int(use.sum()) == 28, 'Incomplete balanced cell')
            h = np.average(target[use],axis=0,weights=weights[use])
            m = np.average(p[use],axis=0,weights=weights[use])
            mix = (h+m)/2.
            cells.append(dict(class_name=CLASSES[c], noise=n, images=28, human_observations=560,
                              model_distribution=m.tolist(), human_distribution=h.tolist(),
                              jsd_bits=float(np.sum((rel_entr(h,mix)+rel_entr(m,mix))*.5)/np.log(2.)),
                              signed_accuracy_difference=float(m[c]-h[c]),
                              accuracy_mae=float(abs(m[c]-h[c])),
                              brier=float(np.average(brier[use],weights=weights[use]))))
    signed = np.average(p-target,axis=0,weights=weights)
    return dict(fractional_target_Brier=float(np.average(brier,weights=weights)),
                choice_jsd=float(np.mean([r['jsd_bits'] for r in cells])),
                accuracy_mae=float(np.mean([r['accuracy_mae'] for r in cells])),
                max_response_bias=float(np.max(np.abs(signed[:3]))), signed_response_bias=signed[:3].tolist(),
                mean_class_correct_mass=float(np.average(p[np.arange(len(p)),labels],weights=weights)),
                human_correct_fraction=float(np.average(target[np.arange(len(p)),labels],weights=weights)),
                tie_fraction=float(np.average(p[:,3],weights=weights)), zero_fraction=float(np.average(p[:,4],weights=weights)),
                cells=cells)


def prefix_reports(rates, ticks, target, weights, labels, noise):
    elapsed = (ticks-ticks[0])*.1
    reports = {}
    focal = (labels==0) & (noise==.92)
    for stop in PREFIXES:
        used = np.clip(stop-elapsed[:-1],0.,np.diff(elapsed))*.001
        masses = {name:np.einsum('ntk,t->nk',x,used) for name,x in rates.items()}
        states, arms = {}, {}
        for name,mass in masses.items():
            state, soft, hard = readout(mass)
            states[name] = state
            gap = center(rates[name])[1] @ used / (stop*.001)
            arms[name] = dict(fractional=report_choice(soft,target,weights,labels,noise),
                              winner=report_choice(hard,target,weights,labels,noise),
                              time_average_centered_L2_Hz=float(gap.mean()),
                              cow92=dict(images=int(focal.sum()),
                                         human_dog_share=float(np.average(target[focal,1],weights=weights[focal])),
                                         model_dog_share=float(np.average(soft[focal,1],weights=weights[focal])),
                                         dog_unique_leaders=int((state[focal]==1).sum()),
                                         dog_integrated_rate_mass_mean=float(mass[focal,1].mean()),
                                         mean_mass_by_class=mass[focal].mean(axis=0).tolist()))
        coarse_moved = (states['coarse_dose'] < 3) & (states['coarse_dose'] != states['identity'])
        transitions = {}
        for name,state in states.items():
            old = states['identity']
            changed = state != old
            transitions[name] = dict(changed_any_states=int(changed.sum()),
                                     changes_to_unique_leader=int((changed & (state < 3)).sum()),
                                     agrees_with_coarse_changed_unique_leader=int((coarse_moved & (state==states['coarse_dose'])).sum()),
                                     wrong_to_correct=int(((old!=labels)&(state==labels)).sum()),
                                     correct_to_wrong=int(((old==labels)&(state!=labels)).sum()))
        reports[str(stop)] = dict(prefix_ms=stop, arms=arms, transitions=transitions,
                                  coarse_changed_unique_leader_denominator=int(coarse_moved.sum()))
    return reports


def archived_native(ref, ids, labels, noise, target, weight):
    archive = read(checked(ref))
    rows = {row['index']:row for row in archive['per_path_attainable_ticks']}
    require(set(rows)==set(ids) and len(rows)==archive['exact_archived_images']==420
            and archive['held_human_outcomes_read'] is False, 'Exact ownTRAIN archive changed')
    for i,label,n in zip(ids,labels,noise,strict=True):
        row = rows[i]
        require((row['label'],row['noise']) == (label,n) and row['physical_path']['seed'] == 2026110201
                and row['physical_path']['version'] == 1, 'Original t11 source/seed alignment changed')
    state = np.array([rows[i]['original_choice'] for i in ids])
    require(set(state).issubset({-1,0,1,2}) and int((state<0).sum()) == 2, 'Original R0 omission count changed')
    state[state<0] = 4  # Both archived nonunique paths were independently verified as omissions, with no tie.
    return dict(readout=report_choice(np.eye(5)[state],target,weight,labels,noise),
                cow92_dog_choices=int(((labels==0)&(noise==.92)&(state==1)).sum()),
                original_R0_paths=420, comparison_arms_simulated=False)


def evaluate(reg_path, digest, output):
    wall, cpu = time.perf_counter(), time.process_time()
    ref = bind(reg_path)
    require(ref['sha256'] == digest and reg_path.resolve().is_relative_to(OUTPUT), 'Exact prospective registration required')
    reg = read(reg_path)
    require(reg['schema'] == 'goal38_K3_direction_radial_registration_v1' and reg['status'] == 'sealed_before_new_outcomes'
            and reg['source'] == bind(__file__) and reg['policy'] == POLICY and reg['human_target_arrays_opened'] is False
            and reg['held_outcomes_allowed'] is False, 'Registered mechanism or scope changed')
    require(not output.exists(), 'Preserve earlier result')
    inputs = reg['inputs']
    for path in inputs.values():
        checked(path)
    ids, labels, noise, sources, seal, r0, ticks = prepare_baseline(inputs)
    shares, weight, coarse = original_targets(inputs['counts'],ids,labels,noise,sources,seal)
    target = np.pad(shares,((0,0),(0,2)))
    rates, physical = separate(r0,coarse)
    reports = prefix_reports(rates,ticks,target,weight,labels,noise)
    early = reports['300']
    a = early['arms']
    numerator = early['transitions']['direction_only']['agrees_with_coarse_changed_unique_leader']
    denominator = early['coarse_changed_unique_leader_denominator']
    frac = numerator/denominator if denominator else None
    focus = a['direction_only']['cow92']
    human = focus['human_dog_share']
    guards = dict(
        directional_leader_retention=frac is not None and frac >= .90,
        early_direction_Brier_improves_over_identity_and_radial=all(
            a['direction_only']['fractional']['fractional_target_Brier'] < a[name]['fractional']['fractional_target_Brier']-TOL
            for name in ('identity','radial_only')),
        **{key+'_nonworse':a['direction_only']['winner'][key] <= a['identity']['winner'][key]+TOL
           for key in ('choice_jsd','accuracy_mae','max_response_bias')},
        cow92_dog_share_discrepancy_nonworse=abs(focus['model_dog_share']-human)<=abs(a['identity']['cow92']['model_dog_share']-human)+TOL)
    native = archived_native(inputs['archived_ownTRAIN_readout'],ids,labels,noise,target,weight)
    return publish(output, dict(schema='goal38_K3_direction_radial_ownTRAIN_mechanism_v1',
                                status='input_mechanism_guards_passed' if all(guards.values()) else 'input_mechanism_guards_not_passed',
                                registration=ref, task=TASK, context='source_0', physical=physical, reports=reports,
                                early_direction_retention=dict(numerator=numerator,denominator=denominator,fraction=frac),
                                archived_native_reference_only=native, guards=guards, scope=POLICY['limits'],
                                ownTRAIN_images=420, ownTRAIN_human_observations=8400, row_weight_sum=float(weight.sum()),
                                raw_human_rows_read=False, held_outcomes_read=False, new_fits=0, new_native_paths=0,
                                candidate_promotion_allowed=False, human_fit_accepted=False, goal_complete=False,
                                process_seconds=time.process_time()-cpu, wall_seconds=time.perf_counter()-wall))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action',required=True)
    lock = actions.add_parser('register')
    lock.add_argument('--output',type=Path,required=True)
    run = actions.add_parser('evaluate')
    run.add_argument('--registration',type=Path,required=True)
    run.add_argument('--sha256',required=True)
    run.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    print(json.dumps(register(args.output) if args.action=='register' else evaluate(args.registration,args.sha256,args.output)))
