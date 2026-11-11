"""Prospective K3 ownTRAIN-only test of a causal regional rival input."""

from argparse import ArgumentParser
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits

from behavioral.research.human_spike_bridge import choice_summary, diagnostic_probabilities, inner_assignment
from bridge.cumulative_kernel import CumulativeKernelEvidenceModel, anchored_features, frequencies
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import state_lock, write_json
from tools.protected_kinetic_api import bind, read, sha


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent / 'work'
BASE = WORK / 'pooled_human_fit_20261101'
OUTPUT = WORK / 'pooled_human_fit_20261111_v38'
TASK = '3class'
CLASSES = ['cow', 'dog', 'horse']
NOISES = (.68, .74, .8, .86, .92)
SIGNATURE = 'c7a195f91c4bb112ed11280be60c8cbda40eaffb62c1cc2a8e6d403e74f8477d'
CHECKPOINT = '616ebd934558704b008775f0004190416cc52743733284bab47b030aded5a966'
ALPHA = .01
BLEND = .25
MAJORITY = 5
PHI_TOL = 1e-12
TOL = 1e-12
GAIN_HZ = 40. * 16. / 1.0730018794008156
ARMS = ('identity', 'regional_rival', 'same_gate_uniform')
POLICY = dict(
    alpha=ALPHA, blend=BLEND, majority_of_nine=MAJORITY, projection_atol=PHI_TOL,
    comparison_tolerance=TOL, contrast=.25, protected_gain_hz=GAIN_HZ, window_ms=[50, 1050],
    gate='Full unique positive leader differs from one unique rival with at least five unique omission-view votes.',
    arm='At gated bins only, blend 25% toward the sum of the raw rates of the agreeing omission views, rescaled to the original per-bin total.',
    uniform_control='At the identical gated bins, blend 25% toward equal rates with the same original per-bin total.',
    acceptance='Strictly lower weighted fractional Brier than identity and uniform pooled and in all three original inner validation folds. No worse pooled JSD, accuracy MAE, max response bias, tie or zero versus identity. No worse clean Brier or balanced argmax accuracy for any of three heads. Cow92 dog share closer to its ownTRAIN human target.',
)


def require(test, message):
    if not test:
        raise ValueError(message)


def checked(ref):
    path = Path(ref['path']).resolve(strict=True)
    require(bind(path) == ref, 'Immutable source changed: ' + path.name)
    return path


def original_contract():
    worker_path = BASE / 'human_spike_bridge_inputs_01/3class/worker_plan.json'
    plan = read(worker_path)
    features = plan['features']
    context, = (row for row in plan['contexts'] if row['name'] == 'source_0')
    require(context['train_signature'] == SIGNATURE and context['train_rows'] == 8400
            and features['classes'] == CLASSES and features['case_identity']['checkpoint_sha256'] == CHECKPOINT,
            'Wrong original K3 visual features or ownTRAIN context')
    seal_path = ROOT / 'research/HUMAN_GUIDED_BRIDGE_LIKELIHOOD_REVIEW_20261102.json'
    seal = read(seal_path)
    review = read(checked(seal['independent_review']))
    accepted, = (row for row in review['tasks'][TASK]['contexts'] if row['name'] == 'source_0')
    checks = [row for row in accepted['accepted_inner_checks'] if row['alpha'] == ALPHA]
    require(seal['status'] == review['status'] == accepted['status'] == 'verified'
            and accepted['ownTRAIN_signature'] == SIGNATURE and review['held_target_files_opened'] is False
            and sorted(row['inner_fold'] for row in checks) == [0, 1, 2]
            and all(row['gradient_inf'] <= 1e-4 and row['loss'] <= row['initial_loss'] for row in checks),
            'Three independently accepted fixed-alpha inner heads required')
    model = checked(accepted['model'])
    inner = bind(model.with_name('source_0_inner_checkpoint.npz'))
    basis = checked(features['fixed_visual_mapping'])
    cache = read(checked(features['spike_cache_proof']))
    require(cache['status'] == 'verified' and cache['task'] == TASK and cache['cases']['trained'] == features['case_identity'],
            'Original trained first-event cache changed')
    clean = cache['splits']['train_augmented']
    return dict(worker=bind(worker_path), protocol=bind(BASE/'protocol_01.json'),
                likelihood_seal=bind(seal_path), likelihood_review=seal['independent_review'],
                inner_model=accepted['model'], inner_checkpoint=inner, basis=features['fixed_visual_mapping'],
                basis_metadata=bind(basis.with_suffix('.json')), frozen_phi=features['phi'], clean_phi=features['clean_phi'],
                clean_samples=dict(path=clean['samples_path'], sha256=clean['samples_sha256']),
                spike_cache=features['spike_cache_proof'], ownTRAIN_target=context['targets'])


def register(path):
    path = path.resolve()
    require(path.is_relative_to(OUTPUT) and path.parent.is_dir() and not path.exists(), 'Fresh Goal38 registration required')
    started = time.process_time()
    source = [bind(ROOT / name) for name in ('tools/screen_goal38_k3_regional_omission.py',
                                              'bridge/cumulative_kernel.py', 'behavioral/research/human_spike_bridge.py')]
    inputs = original_contract()
    # Hash the target container only. No human arrays are loaded in registration.
    for ref in inputs.values():
        checked(ref)
    record = dict(schema='goal38_K3_regional_omission_registration_v1', status='sealed_before_outcomes',
                  recorded_at=datetime.now(timezone.utc).isoformat(), task=TASK, context='source_0',
                  ownTRAIN_signature=SIGNATURE, policy=POLICY, sources=source, inputs=inputs,
                  outer_held_allowed=False, full_corpus_parameters_allowed=False,
                  source_or_true_label_runtime_input=False, human_target_arrays_opened=False,
                  clean_visual_rows=1122, ownTRAIN_images=420, fit_performed=False, new_native_paths=0,
                  registration_process_seconds=time.process_time()-started)
    with state_lock(path.with_suffix('.lock')):
        require(not path.exists(), 'Registration already sealed')
        write_json(path, record)
    return bind(path)


def view_rival(full, views):
    """Pointwise rates derived only from the current and previous causal bins."""
    def leader(values):
        peak = values.max(axis=-1)
        unique = (peak > 0.) & ((values == peak[..., None]).sum(axis=-1) == 1)
        return np.where(unique, values.argmax(axis=-1), -1)

    votes = leader(views)
    full_leader = leader(full)
    counts = np.stack([(votes == c).sum(axis=0) for c in range(3)], axis=-1)
    rival = counts.argmax(axis=-1)
    gate = (counts.max(axis=-1) >= MAJORITY) & (full_leader >= 0) & (rival != full_leader)
    sum_views = np.where((votes == rival[None])[..., None], views, 0.).sum(axis=0)
    total = full.sum(axis=-1, keepdims=True)
    replacement = np.zeros_like(full)
    replacement[gate] = total[gate] * sum_views[gate] / sum_views[gate].sum(axis=-1, keepdims=True)
    directional, uniform = full.copy(), full.copy()
    directional[gate] = (1.-BLEND)*full[gate] + BLEND*replacement[gate]
    uniform[gate] = (1.-BLEND)*full[gate] + BLEND*total[gate]/3.
    for arm in (directional, uniform):
        require(np.isfinite(arm).all() and np.all((arm >= 0.) & (arm*.0001 <= 1.))
                and np.array_equal(arm[~gate], full[~gate])
                and np.allclose(arm.sum(axis=-1), total[..., 0], rtol=0., atol=1e-10),
                'Regional perturbation altered support, total or valid physical Hz')
    return (full, directional, uniform), gate, rival


def rates(phi, weights):
    e = np.maximum(phi @ weights, 0.)
    return (.25*e + .75*e.mean(axis=-1, keepdims=True))*GAIN_HZ


def projection_views(values, model, projection_weights, original_phi):
    n = len(values)
    shape = (n, 30, projection_weights.shape[1])
    region = values.reshape(n*30, 400, 9)
    all_features = csr_matrix(values.reshape(n*30, 3600))
    projection = (all_features @ projection_weights).reshape(shape).cumsum(axis=1)
    full = anchored_features(projection, model.gamma)
    error = float(np.max(np.abs(full - original_phi)))
    require(error <= PHI_TOL, f'Archived full causal Phi changed: {error}')
    views = []
    for i in range(9):
        removed = (csr_matrix(region[:, :, i]) @ projection_weights[i::9]).reshape(shape).cumsum(axis=1)
        views.append(anchored_features(projection - removed, model.gamma))
    return np.stack(views), error


def visual_programs(refs):
    worker = read(checked(refs['worker']))
    protocol = read(checked(refs['protocol']))['tasks'][TASK]
    source = protocol['folds']['source'][0]
    context, = (row for row in worker['contexts'] if row['name'] == 'source_0')
    require(source['train_signature'] == context['train_signature'] == SIGNATURE and context['targets'] == refs['ownTRAIN_target'],
            'Original grouped source context changed')
    samples = worker['features']['samples']
    ids = np.array([i for i, row in enumerate(samples) if row['source_id'] in source['train_ids']])
    selected = [samples[i] for i in ids]
    require(len(ids) == 420 and len(source['train_ids']) == 84
            and not {row['source_id'] for row in selected} & set(source['validation_ids'])
            and Counter((r['label'], r['noise_level']) for r in selected) == Counter({(c, n): 28 for c in range(3) for n in NOISES}),
            'K3 ownTRAIN support changed')
    assignment = inner_assignment([dict(source_id=r['source_id'], true_label_vision=r['label']) for r in selected], 'source', 3)
    inner = np.array([assignment[r['source_id']] for r in selected])
    require(np.bincount(inner).tolist() == [150, 135, 135], 'Original inner source partitions changed')
    clean_rows = read(checked(refs['clean_samples']))
    clean_ids = np.array([i for i, row in enumerate(clean_rows) if row['noise_level'] == 0.])
    clean_selected = [clean_rows[i] for i in clean_ids]
    require(len(clean_ids) == 1122 and all(r['split'] == 'train_augmented' and r['input']['kind'] == 'generated_visual_TRAIN'
                                         for r in clean_selected)
            and not {r['source_id'] for r in clean_selected} & {r['source_id'] for r in samples}, 'Clean visual TRAIN changed')
    noisy_phi = np.load(checked(refs['frozen_phi']), mmap_mode='r', allow_pickle=False)
    clean_phi = np.load(checked(refs['clean_phi']), mmap_mode='r', allow_pickle=False)
    require(noisy_phi.shape == (540, 30, 256) and clean_phi.shape == (1122, 30, 256)
            and noisy_phi.dtype == clean_phi.dtype == np.float64, 'Frozen Phi geometry changed')
    with np.load(checked(refs['inner_checkpoint']), allow_pickle=False) as h, np.load(checked(refs['inner_model']), allow_pickle=False) as reviewed:
        heads = h['inner_weights']
        require(heads.shape == (3, 3, 256, 3) and heads.dtype == np.float64
                and np.array_equal(heads, reviewed['inner_weights']), 'Independently verified inner head weights changed')
        heads = heads[:, 2]
    model = CumulativeKernelEvidenceModel.load(checked(refs['basis']))
    require(model.representation == 'regional_sum' and list(model.classes) == CLASSES and model.weights.shape == (256, 3),
            'Exact Conv3 regional RFF basis required')
    weights = frequencies(3600, 128, model.seed) * model.inverse_rms[:, None]
    lengths = np.asarray(worker['features']['lengths_s'])
    require(np.array_equal(lengths, np.diff(np.rint(np.linspace(50.,1050.,31)/.1)*.1)/1000.), 'Physical clock changed')
    keep = {'test_noisy': dict(zip(ids, enumerate(selected))), 'train_augmented': dict(zip(clean_ids, enumerate(clean_selected)))}
    cache = read(checked(refs['spike_cache']))
    for field in ('jobs_manifest', 'inventory', 'input_audit'):
        require(sha(cache[field]) == cache[field+'_sha256'], 'Original frozen cache provenance changed')
    noisy = np.zeros((3, len(ids), 5), dtype=np.float64)
    clean = np.zeros((3, 3, len(clean_ids), 5), dtype=np.float64)
    active = np.zeros((len(ids), 30), dtype=bool)
    rivals = np.full((len(ids), 30), -1, dtype=np.int8)
    physical = np.zeros((3, len(ids), 3))
    seen = {split:set() for split in keep}
    max_error = 0.
    clean_gates = np.zeros(3, dtype=int)
    for chunk in cache['chunks']:
        path = checked(dict(path=chunk['rows_path'], sha256=chunk['rows_sha256']))
        entries = read(path)
        chosen = {split:[(j, keep[split][row['row_index']][0], row) for j, row in enumerate(entries)
                         if row['split'] == split and row['row_index'] in keep[split]] for split in keep}
        if not any(chosen.values()):
            continue
        with np.load(checked(dict(path=chunk['array_path'], sha256=chunk['sha256'])), allow_pickle=False) as archive:
            original = archive['trained__regional_sum']
        for split, rows in chosen.items():
            if not rows:
                continue
            pos = np.asarray([i for _, i, _ in rows])
            for _, i, row in rows:
                reference = keep[split][row['row_index']][1]
                require(i not in seen[split] and all(row[k] == reference[k] for k in ('source_id','label','noise_level')),
                        'Frozen Conv3 chunk sample identity changed')
                seen[split].add(i)
            values = original[[j for j, _, _ in rows]]
            require(values.shape == (len(rows), 30, 400, 3, 3) and values.dtype.kind in 'iu'
                    and np.all(values >= 0), 'Expected exact trained first-event regional counts')
            full_phi = noisy_phi[ids[pos]] if split == 'test_noisy' else clean_phi[pos]
            views, error = projection_views(values, model, weights, full_phi)
            max_error = max(max_error, error)
            for fold, head in enumerate(heads):
                local = np.flatnonzero(inner[pos] == fold) if split == 'test_noisy' else np.arange(len(pos))
                if not len(local):
                    continue
                j = pos[local]
                arms, gates, rival = view_rival(rates(full_phi[local], head), rates(views[:, local], head))
                diagnostic = [diagnostic_probabilities(arm, lengths) for arm in arms]
                if split == 'test_noisy':
                    noisy[:, j, :] = diagnostic
                    active[j] = gates
                    rivals[j] = np.where(gates, rival, -1)
                    physical[:, j, :] = [np.einsum('ntk,t->nk', arm, lengths) for arm in arms]
                else:
                    clean[fold][:, j, :] = diagnostic
                    clean_gates[fold] += int(gates.sum())
    require(seen['test_noisy'] == set(range(420)) and seen['train_augmented'] == set(range(1122)), 'Complete original feature support required')
    return ids, selected, inner, clean_selected, noisy, clean, active, rivals, physical, max_error, clean_gates


def weighted_report(counts, p, labels, noise):
    mass = counts.sum(axis=1)
    q = np.pad(counts / mass[:, None], ((0,0),(0,2)))
    result = choice_summary(counts, p, labels, noise)
    result.update(brier=float(np.average(np.square(p-q).sum(axis=1), weights=mass)),
                  max_response_bias=float(np.max(np.abs(np.average(p-q, axis=0, weights=mass)[:3]))),
                  tie_fraction=float(np.average(p[:, 3], weights=mass)), zero_fraction=float(np.average(p[:, 4], weights=mass)))
    return result


def clean_report(data, rows):
    labels = np.asarray([row['label'] for row in rows])
    target = np.eye(5)[labels]
    output = []
    for fold in data:
        scores = {}
        for name, p in zip(ARMS, fold, strict=True):
            recall = [float(np.mean(p[labels==c].argmax(1)==c)) for c in range(3)]
            scores[name] = dict(brier=float(np.mean(np.square(p-target).sum(1))), balanced_accuracy=float(np.mean(recall)), recall=recall)
        output.append(scores)
    return output


def screen(registration, expected, output):
    started, cpu = time.perf_counter(), time.process_time()
    require(sha(registration) == expected and registration.resolve().is_relative_to(OUTPUT), 'Exact prospective registration required')
    reg = read(registration)
    require(reg['status'] == 'sealed_before_outcomes' and reg['policy'] == POLICY and reg['ownTRAIN_signature'] == SIGNATURE
            and reg['human_target_arrays_opened'] is False and reg['outer_held_allowed'] is False, 'Preregistered scope changed')
    for ref in reg['sources']:
        checked(ref)
    output = output.resolve()
    require(output.is_relative_to(OUTPUT) and output.parent.is_dir() and not output.exists(), 'Fresh Goal38 result required')
    with reserve(WORK/'cpu_fit_slots', timeout=60), threadpool_limits(limits=1):
        ids, samples, inner, clean_samples, noisy, clean, active, rivals, physical, max_error, clean_gates = visual_programs(reg['inputs'])
    # Seal candidate construction by hashing its finished, outcome-independent predictions before opening any targets.
    from hashlib import sha256
    model_hash = sha256(np.ascontiguousarray(noisy, dtype='<f8').tobytes()).hexdigest()
    clean_scores = clean_report(clean, clean_samples)
    with np.load(checked(reg['inputs']['ownTRAIN_target']), allow_pickle=False) as archive:
        full, train, valid = (archive[k] for k in ('full','inner_train','inner_valid'))
    require(full.shape == (540,3) and train.shape == valid.shape == (3,540,3)
            and all(np.isfinite(x).all() and np.all(x >= 0.) for x in (full,train,valid))
            and np.array_equal(np.flatnonzero(full.sum(1)), ids), 'Only original ownTRAIN observations may enter the score')
    labels = np.asarray([row['label'] for row in samples])
    noise = np.asarray([row['noise_level'] for row in samples])
    folds = []
    for fold in range(3):
        use = inner == fold
        require(np.array_equal(np.flatnonzero(train[fold].sum(1)), ids[~use])
                and np.array_equal(np.flatnonzero(valid[fold].sum(1)), ids[use]), 'Stored inner target support changed')
        folds.append({name:weighted_report(valid[fold, ids[use]], p[use], labels[use], noise[use])
                      for name, p in zip(ARMS,noisy,strict=True)})
    pooled = {name:weighted_report(full[ids], p, labels, noise) for name, p in zip(ARMS,noisy,strict=True)}
    cow92 = (labels==0) & (noise==.92)
    human_dog = float(full[ids[cow92],1].sum()/full[ids[cow92]].sum())
    focal = dict(images=int(cow92.sum()), human_dog_share=human_dog, activated_images=int(active[cow92].any(1).sum()),
                 dog_rival_bins=int((rivals[cow92]==1).sum()),
                 model_dog_share={name:float(np.mean(p[cow92,1])) for name,p in zip(ARMS,noisy,strict=True)},
                 dog_integrated_mean_hz={name:float(np.mean(p[cow92,1])) for name,p in zip(ARMS,physical,strict=True)})
    rival_name, uniform_name = ARMS[1:]
    guards = dict(
        pooled_brier_better_than_both=all(pooled[rival_name]['brier'] < pooled[arm]['brier']-TOL for arm in ('identity',uniform_name)),
        all_inner_brier_better_than_both=all(fold[rival_name]['brier'] < fold[arm]['brier']-TOL for fold in folds for arm in ('identity',uniform_name)),
        **{k+'_nonworse':pooled[rival_name][k] <= pooled['identity'][k]+TOL for k in (
           'choice_jsd','accuracy_mae','max_response_bias','tie_fraction','zero_fraction')},
        clean_brier_nonworse_all_heads=all(fold[rival_name]['brier'] <= fold['identity']['brier']+TOL for fold in clean_scores),
        clean_accuracy_nonworse_all_heads=all(fold[rival_name]['balanced_accuracy'] >= fold['identity']['balanced_accuracy']-TOL for fold in clean_scores),
        cow92_dog_closer_to_human=abs(focal['model_dog_share'][rival_name]-human_dog) < abs(focal['model_dog_share']['identity']-human_dog)-TOL)
    passed = all(guards.values())
    result = dict(schema='goal38_K3_regional_omission_ownTRAIN_screen_v1', status='CPU_gate_passed' if passed else 'CPU_gate_not_passed',
                  registration=bind(registration), task=TASK, context='source_0', policy=POLICY,
                  ownTRAIN_images=420, ownTRAIN_observations=8400, original_grouped_inner_folds=3, clean_visual_images=1122,
                  outcome_independent_prediction_sha256=model_hash, maximum_full_Phi_reconstruction_error=max_error,
                  gated_images=int(active.any(1).sum()), gated_bins=int(active.sum()),
                  gated_rival_bins={name:int((rivals==k).sum()) for k,name in enumerate(CLASSES)},
                  clean_gated_bins_per_head=clean_gates.tolist(), focal_cow92=focal, pooled=pooled, inner_folds=folds,
                  clean_per_head=clean_scores, guards=guards, scope='OwnTRAIN cross-fit raw evidence CPU diagnostic only',
                  original_held_outcomes_read=False, raw_human_rows_read=False, new_fits=0, new_native_paths=0,
                  native_promotion_permitted=False, human_fit_accepted=False, goal_complete=False,
                  process_seconds=time.process_time()-cpu, wall_seconds=time.perf_counter()-started)
    require(len(json.dumps(result, allow_nan=False).encode()) < 2**20, 'Screen result exceeded its local output allowance')
    with state_lock(output.with_suffix('.lock')):
        require(not output.exists(), 'Keep earlier screen result immutable')
        write_json(output,result)
    return bind(output)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    action = parser.add_subparsers(dest='action', required=True)
    define = action.add_parser('register')
    define.add_argument('--registration', type=Path, required=True)
    run = action.add_parser('screen')
    run.add_argument('--registration', type=Path, required=True)
    run.add_argument('--sha256', required=True)
    run.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(register(args.registration) if args.action == 'register' else screen(args.registration,args.sha256,args.output)))
