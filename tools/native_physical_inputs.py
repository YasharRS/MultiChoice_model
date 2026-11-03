"""Prepare simulator-only targets from sealed old and new ownTRAIN banks.

Human-trained head programs are a separate held-head family. No subject
table, target choice count or observation calibration is read here.
"""
from pathlib import Path
import numpy as np
from behavioral.pilot.common import read, sha
from bridge.frozen_case_capsule import FrozenCaseEvidenceCapsule
from bridge.incumbent_wang_capsule import EvidenceCapsule
from behavioral.research.native_physical_critic import WIDTHS
from tools.fit_pooled_observation import read_native
from tools.kaggle_parallel_vision import write_json

ROOT = Path(__file__).resolve().parents[1]


def bind(path):
    return dict(path=str(Path(path).resolve()), sha256=sha(path))


def bound(spec):
    if bind(spec['path']) != spec:
        raise ValueError('Sealed physical-helper input changed')
    return read(spec['path'])


def load_arrays(spec):
    if bind(spec['path']) != spec:
        raise ValueError('Frozen native-response arrays changed')
    with np.load(spec['path'], allow_pickle=False) as z:
        return {name: z[name].copy() for name in z.files}


def native_arrays(bank_spec, jobs_spec, goal, task, family, allowed):
    bank, jobs = bound(bank_spec), bound(jobs_spec)
    if (bank['status'] != 'verified' or bank['jobs_manifest_sha256'] != jobs_spec['sha256']
            or not all(j['status'] == 'verified' for j in bank['jobs'])):
        raise ValueError('Independently complete native physical bank required')
    job = next(j for j in jobs['jobs'] if j['tasks'] == [task])
    if family == 'W0':
        spec = goal['tasks'][task]
        cap = FrozenCaseEvidenceCapsule(Path(spec['capsule_manifest']['path']).parent,
                spec['capsule_manifest']['sha256'], task, spec['identity']['checkpoint_sha256'])
        case = 'causal-kernel'
    else:
        cap = EvidenceCapsule(Path(job['evidence_origin_manifest']).parent,
                job['evidence_capsule']['manifest_sha256'], task, job['expected_checkpoint_sha256'][task])
        case = 'source_0'
    k = int(task[0])
    blocks, origins, physical = [], [], set()
    for entry in bank['candidates']:
        if entry['task'] != task:
            continue
        if not entry['readout_eligible'] or entry['native_repeats_per_image'] != 3:
            raise ValueError('Ineligible native controls or incomplete repetitions')
        setting, ids = entry['candidate'], entry['image_indices']
        if (setting['window_ms'] != 1000. or setting['evidence_case'] != case
                or bind(entry['endpoint_path'])['sha256'] != entry['endpoint_sha256']):
            raise ValueError('Native program scope or endpoint bytes changed')
        samples = [cap.samples['test_noisy'][i] for i in ids]
        if not {s['source_id'] for s in samples}.issubset(allowed):
            raise ValueError('Foreign or held-human source entered native helper')
        raw = cap.arrays[case]['test_noisy'][ids]
        c, gain = setting['contrast'], setting['gain']
        hz = (c*raw+(1-c)*raw.mean(axis=-1, keepdims=True))*40*gain/cap.cases[case]['positive_scale95']
        if not np.isfinite(hz).all() or (hz < 0).any():
            raise ValueError('Invalid physical Hz schedule; never clip it')
        pars = np.tile([np.log2(gain/goal['tasks'][task]['reference_candidate']['gain']), c-1.,
             setting['circuit']['w_plus']-1.6, setting['circuit']['inhibition_scale']-1.], (len(ids), 1))
        rows = read_native(entry['endpoint_path'])
        q, lookup, seen = np.zeros((len(ids), k+2)), {i: n for n, i in enumerate(ids)}, set()
        for row in rows:
            key = row['index'], row['repeat']
            if key in seen or row['index'] not in lookup or row['repeat'] not in (0, 1, 2):
                raise ValueError('Missing/duplicate actual native response')
            seen.add(key)
            at = lookup[row['index']]
            if any(row[field] != samples[at][other] for field, other in
                   (('source_id', 'source_id'), ('label', 'label'), ('noise_level', 'noise_level'))):
                raise ValueError('Source/class/noise alignment changed')
            np.testing.assert_allclose(row['input_mean_hz'], np.average(hz[at], axis=0, weights=WIDTHS), rtol=0, atol=1e-10)
            path = row['physical_native_path']
            identity = tuple(path[n] for n in ('ref', 'version', 'batch', 'slot', 'seed'))
            if identity in physical:
                raise ValueError('A native physical trial was counted twice')
            physical.add(identity)
            choice = row['choice']
            if not ((0 <= choice < k and not row['tie'] and not row['timeout'])
                    or (choice == -1 and bool(row['tie']) != bool(row['timeout']))):
                raise ValueError('Invalid native choice/tie/timeout status')
            column = choice if choice >= 0 else k if row['tie'] else k+1
            q[at, column] += 1./3
        if seen != {(i, r) for i in ids for r in (0, 1, 2)}:
            raise ValueError('Exactly three actual native repeats per image required')
        blocks.append(dict(targets=q, rates=hz, parameters=pars, source_ids=np.array([s['source_id'] for s in samples]),
              point_ids=np.full(len(ids), setting['id']), labels=np.array([s['label'] for s in samples]),
              noise=np.array([s['noise_level'] for s in samples]), sample_indices=np.array(ids)))
        origins.append(dict(candidate=setting, endpoint=bind(entry['endpoint_path']), native_rows=len(rows),
                    static_clean_TRAIN_q95=cap.cases[case]['positive_scale95'], mapping_sha256=cap.cases[case]['mapping_sha256'],
                    setting_basis_sha256=setting['mapping_sha256'], human_supervised_head=family == 'H'))
    if not blocks:
        raise ValueError('Native task programs missing')
    return {name: np.concatenate([b[name] for b in blocks]) for name in blocks[0]}, origins


def prepare(registration, output):
    reg = read(registration)
    for name, digest in reg['source_sha256'].items():
        if sha(ROOT/name) != digest:
            raise ValueError('Registered physical-helper source changed: '+name)
    old_review, old = bound(reg['native_critic_TRAIN_review']), bound(reg['old_prepared'])
    goal = bound(reg['goal'])
    if old_review['status'] != 'verified' or old_review['held_human_evaluation_performed']:
        raise ValueError('Frozen-feature and original ownTRAIN native proof required')
    tasks = {}
    for task, item in old['tasks'].items():
        original = load_arrays(item['inputs'])
        sealed = bound(old_review['tasks'][task]['producer_result'])
        if sealed['inputs'] != item['inputs']:
            raise ValueError('Original independently replayed data differ')
        allowed = set(item['TRAIN_proof']['source_ids'])
        added, origins = native_arrays(reg['W0_native_bank'], reg['W0_jobs'], goal, task, 'W0', allowed)
        if set(original['point_ids']) & set(added['point_ids']):
            raise ValueError('A physical program was duplicated across old/new banks')
        combined = {n: np.concatenate((original[n], added[n])) for n in original}
        path = output/(task+'_inputs.npz')
        np.savez_compressed(path, **combined)
        transfer = None
        if task == '3class':
            h, horigins = native_arrays(reg['H_native_bank'], reg['H_jobs'], goal, task, 'H', allowed)
            hp = output/(task+'_held_head.npz')
            np.savez_compressed(hp, **h)
            transfer = dict(inputs=bind(hp), origins=horigins, family='both_human_TRAIN_source0_programs_held_together',
                            rows=len(h['targets']), used_for_model_selection=False)
        tasks[task] = dict(inputs=bind(path), context='source_0', rows=len(combined['targets']),
                  classes=item['classes'], original_verified_arrays=item['inputs'], old_rows=len(original['targets']),
                  new_W0_origins=origins, TRAIN_proof=item['TRAIN_proof'], held_head=transfer,
                  training_points=sorted(set(map(str, combined['point_ids']))), raw_human_rows_loaded=False)
    prepared = dict(schema='physical_native_response_prepared_v29', status='prepared', registration=bind(registration),
                    tasks=tasks, new_native_paths=0, held_human_outcomes_used=False)
    write_json(output/'prepared.json', prepared)
    return prepared
