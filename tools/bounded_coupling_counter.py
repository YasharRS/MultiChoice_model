"""Same-input simpler counters for the protected H head and two new couplings.

These are measured independent event counters, never full/reduced Wang paths.
No behavioral outcomes, calibration or candidate selection are used here.
"""
import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[_name] = '1'
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
from behavioral.pilot.common import read, sha
from behavioral.research.bernoulli_race import simulate, RaceSetting
from bridge.native_aware_capsule import EvidenceCapsule
from tools.kaggle_parallel_vision import write_json

REG = ROOT/'research/BOUNDED_COUPLING_COUNTER_20261103_v29.json'
CASES = ('source_0', 'coupling_positive', 'coupling_negative')
PHASE = 'bounded_coupling_TRAIN_paired_R3_images'


def bind(path):
    return dict(path=str(Path(path).resolve()), sha256=sha(path))


def bound(spec):
    if bind(spec['path']) != spec:
        raise ValueError('Registered counter input changed')
    return read(spec['path'])


def slots_from_plan(plan):
    ids = plan['coverage']['image_indices']
    slots = np.full((len(ids), 3), -1, dtype=int)
    positions = {index: at for at, index in enumerate(ids)}
    seen = set()
    for batch in plan['batches']:
        if batch['phase'] != PHASE:
            continue
        for slot, item in enumerate(batch['items']):
            if item is None:
                continue
            key = item['index'], item['repeat']
            if key in seen or key[0] not in positions or key[1] not in (0, 1, 2) or item['expected_slot'] != slot:
                raise ValueError('Duplicate or misaligned actual native slot')
            seen.add(key)
            slots[positions[key[0]], key[1]] = slot
    if seen != {(index, repeat) for index in ids for repeat in (0, 1, 2)}:
        raise ValueError('Complete original R3 input assignments required')
    return ids, slots


def register():
    if REG.exists():
        raise FileExistsError('Preserve prospective comparator registration')
    execution = ROOT/'research/NATIVE_AWARE_NATIVE_EXECUTION_20261103_v29.json'
    ex = read(execution)
    jobs = bound(ex['jobs_manifest'])
    first = jobs['jobs'][0]
    original_seal = ROOT/'research/SIMPLE_TEMPORAL_RACE_REVIEW_20261103_v29.json'
    seal = read(original_seal)
    value = dict(schema='prospective_bounded_coupling_same_input_counters_v29',
                 registered_at=datetime.now(timezone.utc).isoformat(),
                 native_execution=bind(execution), native_jobs=ex['jobs_manifest'],
                 capsule=bind(first['evidence_origin_manifest']), checkpoint_sha256=first['expected_checkpoint_sha256']['3class'],
                 extra_manifest=bind(Path(first['evidence_origin_manifest']).parent.parent/'coupling_evidence/manifest.json'),
                 original_counter_stage=bind(original_seal), original_counter_bank=seal['raw_bank'],
                 original_counter_scalar_review=seal['independent_scalar_replay'],
                 source_sha256={n:sha(ROOT/n) for n in ('tools/bounded_coupling_counter.py',
                     'tools/check_bounded_coupling_counter.py', 'behavioral/research/bernoulli_race.py',
                     'tools/check_simple_race_control.py', 'bridge/native_aware_capsule.py')},
                 cases=list(CASES), expected_counter_paths=14580, settings_per_case=12,
                 free_settings='Exactly the previous eight human-blind Sobol initial counter points, not old outcome-selected settings.',
                 fixed_input_settings=[dict(gain=16., contrast=.25, bound=b) for b in (8, 32, 64, 128)],
                 stream_seed=2026110307, stream_generator='Original PCG64 full template, paired across all three heads/settings; not claimed equal to CUDA randomness.',
                 input_scope='Same 135 source_0 ownTRAIN images/all5noise, raw first-spike/RFF head evidence, fixed cleanTRAIN q95, 30 ordered bins, 50-1050ms window and actual native R3 slot matrix.',
                 head_supervision='Parent H uses human-TRAIN supervision. Two bounded directions add no new human fit; neither is visual-only STDP learning.',
                 interpretation='Independent Bernoulli event-counter comparator, not full/light Wang, exact LBA/LCA or a causal recurrence ablation. Gap is counter-event rate, not neuronal firing.',
                 fairness='Raw initial data only. Equal ownTRAIN calibration and own-head tuning are still required before any human-fit/added-value comparison. No winner or necessity claim from this bank.',
                 forecast_bytes=40*1024**2, save_reserve_bytes=512*1024**2,
                 new_Wang_paths=0, new_human_fits=0, raw_human_outcomes_read=False,
                 held_evaluation_performed=False, human_fit_accepted=False, Wang_added_value_established=False, goal_complete=False)
    write_json(REG, value)
    return value


def inputs(reg):
    for name, digest in reg['source_sha256'].items():
        if sha(ROOT/name) != digest:
            raise ValueError('Registered comparator source changed')
    jobs = bound(reg['native_jobs'])
    plans = [slots_from_plan(job['native_plan']) for job in jobs['jobs']]
    ids, slots = plans[0]
    if len(ids) != 135 or any(other_ids != ids or not np.array_equal(other_slots, slots)
                              for other_ids, other_slots in plans[1:]):
        raise ValueError('All heads must use identical actual native stimulus/slot support')
    cap = EvidenceCapsule(Path(reg['capsule']['path']).parent, reg['capsule']['sha256'], '3class', reg['checkpoint_sha256'])
    if bind(cap.root.parent/'coupling_evidence/manifest.json') != reg['extra_manifest']:
        raise ValueError('Different bounded head payload')
    bank = bound(reg['original_counter_bank'])
    review = bound(reg['original_counter_scalar_review'])
    if review['status'] != 'verified' or review['bank'] != reg['original_counter_bank']:
        raise ValueError('The original independently verified counter law is required')
    old = next(bound(t) for t in bank['tasks'] if Path(t['path']).parent.name == '3class')
    if bind(old['stream_template']['path']) != old['stream_template']:
        raise ValueError('Paired counter random streams changed')
    template = np.load(old['stream_template']['path'], allow_pickle=False)
    points = [dict(id=c['id'], setting=c['setting'], unit_point=c['unit_point'], point_type='human_blind_initial')
              for c in old['candidates']]
    points += [dict(id='fixed-input-bound-'+str(s['bound']), setting=s, unit_point=None, point_type='exact_native_input')
               for s in reg['fixed_input_settings']]
    if len(points) != 12 or len(old['candidates']) != 8:
        raise ValueError('Exactly eight free and four matched-input settings required')
    return cap, ids, slots, old, template, points


def run(output):
    start, cpu = time.monotonic(), time.process_time()
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError('Do not repeat an unchanged measurement')
    reg = read(REG)
    if shutil.disk_usage(ROOT).free < reg['forecast_bytes']+reg['save_reserve_bytes']:
        raise OSError('Preserve the native output/save reserve first')
    cap, ids, slots, old, template, points = inputs(reg)
    output.mkdir(parents=True)
    entries = []
    for case in CASES:
        evidence = cap.arrays[case]['test_noisy'][ids]
        q95 = cap.cases[case]['positive_scale95']
        for point in points:
            setting = RaceSetting(**point['setting'])
            result = simulate(evidence, slots, q95, setting, template)
            path = output/(case+'_'+point['id']+'.jsonl')
            with path.open('x', encoding='utf-8') as stream:
                for at, index in enumerate(ids):
                    sample = cap.samples['test_noisy'][index]
                    for repeat in (0, 1, 2):
                        row = dict(index=index, repeat=repeat, slot=int(slots[at, repeat]),
                                   source_id=sample['source_id'], label=sample['label'], noise_level=sample['noise_level'],
                                   choice=int(result['choice'][at, repeat]), tie=bool(result['tie'][at, repeat]),
                                   timeout=bool(result['timeout'][at, repeat]), evidence_case=case,
                                   mapping_sha256=cap.cases[case]['mapping_sha256'], setting=point['setting'],
                                   CPU_stream_template_sha256=old['stream_template']['sha256'],
                                   model='independent_Bernoulli_race_control', full_native_Wang=False)
                        for field in ('L_s', 'gap_hz', 'signed_gap_hz'):
                            value=result[field][at, repeat]
                            row[field]=float(value) if np.isfinite(value) else None
                        value=result['causal_counter_rates_hz'][at, repeat]
                        row['causal_counter_rates_hz']=value.tolist() if np.isfinite(value).all() else None
                        stream.write(json.dumps(row,separators=(',', ':'),allow_nan=False)+'\n')
            entries.append(dict(evidence_case=case, mapping_sha256=cap.cases[case]['mapping_sha256'],
                                point=point, endpoint=bind(path), actual_counter_paths=405))
            progress=dict(status='running', pid=os.getpid(), phase='same_input_simpler_counter_measurement',
                          models_done=len(entries), models_total=36, actual_counter_paths=len(entries)*405,
                          new_Wang_paths=0, new_human_fits=0)
            write_json(output/'progress.json',progress)
            print(json.dumps(progress),flush=True)
    result=dict(schema='raw_bounded_coupling_counter_bank_v29', status='independent_scalar_review_pending',
                registration=bind(REG), image_indices=ids, slots=slots.tolist(), stream_template=old['stream_template'],
                positive_scale95=cap.cases['source_0']['positive_scale95'], entries=entries,
                actual_counter_paths=len(entries)*405, actual_process_seconds=time.process_time()-cpu,
                wall_seconds=time.monotonic()-start, new_Wang_paths=0, new_human_fits=0,
                raw_human_outcomes_read=False, held_evaluation_performed=False,
                human_fit_accepted=False, Wang_added_value_established=False, goal_complete=False)
    if result['actual_counter_paths'] != reg['expected_counter_paths']:
        raise ValueError('Incomplete prospective counter coverage')
    write_json(output/'manifest.json',result)
    write_json(output/'progress.json',dict(progress,status='terminal_measurement_review_pending'))
    return result


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--register',action='store_true')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if not args.register and args.output is None:
        parser.error('--output is required for measurement')
    if args.register:
        result=register()
    else:
        from tools.cpu_fit_slots import reserve
        with reserve(ROOT.parent/'work/cpu_fit_slots',timeout=60):
            result=run(args.output)
    print(json.dumps({n:result[n] for n in ('schema','status','actual_counter_paths') if n in result}))
