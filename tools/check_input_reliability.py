"""Check every actual frozen input/slot before any new GPU submission."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools.build_shared_variability_jobs import checked_reference
from tools.input_reliability_source import PARENTS, derive
from behavioral.pilot.common import sha, write
from behavioral.research.input_reliability_plan import make_plan, SETTINGS, NATIVE_SEED, DATA_PHASE
from behavioral.research.input_reliability_validation import evidence as independent
from bridge.input_reliability_capsule import batch_input
from decision.config import WangConfig


def check(output):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError('Preserve prior input checks')
    code = ['bridge/input_reliability_capsule.py', 'behavioral/research/sensory_variability.py', 'tools/input_reliability_source.py', 'tools/check_input_reliability.py']
    for kind, (name, _) in PARENTS.items():
        target = name.replace('input_compression', 'input_reliability')
        if (ROOT/target).read_bytes() != derive((ROOT/name).read_bytes(), kind):
            raise ValueError('New source changed beyond scoped sensory hooks')
        code.append(target)
    tasks = {}; bytes_estimate = 0; parents = {}
    for task in ('3class', '4class'):
        parent, capsule, candidate, _, _, sizes, _ = checked_reference(task); parents[task] = parent
        cfg = WangConfig(int(task[0]), batch_size=20, seed=NATIVE_SEED, stim_on_ms=50, stim_off_ms=1050)
        conditions = []
        for spec in SETTINGS[task]:
            plan = make_plan(capsule, task, candidate, [spec]); seen = set(); maximum_error = maximum_rate = 0.
            for batch in plan['batches']:
                e, gain, valid, parameters, schedule, audit = batch_input(capsule, batch, cfg)
                expected = np.zeros_like(e)
                for slot, item in enumerate(batch['items']):
                    if item is None:
                        if np.any(e[slot]):
                            raise ValueError('Padded slot received sensory input')
                        continue
                    if 'control' in item:
                        hz = np.zeros(cfg.n_choices) if item['control'] == 'background' else np.full(cfg.n_choices, 40.)
                        if item['control'] == 'preferred':
                            hz[:] = 40*(1-.256/(cfg.n_choices-1)); hz[item['preferred']] = 40*(1+.256)
                        expected[slot] = hz/gain
                    else:
                        raw = capsule.evidence(candidate['evidence_case'], item)
                        expected[slot] = independent(raw, batch['setting']['input_reliability'], item, task, capsule.classes, capsule.cases[candidate['evidence_case']]['positive_scale95'])
                        if batch['phase'] == DATA_PHASE:
                            if item['index'] in seen or item['expected_slot'] != slot:
                                raise ValueError('Duplicate or shifted actual source/noise slot')
                            sample = capsule.samples['test_noisy'][item['index']]
                            if any(sample[n] != item[n] for n in ('source_id', 'label', 'noise_level')):
                                raise ValueError('Actual image/label/noise alignment changed')
                            seen.add(item['index'])
                np.testing.assert_allclose(e, expected, rtol=1e-10, atol=1e-12)
                maximum_error = max(maximum_error, float(np.max(np.abs(e-expected))))
                maximum_rate = max(maximum_rate, float(schedule.max()))
                if np.any(schedule[:500]) or np.any(schedule[10500:]):
                    raise ValueError('Input escaped 50–1050ms modeled evidence window')
            if seen != set(range(180*cfg.n_choices)):
                raise ValueError('Incomplete actual presented-stimulus coverage')
            conditions.append(dict(spec=spec, batches=len(plan['batches']), actual_noisy_images=len(seen), maximum_rate_hz=maximum_rate, maximum_independent_input_error=maximum_error, plan_sha256=plan['plan_sha256']))
            bytes_estimate += sizes['fixed'] + int(np.ceil(2.5*len(plan['batches'])*sizes['max_batch'])) + 10*1024**2
        tasks[task] = dict(conditions=conditions, fixed_checkpoint=parent['expected_checkpoint_sha256'][task], capsule_sha256=parent['evidence_capsule']['manifest_sha256'])
    result = dict(status='verified_CPU_inputs_only', GPU_qualified=False, actual_neural_simulations=0, tasks=tasks,
        source_sha256={n: sha(ROOT/n) for n in code}, forecast_all_published_bytes=bytes_estimate,
        all_actual_slots_and_source_noise_alignment_checked=True, zero_padding_and_window_boundaries_checked=True,
        source_equations_and_reference_fixtures_unchanged=True, no_raw_human_data=True)
    write(output, result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); result = check(args.output)
    print(json.dumps(dict(status=result['status'], forecast=result['forecast_all_published_bytes'])))
