"""Independent raw-count rates and scalar acceptance for nominal-control reuse."""
import argparse
from pathlib import Path
import json
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
from behavioral.research.case_locked_readout import apply_policy
from tools.audit_archived_operating_controls import bind, bound, load_inputs, control_data
from tools.kaggle_parallel_vision import write_json


def scalar_preference(items, predictions, k):
    ids = [i for i, item in enumerate(items) if item['control'] == 'preferred']
    unique = sum(int(predictions[i]) >= 0 for i in ids) / len(ids)
    accuracy = sum(int(predictions[i]) == items[i]['preferred'] for i in ids) / len(ids)
    recall = []
    for label in range(k):
        group = [i for i in ids if items[i]['preferred'] == label]
        recall.append(sum(int(predictions[i]) == label for i in group) / len(group) if group else 0.)
    return dict(n=len(ids), unique_fraction=unique, preferred_accuracy=accuracy, recall=recall,
                eligible=unique >= .5 and accuracy > 1/k and all(v > 0 for v in recall))


def review(producer, output):
    producer, output = Path(producer).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError('Preserve every independent operating-point review')
    tick, cpu = time.monotonic(), time.process_time()
    data = bound(bind(producer))
    expected = []
    for reg, task, spec, job, inv, physical in load_inputs(data['registration']['path']):
        k = int(task[0])
        for candidate_id in spec['shortlist']:
            case = next(c for c in data['cases'] if c['task'] == task and c['historical_candidate_id'] == candidate_id)
            candidate = next(c for c in job['native_plan']['candidates'] if c['id'] == candidate_id)
            if case['circuit'] != candidate['circuit'] or case['current_readout'] != spec['current_readout']:
                raise ValueError('Physical candidate or registered readout changed')
            background = preferred = None
            for b in job['native_plan']['batches']:
                if b['setting']['id'] != candidate_id:
                    continue
                counts, clock, path, meta = control_data(inv, b, k)
                # Prefix with a zero to compute each exact500-tick causal sum.
                sums = np.pad(np.cumsum(counts, axis=-1, dtype=np.int64), ((0,0),(0,0),(1,0)))
                right = np.arange(1, counts.shape[-1]+1)
                left = np.maximum(0, right-500)
                rates = (sums[..., right] - sums[..., left]).astype(np.float64) / 12.
                decoded = apply_policy(rates, clock, spec['current_readout'], window_ms=1000.)
                if b['phase'] == 'background_control':
                    background = sum(not bool(v) for v in decoded['timeout'])
                elif b['phase'] == 'rotating_control':
                    preferred = scalar_preference(b['items'], decoded['choice'], k)
                else:
                    raise ValueError('An image trajectory entered nominal-only review')
                saved = next(v for v in case['controls'] if v['batch'] == b['index'])
                if saved['raw'] != path or abs(saved['maximum_causal_rate_hz'] - float(rates.max())) > 1e-12:
                    raise ValueError('Independent raw-count rate calculation differs')
            if background != case['background_crossings'] or any(preferred[n] != case['preferred_control'][n] for n in preferred):
                raise ValueError('Independent scalar control acceptance differs')
            supported = background <= 1 and preferred['eligible']
            if supported != case['prior_control_supported'] or case['unchanged_physical_core_sources'] != physical:
                raise ValueError('Prior physical eligibility or core provenance differs')
            expected.append(dict(task=task, historical_candidate_id=candidate_id, circuit=case['circuit'],
                prior_control_supported=supported, status='verified', current_seed_revalidation_required=True))
    if len(data['cases']) != len(expected):
        raise ValueError('Unknown or repeated control case')
    result = dict(schema='independent_historical_nominal_operating_point_transfer_v29', status='verified',
        producer=bind(producer), registration=data['registration'], checked=expected,
        human_outcomes_read=False, old_human_scores_not_transferred=True, new_native_paths=0,
        new_human_fits=0, no_current_seed_qualification_claim=True, no_best_promotion=True,
        human_fit_accepted=False, goal_complete=False, actual_process_seconds=time.process_time()-cpu,
        wall_seconds=time.monotonic()-tick)
    write_json(output, result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--producer', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    answer = review(args.producer, args.output)
    print(json.dumps(dict(status=answer['status'], supported=sum(v['prior_control_supported'] for v in answer['checked']))))
