"""Independent scalar human/source-balanced metrics for the same native pilot."""
import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_key] = '1'
from pathlib import Path
import argparse
import json
import time

from tools.screen_class_mix_native import inputs, GUARDS
from tools.review_native_aware_choices_repair01 import response_counts, scalar_metrics
from tools.seal_nmda_charge_image_review import read, meta, write_new


def review(producer, output):
    cpu, tick = time.process_time(), time.monotonic()
    output = Path(output)
    if output.exists(): raise FileExistsError('Preserve every independent choice review')
    report = read(producer)
    assert meta(report['registration']['path']) == report['registration']
    assert meta(report['native_bank']['path']) == report['native_bank']
    reg, bank, fold, train, rows, scope = inputs(report['registration']['path'], report['native_bank']['path'])
    human = response_counts(train, True, 4)
    computed = {name: scalar_metrics(human, response_counts(rr, False, 4), 4) for name, rr in rows.items()}
    for arm, key in (('candidate', 'candidate_metrics'), ('reference', 'reference_metrics')):
        assert all(abs(v-report[key][n]) <= 1e-12 for n, v in computed[arm].items())
    guards = {g: computed['candidate'][g] <= computed['reference'][g] + 1e-12 for g in GUARDS}
    passed = scope['native_controls_eligible'] and all(guards.values())
    assert guards == report['choice_guards'] and passed == report['eligible_for_matched_TRAIN_observer_calibration']
    assert scope['pilot_TRAIN_signature'] == report['pilot_TRAIN_signature']
    assert fold['train_signature'] == report['original_ownTRAIN_signature']
    assert fold['human_human_margins'] == report['original_human_human_margins']
    result = dict(schema='independent_K4_class_mix_native_choice_review_v29', status='verified',
        producer=meta(producer), registration=report['registration'], native_bank=report['native_bank'],
        scope=scope, independent_metrics=computed, choice_guards=guards,
        eligible_for_matched_TRAIN_observer_calibration=passed,
        independent_scalar_subject_source_balancing=True, observer_fits=0,
        held_human_outcomes_read=False, best_replaced=False, human_fit_accepted=False,
        Wang_added_value_established=False, goal_complete=False,
        actual_process_seconds=time.process_time()-cpu, wall_seconds=time.monotonic()-tick)
    write_new(output, result)
    print(json.dumps(dict(status=result['status'], qualified=passed)))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--producer', type=Path, required=True); p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(); review(a.producer, a.output)
