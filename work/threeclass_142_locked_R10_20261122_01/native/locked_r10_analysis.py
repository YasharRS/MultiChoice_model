"""Evaluate exactly the prelocked selected reader; no fitting or selection."""
from pathlib import Path
import json
import numpy as np
import sys

# Use the matching portable helpers when the frozen payload is unavailable.
_public = Path(__file__).resolve().parents[3] / "publication" / "r10"
for _path in (_public / "3class", _public / "runtime"):
    if _path.is_dir():
        sys.path.append(str(_path))
from validation_analysis import read, reference, ordered_counts, evaluate, HORIZON_TICKS, CONFIG_KEYS
from native_session import file_sha, write_json
from evaluation_helpers import safe


def load_locked_bank(dataset, refdir):
    dataset = Path(dataset)
    manifest = read(dataset / 'dataset_manifest.json')
    assert manifest['status'] == 'complete_verified' and len(manifest['batches']) == 50
    pieces = []; ids = []; phases = []; reps = []; seeds = []
    for batch in manifest['batches']:
        path = dataset / (batch['name'] + '.npz')
        assert file_sha(path) == batch['raw_sha256']
        with np.load(path, allow_pickle=False) as z:
            c = z['pool_counts']
            assert c.shape == (128, 3, 30000) and c.dtype == np.uint16
            assert int(z['collector_observed_ticks']) == 30000
            pieces.append(c[:, :, :HORIZON_TICKS].copy())
            ids.extend(z['image_indices_0'].tolist()); phases.extend(z['phase'].tolist())
            reps.extend([int(z['repeat'])]*128); seeds.extend([int(z['seed'])]*128)
    counts = np.concatenate(pieces); del pieces
    bank = dict(ids=np.asarray(ids), phases=np.asarray(phases), repeats=np.asarray(reps),
                seeds=np.asarray(seeds), ordered={})
    for width in [20., 50.]:
        bank['ordered'][width] = ordered_counts(counts, width)
    del counts
    bank['ref'], bank['spec'], bank['mapping'] = reference(refdir)
    return bank


def assess(dataset, refdir, out, protocol):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    bank = load_locked_bank(dataset, refdir)
    assert bank['mapping'] == protocol['confidence_mapping']
    config = {key: float(protocol['reader'][key]) for key in CONFIG_KEYS}
    row, arrays = evaluate(bank, config, capture=True)
    assert row['native_trials'] == 5400 and row['C1_total'] == 4180
    assert len(row['per_repeat_metrics']) == 10 and set(arrays['repeat']) == set(range(10))
    for repeat in range(10):
        ids = arrays['image_indices_0'][arrays['repeat'] == repeat]
        assert len(ids) == len(set(ids)) == 540 and sorted(ids.tolist()) == list(range(540))
    np.savez_compressed(out / 'locked_reader_arrays.npz', **arrays)
    write_json(out / 'locked_reader.json', safe(row))
    guards = []
    for r in row['per_repeat_metrics']:
        basic = bool(r['controls']['eligible'] and r['response_fraction'] >= .95
            and r['pre_stimulus_crossings'] == 0 and r['all_cells_defined']
            and r['accuracy_percent'] > 100/3 and min(r['class_recalls']) > 0)
        guards.append(dict(repeat=r['repeat'], native_controls_and_response_pass=basic,
            confidence_C1_guard_pass=r['confidence_C1_coverage'] >= .95,
            complete_registered_reader_guard_pass=r['technical_eligible'],
            C1_defined=r['C1_defined'], C1_total=r['C1_total'],
            choice_strict_8p14_pass=r['accuracy_MAE_pp'] < 8.14))
    numeric = bool(row['accuracy_MAE_pp'] <= protocol['acceptance']['choice_MAE_pp']
                   and row['DT_MAE_ms'] <= protocol['acceptance']['DT_MAE_ms'])
    summary = dict(status='complete_pending_independent_raw_QA_and_uncertainty',
        mode='prospectively_locked142_fresh_actual_R10', data_images=540,
        repeats_per_image=10, native_trials=5400, data_launches=50,
        fixed_reader=row, reader_config=config, readers_tested=1,
        acceptance=dict(primary_numeric_pass=numeric,
            stricter_choice_8p14_pass=row['accuracy_MAE_pp'] < 8.14,
            native_controls_and_response_all_repeats_pass=all(g['native_controls_and_response_pass'] for g in guards),
            confidence_C1_guard_all_repeats_pass=all(g['confidence_C1_guard_pass'] for g in guards),
            complete_registered_reader_guards_all_repeats_pass=all(g['complete_registered_reader_guard_pass'] for g in guards),
            confidence_secondary=True, formal_final_acceptance_claimed=False,
            independent_raw_QA_and_uncertainty_report_required=True,
            rule='Primary MAE and reader guards reported separately; no failed repeat removed or substituted.'),
        repeat_guards=guards, confidence_mapping=bank['mapping'], confidence_window_ms=50.,
        DT_offset_s=protocol['DT_offset_s'], confidence_C1_mask_fixed=True,
        decision_deadline_ms=566.7, actual_native_horizon_ms=3000.,
        circuit_refitted=False, input_refitted=False, reader_refitted=False,
        confidence_mapping_refitted=False, DT_offset_refitted=False,
        repeat_selection=False, repeat_replacement=False, new_images_holdout=False,
        no_historical_repeat_included=True,
        dataset_manifest_sha256=file_sha(Path(dataset)/'dataset_manifest.json'))
    # The runner also embeds this return value in result.json. Normalize nested
    # NumPy controls once so both receipts contain the same JSON values.
    summary = safe(summary)
    write_json(out / 'summary.json', summary)
    print('LOCKED_R10_FIXED_READER_COMPLETE ' + json.dumps(safe(dict(
        choice_MAE_pp=row['accuracy_MAE_pp'], DT_MAE_ms=row['DT_MAE_ms'],
        confidence_MAE_points=row['confidence_MAE_points'], technical_eligible=row['technical_eligible'],
        native_trials=5400, readers=1))), flush=True)
    return summary
