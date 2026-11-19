"""Check whether the new class-strength point adds any raw choice benefit."""
from pathlib import Path
from datetime import datetime, timezone
from collections import Counter
import argparse
import hashlib
import importlib.util
import json
import statistics
import sys
import time


def pin(path):
    path = Path(path).resolve(); data = path.read_bytes()
    return dict(path=str(path), sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))


def checked(receipt):
    assert pin(receipt['path'])['sha256'] == receipt['sha256']
    return json.loads(Path(receipt['path']).read_bytes())


def run(path):
    reg = json.loads(path.read_bytes()); cpu = time.process_time(); wall = time.monotonic()
    for receipt in (reg['source'], *reg['pins']):
        assert pin(receipt['path'])['sha256'] == receipt['sha256']
    sys.path.insert(0, reg['repo'])
    from tools.monitor_intrinsic_filtered_wang import numerical_slot
    from tools.kaggle_parallel_vision import state_lock
    destination = Path(reg['output']); assert not destination.exists()
    with numerical_slot(state_lock, Path(reg['coordination_root'])):
        current = checked(reg['current_bank']); previous = checked(reg['nominal_bank'])
        reviewed = checked(reg['current_review']); archive = checked(reg['archive_admission'])
        bridge = checked(current['bridge_lock']); target = checked(bridge['target'])
        assert reviewed['status'] == 'passed' and reviewed['verified_bank']['sha256'] == reg['current_bank']['sha256']
        assert archive['bank']['sha256'] == reg['nominal_bank']['sha256']
        assert previous['native_controls_eligible'] is True
        assert previous['parameters'] == current['records'][1]['intrinsic_parameters']
        assert previous['geometry_sha256'] == current['records'][1]['geometry_sha256']
        assert previous['protocol_sha256'] == current['records'][1]['protocol_sha256']
        reference, candidate = [checked(r['endpoints']) for r in current['records']]
        nominal = [r for r in checked(previous['endpoints']) if r['repeat'] == 0]
        rows = dict(reference=reference, candidate=candidate, archived_nominal=nominal)
        fields = ['index','source_id','noise_level','label','repeat','native_seed','slot','expected_slot','total_neurons','geometry_sha256','native_protocol_sha256']
        mappings = {}
        for name, values in rows.items():
            assert len(values) == 720 and {r['index'] for r in values} == set(range(720))
            assert {r['repeat'] for r in values} == {0} and {r['native_seed'] for r in values} == {2026110201}
            mappings[name] = {r['index']: r for r in values}
        for index in range(720):
            assert all({k: maps[index][k] for k in fields} == {k: mappings['reference'][index][k] for k in fields} for maps in mappings.values())
        spec = importlib.util.spec_from_file_location('_verified_stdlib_scores', reg['scalar_helper']['path'])
        scalar = importlib.util.module_from_spec(spec); spec.loader.exec_module(scalar)
        scores = {name: scalar.manual_score(target, values, bridge['DT_offset_s']) for name, values in rows.items()}
        assert scores['reference'] == reviewed['independent_scores']['reference']
        assert scores['candidate'] == reviewed['independent_scores']['candidate']
        comparisons = {}
        for name in ('reference','archived_nominal'):
            left = mappings[name]; right = mappings['candidate']
            comparisons[name] = dict(
                changed_unique_choice=sum(left[i]['choice'] != right[i]['choice'] for i in range(720)),
                changed_tie=sum(left[i]['tie'] != right[i]['tie'] for i in range(720)),
                changed_timeout=sum(left[i]['timeout'] != right[i]['timeout'] for i in range(720)),
                changed_neural_latency=sum(left[i]['L_s'] != right[i]['L_s'] for i in range(720)),
                changed_gap=sum(left[i]['gap_hz'] != right[i]['gap_hz'] for i in range(720)),
                mean_absolute_neural_latency_difference_s=statistics.fmean(abs(left[i]['L_s']-right[i]['L_s']) for i in range(720) if left[i]['L_s'] is not None and right[i]['L_s'] is not None),
                transition_counts=[dict(previous=a, candidate=b, count=n) for (a,b),n in sorted(Counter((left[i]['choice'],right[i]['choice']) for i in range(720) if left[i]['choice']!=right[i]['choice']).items())])
        cells = []
        for cell in target['cells']:
            result = dict(label=cell['label'], noise=cell['noise_level'], human_accuracy=cell['choice'][cell['label']])
            for name, values in rows.items():
                selected = [r for r in values if r['label']==cell['label'] and r['noise_level']==cell['noise_level']]
                result[name] = dict(accuracy=sum(r['choice']==r['label'] for r in selected)/len(selected),
                    responses=[sum(r['choice']==c for r in selected)/len(selected) for c in range(4)])
            cells.append(result)
    output = dict(schema='W0_feedback_vs_archived_nominal_actual_R0_diagnostic_v1', status='passed',
        recorded_at=datetime.now(timezone.utc).isoformat(), registration=pin(path), source=pin(__file__),
        current_independent_review=reg['current_review'], archived_admission=reg['archive_admission'],
        original_nominal_R10_sliced_only_to_actual_repeat0=True, images=720, scores=scores,
        matched_image_stream_and_clock_fields=fields, comparisons=comparisons, class_noise_cells=cells,
        new_input_strength_has_distinct_raw_choices_vs_nominal=comparisons['archived_nominal']['changed_unique_choice']>0,
        all_five_bias_guard_still_required=True, process_CPU_seconds=time.process_time()-cpu,
        wall_seconds=time.monotonic()-wall, no_new_fits=True, no_API=True, no_new_native_run=True, accepted=False)
    destination.mkdir()
    with (destination/'report.json').open('x', encoding='utf8', newline='\n') as stream:
        json.dump(output, stream, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps(dict(status='passed', comparisons=comparisons, CPU_seconds=output['process_CPU_seconds'])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--registration', type=Path, required=True)
    run(parser.parse_args().registration)
