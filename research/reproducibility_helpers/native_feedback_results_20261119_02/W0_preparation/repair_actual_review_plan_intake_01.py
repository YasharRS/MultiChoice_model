"""Keep the original R10 stream plan while strictly checking actual R1 rows."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

B = Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
I = B / 'output/filtered_wang_fit_20261118_01_independent'
P = Path(__file__).resolve().parent

def pin(path):
    raw = path.read_bytes()
    return dict(path=str(path.resolve()), sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw))

def write(path, source):
    with path.open('x', encoding='utf8', newline='\n') as stream:
        stream.write(source)

def main():
    previous = I/'review_actual_W0_feedback_R1_01.py'
    current = I/'review_actual_W0_feedback_R1_02.py'
    source = previous.read_text(encoding='utf8')
    old = "    assert len(plan['repeats']) == 1"
    assert source.count(old) == 1
    source = source.replace(old, "    assert sum(part['repeat'] == 0 for part in plan['repeats']) == 1")
    compile(source, str(current), 'exec')
    write(current, source)
    tests = (P/'test_actual_result_review_01.py').read_text(encoding='utf8')
    assert tests.count('review_actual_W0_feedback_R1_01.py') == 1
    tests = tests.replace('review_actual_W0_feedback_R1_01.py', 'review_actual_W0_feedback_R1_02.py')
    tests += '''

def test_full_frozen_R10_plan_does_not_turn_R1_rows_into_ten_repeats():
    rows, target, identity, plan = fixture()
    for rep in range(1, 10):
        future = copy.deepcopy(plan['repeats'][0])
        future['repeat'] = rep
        plan['repeats'].append(future)
    review.validate_rows(rows, target, identity, plan)

def test_duplicate_repeat_zero_in_physical_plan_is_rejected():
    rows, target, identity, plan = fixture()
    plan['repeats'].append(copy.deepcopy(plan['repeats'][0]))
    with pytest.raises(AssertionError):
        review.validate_rows(rows, target, identity, plan)
'''
    write(P/'test_actual_result_review_02.py', tests)
    registrar = (P/'register_actual_result_review_01.py').read_text(encoding='utf8')
    for old, new in [('actual_result_review_plan_01.json', 'actual_result_review_plan_02.json'),
                     ('actual_result_review_registration_01.json', 'actual_result_review_registration_02.json')]:
        assert registrar.count(old) == 1
        registrar = registrar.replace(old, new)
    write(P/'register_actual_result_review_02.py', registrar)
    plan = json.loads((P/'actual_result_review_plan_01.json').read_bytes())
    plan.update(schema='prospective_independent_W0_feedback_native_R1_review_v2', source=pin(current),
        paired_plan_intake_note='The frozen physical stream plan has10 future repetitions; this request and every reviewed output still require only actualrepeat0/720rows. Future plan entries are not observations.',
        predecessor_plan=pin(P/'actual_result_review_plan_01.json'))
    write(P/'actual_result_review_plan_02.json', json.dumps(plan, indent=2)+'\n')
    note = dict(schema='prospective_native_review_input_contract_clarification_v1',
        recorded_at=datetime.now(timezone.utc).isoformat(), previous_source=pin(previous), corrected_source=pin(current),
        original_plan=pin(P/'actual_result_review_plan_01.json'), corrected_plan=pin(P/'actual_result_review_plan_02.json'),
        cause='Original immutable stream plan contains10 repetitions although the present request executes only R1. Initial synthetic coverage tests used only a single-entry plan.',
        actual_R1_rows_seed_slots_and_full720_coverage_guards_unchanged=True,
        original_native_GPU_sources_and_request_unchanged=True, acceptance_unchanged=True,
        old_prospective_source_retained=True, results_seen=False, new_fits=0, new_native_runs=0)
    write(P/'actual_review_plan_intake_clarification_01.json', json.dumps(note, indent=2)+'\n')
    print(json.dumps(dict(source=pin(current), plan=pin(P/'actual_result_review_plan_02.json'),
        clarification=pin(P/'actual_review_plan_intake_clarification_01.json'))))

if __name__ == '__main__':
    main()
