"""Freeze the independent review only after the unique collector is terminal."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path

B = Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
R = Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
O = B / 'output/filtered_wang_fit_20261118_01'
I = B / 'output/filtered_wang_fit_20261118_01_independent'
P = Path(__file__).resolve().parent
FINAL = O / 'W0_sensory_variance_fixed_finalizer_01'

def read(path):
    return json.loads(Path(path).read_bytes())

def pin(path):
    path = Path(path).resolve()
    raw = path.read_bytes()
    return dict(path=str(path), sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw))

def checked(receipt):
    assert pin(receipt['path'])['sha256'] == receipt['sha256']
    return read(receipt['path'])

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--validate-only', action='store_true')
    args = parser.parse_args()
    plan = read(P/'actual_result_review_plan_01.json')
    for receipt in [plan['source'], plan['scalar_helper'], plan['launcher'], plan['lifecycle'], *plan['pins']]:
        assert pin(receipt['path'])['sha256'] == receipt['sha256'], receipt['path']
    if args.validate_only:
        print(json.dumps(dict(status='static_review_inputs_validated_without_scoring', future_completion=str(FINAL/'completion_record.json'), fits=0, submissions=0)))
        return
    runtime = read(FINAL/'runtime.json')
    assert runtime['status'] == 'native_R1_bank_scored_pending_independent_review'
    spec = importlib.util.spec_from_file_location('_review_lifecycle_for_terminal_check', plan['lifecycle']['path'])
    life = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(life)
    assert not life.pid_alive(runtime['pid']), 'The original collector is still live; poll its existing handle.'
    completion = read(FINAL/'completion_record.json')
    assert completion['status'] == runtime['status'] and completion['accepted'] is False
    bank = checked(completion['native_bank'])
    destination = Path(plan['output'])
    assert not destination.exists() and not Path(str(destination)+'_operational_01').exists()
    registration = dict(plan, registered_at=datetime.now(timezone.utc).isoformat(),
        terminal_runtime=pin(FINAL/'runtime.json'), completion_record=pin(FINAL/'completion_record.json'),
        preparation=pin(Path(bank['deployment']['path']).with_name('local_preparation.json')))
    registration['pins'] = [*plan['pins'], registration['terminal_runtime'], registration['completion_record'],
        registration['preparation'], completion['native_bank'], completion['scope_review'], bank['inventory'], bank['deployment']]
    path = P/'actual_result_review_registration_01.json'
    with path.open('x', encoding='utf8', newline='\n') as stream:
        json.dump(registration, stream, indent=2)
        stream.write('\n')
    print(json.dumps(dict(registration=pin(path), scoring_performed=False, submissions=0)))

if __name__ == '__main__':
    main()
