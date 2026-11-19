"""Compile the exact RAM-only auditor boundary without loading human outcomes."""
import hashlib
import json
from pathlib import Path
import time

P = Path(__file__).resolve().parent
R = Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')

def pin(path):
    raw = path.read_bytes()
    return dict(path=str(path.resolve()), sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw))

def main():
    cpu, wall = time.process_time(), time.monotonic()
    from tools.monitor_intrinsic_filtered_wang import numerical_slot
    from tools.kaggle_parallel_vision import state_lock
    with numerical_slot(state_lock, R.parent/'work/native_intrinsic_observer_coordination'):
        from tools import w0_native_feedback_gpu as packet
        parent, source = packet.collector_function()
        marker = '    from tools.propose_final_wang_fit import save'
        assert source.count(marker) == source.count('    output.mkdir(parents=True)') == 1
        modified = source.replace(marker, marker+'\n    save = _ram_save')
        modified = modified.replace('    output.mkdir(parents=True)', '    # Independent RAM-only verification sink.')
        namespace = dict(parent.__globals__, _ram_save=lambda *args:None)
        exec(compile(modified, 'W0_feedback_RAM_review_static_preflight', 'exec'), namespace)
        assert callable(namespace['collect'])
        assert modified.count('audit.complete_inventory(') == source.count('audit.complete_inventory(')
        assert modified.count('audit.sized.verify_kinetic(') == source.count('audit.sized.verify_kinetic(')
    receipt = dict(schema='exact_W0_feedback_RAM_auditor_transform_preflight_v1', status='passed',
        source=pin(Path(__file__)), original_collector_source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        RAM_collector_source_sha256=hashlib.sha256(modified.encode()).hexdigest(),
        raw_auditor_calls_unchanged=True, collector_not_executed=True, human_outcomes_not_loaded=True,
        no_API=True, no_new_native_run=True, no_new_fits=True, accepted=False,
        process_CPU_seconds=time.process_time()-cpu, wall_seconds=time.monotonic()-wall)
    path = P/'actual_review_transform_preflight_01.json'
    with path.open('x', encoding='utf8', newline='\n') as stream:
        json.dump(receipt, stream, indent=2)
        stream.write('\n')
    print(json.dumps(dict(receipt=pin(path), CPU_seconds=receipt['process_CPU_seconds'], status='passed')))

if __name__ == '__main__':
    main()
