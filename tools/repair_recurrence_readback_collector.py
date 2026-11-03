"""Correct only an independent background-rate expectation, without GPU reruns."""
from pathlib import Path
from datetime import datetime, timezone

from tools.seal_nmda_charge_image_review import read, meta, write_new

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT.parent / 'work/kaggle_parallel_vision/20261031t201300z-recurrence-iofix-20261103t191024z'


def main():
    reg = ROOT / 'research/RECURRENCE_READBACK_COLLECTOR_REPAIR_20261103_v29.json'
    if reg.exists():
        raise FileExistsError('Preserve every cause-specific collector revision')
    old = ROOT / 'tools/review_standalone_readback.py'
    raw = old.read_text(encoding='utf-8')
    target = """            if 'background_e' in owner:count=1600
            elif 'background_i' in owner:count=400
            else:raise ValueError('Unknown native Poisson source')
            return np.repeat([2400.*p['background_scale'] for p in parameters],count)"""
    replacement = """            k=int(np.asarray(rates).shape[2])
            if k not in (3,4):raise ValueError('Declared three/four-choice rate geometry required')
            if 'background_e' in owner:
                # Original model: selected E cells receive2392Hz and the
                # nonselective E cells2400Hz, before the global background scale.
                result=[]
                for p in parameters:
                    result.extend([2392.*p['background_scale']]*(k*240))
                    result.extend([2400.*p['background_scale']]*(1600-k*240))
                return np.asarray(result,dtype=np.float64)
            if 'background_i' in owner:
                return np.repeat([2400.*p['background_scale'] for p in parameters],400)
            raise ValueError('Unknown native Poisson source')"""
    if raw.count(target) != 1:
        raise ValueError('Unexpected original independent background expectation')
    verifier = ROOT / 'tools/review_standalone_readback_v2.py'
    with verifier.open('x', encoding='utf-8', newline='\n') as f:
        f.write(raw.replace(target, replacement))
    collector = ROOT / 'tools/collect_recurrence_nominal_iofix_v2.py'
    previous = ROOT / 'tools/collect_recurrence_nominal_iofix.py'
    code = previous.read_text(encoding='utf-8')
    code = code.replace('from tools.review_standalone_readback import verify_receipt',
                        'from tools.review_standalone_readback_v2 import verify_receipt')
    old_call = "    base=output.parent/'original_physics_review.json'\n    physical=collect_original(jobs,state,base)"
    new_call = """    base=state.parent/'verified_01/original_physics_review.json'
    physical=read(base)
    if (physical['status']!='verified' or physical['jobs_manifest']!=meta(jobs)
            or physical['terminal_state']!=meta(state)):
        raise ValueError('Exact already completed independent physics review required')
    original_registration=read(ROOT/'research/TRUE_RECURRENCE_IO_CONTROLLER_20261103_v29.json')
    if meta(ROOT/'tools/collect_recurrence_nominal.py')['sha256']!=original_registration['source_sha256']['tools/collect_recurrence_nominal.py']:
        raise ValueError('Original physical-review interpretation changed')
    for entry in physical['jobs']:
        if meta(entry['inventory']['path'])!=entry['inventory']:
            raise ValueError('Previously reviewed exact terminal inventory changed')"""
    if code.count(old_call) != 1:
        raise ValueError('Unexpected original collector call')
    code = code.replace(old_call, new_call)
    with collector.open('x', encoding='utf-8', newline='\n') as f:
        f.write(code)
    physical = read(RUN / 'verified_01/original_physics_review.json')
    assert physical['status'] == 'verified' and physical['new_native_control_paths'] == 400
    write_new(reg, dict(schema='cause_verified_local_recurrence_readback_collector_repair_v29',
        registered_at=datetime.now(timezone.utc).isoformat(),
        failure_log=meta(RUN / 'recurrence_controller_logs/0061-independent-native-collection.log'),
        original_physics_review=meta(RUN / 'verified_01/original_physics_review.json'),
        original_collector=meta(previous), original_independent_verifier=meta(old),
        actual_model_parameter_source=meta(ROOT / 'decision/tunable.py'),
        demonstrated_cause='The independent readback checker incorrectly expected2400Hz for every E cell. The unchanged model explicitly uses2392Hz for K*240 selective E cells and2400Hz for remaining E cells, each times background_scale. Actual GPU readback matches that piecewise vector.',
        source_sha256={str(p.relative_to(ROOT)).replace('\\','/'): meta(p)['sha256'] for p in (verifier, collector)},
        physical_sources_modified=False, native_outputs_modified=False, GPU_retries=0,
        scientific_tolerances_changed=False, variable_tolerance_remains=1e-13,
        acceptance_unchanged=True, original_good_physics_review_reused_not_rerun=True,
        required_independent_actual_receipts=84, new_human_fits=0,
        human_fit_accepted=False, Wang_added_value_established=False, goal_complete=False))
    print(reg)


if __name__ == '__main__':
    main()
