"""Scoped admission at the second, worker-side native parameter gate."""
from tools.filtered_wang_native import require
from tools.w0_sensory_variance_contract import parameter_pair


def parameters_for_original_guard(physical, baseline, mode):
    """Project only for validation; the simulator still receives physical unchanged."""
    if physical['sensory_event_scale'] == baseline['sensory_event_scale']:
        return physical
    _, candidate = parameter_pair()
    require(mode in ('data', 'control') and physical == candidate
            and all(type(physical[k]) is type(candidate[k]) for k in candidate),
            'Only the preregistered W0 event-scale1.5 may differ at the worker gate')
    return dict(physical, sensory_event_scale=baseline['sensory_event_scale'])


OLD_GUARD = '''                physical = parameters.to_dict()
                require(physical == command["parameters"]
                        and all(lo <= physical[name] <= hi for name, (lo, hi) in BOUNDS.items())
                        and all(physical[name] == value for name, value in baseline.items() if name not in
                                {*BOUNDS, "w_minus", "effective_w_plus", "effective_w_minus"}),
                        "A sized trial changed unregistered intrinsic parameters")'''

NEW_GUARD = '''                physical = parameters.to_dict()
                from tools.w0_sensory_variance_admission import parameters_for_original_guard
                guard_parameters = parameters_for_original_guard(physical, baseline, command["mode"])
                require(physical == command["parameters"]
                        and all(lo <= guard_parameters[name] <= hi for name, (lo, hi) in BOUNDS.items())
                        and all(guard_parameters[name] == value for name, value in baseline.items() if name not in
                                {*BOUNDS, "w_minus", "effective_w_plus", "effective_w_minus"}),
                        "A sized trial changed unregistered intrinsic parameters")'''


def worker_overlay(source):
    require(source.count(OLD_GUARD) == 1 and NEW_GUARD not in source,
            'The exact original worker parameter guard must occur once')
    result = source.replace(OLD_GUARD, NEW_GUARD, 1)
    require(result.replace(NEW_GUARD, OLD_GUARD, 1) == source,
            'Unexpected change outside the scoped parameter-admission block')
    compile(result, 'W0_scoped_admission_worker.py', 'exec')
    return result
