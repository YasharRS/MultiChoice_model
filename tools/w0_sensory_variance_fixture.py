"""Admit one sensory-event variance change on the frozen 4000-cell W0 model.

Technical pulses are explicit physical p=0/1 inputs, not the mean-matched human
condition. They validate event amplitude/transport independently of the separate
rate-dose calculation. Original three fixture cases and all physical checks stay.
"""
import hashlib
import inspect
from tools.fixed_half_head_timing_fixture import replace
from tools.filtered_wang_native import require

FIXTURE_SHA256='bef1cd659e00edf60ed3882e129279b55f28fd82a3de1411d8cb51fe7847f774'
CASES={'default','mixed_ab','mixed_ba','variance_ab','variance_ba','variance_pair'}
ISOLATION_CASES=('mixed_ab','variance_ab','variance_ba','variance_pair')


def parameter_pair():
    from decision.synaptic_precision import SynapticCircuit
    reference=SynapticCircuit(nmda_conductance_scale=.8705756446119527,tau_nmda_ms=115.)
    candidate=SynapticCircuit(nmda_conductance_scale=.8705756446119527,tau_nmda_ms=115.,sensory_event_scale=1.5)
    return reference,candidate


def target_parameters():
    a,b=(value.to_dict() for value in parameter_pair())
    return dict(variance_ab=[a,b],variance_ba=[b,a],variance_pair=[b,b])


def overlay(source):
    require(hashlib.sha256(source.encode()).hexdigest()==FIXTURE_SHA256,'Frozen physical fixture changed')
    source=replace(source,'    return {"default": [SynapticCircuit()] * 2, "mixed_ab": [low, high], "mixed_ba": [high, low]}',
        '    reference=SynapticCircuit(nmda_conductance_scale=.8705756446119527,tau_nmda_ms=115.)\n'
        '    candidate=SynapticCircuit(nmda_conductance_scale=.8705756446119527,tau_nmda_ms=115.,sensory_event_scale=1.5)\n'
        '    return {"default": [SynapticCircuit()] * 2, "mixed_ab": [low, high], "mixed_ba": [high, low],\n'
        '            "variance_ab": [reference,candidate], "variance_ba": [candidate,reference], "variance_pair": [candidate,candidate]}')
    before='''    for slot, parameters in enumerate(cases["mixed_ab"]):
        isolated = build_fixture(single_inputs(*inputs, slot), parameters=[parameters])
        parity = compare_snapshots(_snapshot(isolated), _trial_snapshot(expected["mixed_ab"], slot, cfg))
        report["cases"]["mixed_ab"][f"isolated_slot_{slot}"] = parity
        del isolated
        gc.collect()
'''
    after='''    for case_name in ("mixed_ab","variance_ab","variance_ba","variance_pair"):
        for slot, parameters in enumerate(cases[case_name]):
            isolated = build_fixture(single_inputs(*inputs, slot), parameters=[parameters])
            snapshot = _snapshot(isolated)
            np.savez_compressed(root / f"cpu_{case_name}_isolated_{slot}.npz", **snapshot)
            parity = compare_snapshots(snapshot, _trial_snapshot(expected[case_name], slot, cfg))
            report["cases"][case_name][f"isolated_slot_{slot}"] = parity
            del isolated
            gc.collect()
'''
    source=replace(source,before,after)
    source=replace(source,'report["cases"]["mixed_ab"][f"isolated_slot_{slot}"]["passed"] for slot in range(cfg.batch_size))',
        'report["cases"][case_name][f"isolated_slot_{slot}"]["passed"]\n'
        '        for case_name in ("mixed_ab","variance_ab","variance_ba","variance_pair") for slot in range(cfg.batch_size))')
    compile(source,'decision/sized_kinetic_validation.py','exec')
    return source


def verify_additional_cases(archive,root,gate,cfg,sized):
    from decision.validation import _trial_snapshot
    require(set(gate['cases'])==CASES,'Exactly all six physical cases required')
    for name,parameters in target_parameters().items():
        require(gate['cases'][name]['parameters']==parameters,'W0 reference/event variance parameters changed')
    for name in ISOLATION_CASES:
        batch=sized.load_archive(archive.verified[root+f'cpu_{name}.npz'])
        for slot in range(2):
            path=root+f'cpu_{name}_isolated_{slot}.npz'
            require(path in archive.verified and gate['cases'][name][f'isolated_slot_{slot}']['passed'],'Saved CPU isolation witness missing')
            actual=sized.load_archive(archive.verified[path])
            require(sized.compare_snapshots(actual,_trial_snapshot(batch,slot,cfg))['passed'],'Actual isolated case differs from the batched CPU case')


def verifier(sized):
    source=inspect.getsource(sized.verify_kinetic)
    source=replace(source,'set(gate["cases"]) == {"default", "mixed_ab", "mixed_ba"}',
        'set(gate["cases"]) == {"default", "mixed_ab", "mixed_ba", "variance_ab", "variance_ba", "variance_pair"}')
    source+='\n    verify_additional_cases(archive,root,gate,cfg,sized)\n'
    namespace=dict(vars(sized),verify_additional_cases=verify_additional_cases,sized=sized)
    exec(compile(source,__file__+':six_W0_variance_cases','exec'),namespace)
    return namespace['verify_kinetic'],source
