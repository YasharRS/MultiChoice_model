"""Add actual tau24 CPU/CUDA cases without changing the original dynamics.

The old three fixtures remain. Two target/default permutations and their saved
isolated CPU snapshots make the additional admission independently replayable.
"""
from __future__ import annotations
import hashlib,inspect
from tools.filtered_wang_native import require

FIXTURE_SHA256='bef1cd659e00edf60ed3882e129279b55f28fd82a3de1411d8cb51fe7847f774'
CASES={'default','mixed_ab','mixed_ba','target_tau24_ab','target_tau24_ba'}

def replace(source,old,new):
    require(source.count(old)==1,'Frozen fixture boundary changed: '+old[:90])
    return source.replace(old,new,1)

def overlay(source):
    require(hashlib.sha256(source.encode()).hexdigest()==FIXTURE_SHA256,'Only the frozen sized fixture may be extended')
    source=replace(source,'    return {"default": [SynapticCircuit()] * 2, "mixed_ab": [low, high], "mixed_ba": [high, low]}',
        '    target=SynapticCircuit(excitatory_tau_ms=24.)\n'
        '    return {"default": [SynapticCircuit()] * 2, "mixed_ab": [low, high], "mixed_ba": [high, low],\n'
        '            "target_tau24_ab": [SynapticCircuit(),target], "target_tau24_ba": [target,SynapticCircuit()]}')
    before='''    for slot, parameters in enumerate(cases["mixed_ab"]):
        isolated = build_fixture(single_inputs(*inputs, slot), parameters=[parameters])
        parity = compare_snapshots(_snapshot(isolated), _trial_snapshot(expected["mixed_ab"], slot, cfg))
        report["cases"]["mixed_ab"][f"isolated_slot_{slot}"] = parity
        del isolated
        gc.collect()
'''
    after='''    for case_name in ("mixed_ab","target_tau24_ab","target_tau24_ba"):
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
        '        for case_name in ("mixed_ab","target_tau24_ab","target_tau24_ba") for slot in range(cfg.batch_size))')
    compile(source,'decision/sized_kinetic_validation.py','exec')
    return source

def target_parameters():
    from decision.synaptic_precision import SynapticCircuit
    a=SynapticCircuit().to_dict();b=SynapticCircuit(excitatory_tau_ms=24.).to_dict()
    return dict(target_tau24_ab=[a,b],target_tau24_ba=[b,a])

def verify_additional_cases(archive,root,gate,cfg,sized):
    from decision.validation import _trial_snapshot
    require(set(gate['cases'])==CASES,'Exactly original3 plus actual target2 cases required')
    for name,params in target_parameters().items():
        require(gate['cases'][name]['parameters']==params,'Actual target/default runtime parameters differ')
    for name in ('mixed_ab','target_tau24_ab','target_tau24_ba'):
        batch=sized.load_archive(archive.verified[root+f'cpu_{name}.npz'])
        for slot in range(2):
            name_in_archive=root+f'cpu_{name}_isolated_{slot}.npz'
            require(name_in_archive in archive.verified and gate['cases'][name][f'isolated_slot_{slot}']['passed'],
                'Saved isolated physical replica witness missing')
            actual=sized.load_archive(archive.verified[name_in_archive])
            require(sized.compare_snapshots(actual,_trial_snapshot(batch,slot,cfg))['passed'],
                'Isolated CPU snapshot does not independently match its batched target/default replica')

def verifier(sized):
    # Caller authenticates this exact approved auditor source through modules().
    source=inspect.getsource(sized.verify_kinetic)
    source=replace(source,'set(gate["cases"]) == {"default", "mixed_ab", "mixed_ba"}',
        'set(gate["cases"]) == {"default", "mixed_ab", "mixed_ba", "target_tau24_ab", "target_tau24_ba"}')
    source += '\n    verify_additional_cases(archive,root,gate,cfg,sized)\n'
    namespace=dict(vars(sized),verify_additional_cases=verify_additional_cases,sized=sized)
    exec(compile(source,__file__+':strict_added_cases','exec'),namespace)
    return namespace['verify_kinetic'],source
