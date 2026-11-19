"""Retain all five prior cases; add an actual tau24/tau24 two-circuit fixture."""
from __future__ import annotations
import hashlib
from tools import fixed_half_head_timing_fixture as base
from tools.filtered_wang_native import require
FIXTURE_SHA256=base.FIXTURE_SHA256
CASES=base.CASES|{'target_tau24_pair'}

def overlay(source):
    source=base.overlay(source)
    old='"target_tau24_ba": [target,SynapticCircuit()]}'
    new='"target_tau24_ba": [target,SynapticCircuit()], "target_tau24_pair": [target,target]}'
    source=base.replace(source,old,new)
    old='("mixed_ab","target_tau24_ab","target_tau24_ba")'
    require(source.count(old)==2,'Both original saved-isolation loops must remain')
    source=source.replace(old,'("mixed_ab","target_tau24_ab","target_tau24_ba","target_tau24_pair")')
    compile(source,'decision/sized_kinetic_validation.py','exec');return source
def target_parameters():
    from decision.synaptic_precision import SynapticCircuit
    result=base.target_parameters();actual=SynapticCircuit(excitatory_tau_ms=24.).to_dict()
    result['target_tau24_pair']=[dict(actual),dict(actual)];return result
def verify_additional_cases(archive,root,gate,cfg,sized):
    from decision.validation import _trial_snapshot
    require(set(gate['cases'])==CASES,'All six CPU/CUDA cases are mandatory')
    for name,params in target_parameters().items():require(gate['cases'][name]['parameters']==params,'Actual tau24 fixture parameters differ')
    for name in ('mixed_ab','target_tau24_ab','target_tau24_ba','target_tau24_pair'):
        batch=sized.load_archive(archive.verified[root+f'cpu_{name}.npz'])
        for slot in range(2):
            path=root+f'cpu_{name}_isolated_{slot}.npz'
            require(path in archive.verified and gate['cases'][name][f'isolated_slot_{slot}']['passed'],'Saved isolated fixture missing')
            actual=sized.load_archive(archive.verified[path])
            require(sized.compare_snapshots(actual,_trial_snapshot(batch,slot,cfg))['passed'],'Isolated circuit differs from its batched CPU counterpart')
def verifier(sized):
    _,source=base.verifier(sized)
    old='set(gate["cases"]) == {"default", "mixed_ab", "mixed_ba", "target_tau24_ab", "target_tau24_ba"}'
    new='set(gate["cases"]) == {"default", "mixed_ab", "mixed_ba", "target_tau24_ab", "target_tau24_ba", "target_tau24_pair"}'
    source=base.replace(source,old,new)
    namespace=dict(vars(sized),verify_additional_cases=verify_additional_cases,sized=sized)
    exec(compile(source,__file__+':strict_six_cases','exec'),namespace)
    return namespace['verify_kinetic'],source
