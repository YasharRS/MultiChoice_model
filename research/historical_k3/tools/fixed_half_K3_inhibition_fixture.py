"""Retain all six prior kinetic cases; add exact selected/inhibition AB and BA."""
from tools import shared_half_globalgain_fixture as base
from tools.filtered_wang_native import require
FIXTURE_SHA256=base.FIXTURE_SHA256
CASES=base.CASES|{'target_tau24_inh105_ab','target_tau24_inh105_ba'}

def overlay(source):
    source=base.overlay(source)
    old='"target_tau24_pair": [target,target]}'
    new=('"target_tau24_pair": [target,target], '
         '"target_tau24_inh105_ab": [target,SynapticCircuit(excitatory_tau_ms=24.,inhibition_scale=1.05)], '
         '"target_tau24_inh105_ba": [SynapticCircuit(excitatory_tau_ms=24.,inhibition_scale=1.05),target]}')
    source=base.base.replace(source,old,new)
    old='("mixed_ab","target_tau24_ab","target_tau24_ba","target_tau24_pair")'
    require(source.count(old)==2,'Both original isolation loops must remain')
    source=source.replace(old,'("mixed_ab","target_tau24_ab","target_tau24_ba","target_tau24_pair","target_tau24_inh105_ab","target_tau24_inh105_ba")')
    compile(source,'decision/sized_kinetic_validation.py','exec')
    return source

def target_parameters():
    from decision.synaptic_precision import SynapticCircuit
    result=base.target_parameters()
    a=SynapticCircuit(excitatory_tau_ms=24.).to_dict()
    b=SynapticCircuit(excitatory_tau_ms=24.,inhibition_scale=1.05).to_dict()
    result.update(target_tau24_inh105_ab=[a,b],target_tau24_inh105_ba=[b,a])
    return result

def verify_additional_cases(archive,root,gate,cfg,sized):
    from decision.validation import _trial_snapshot
    require(set(gate['cases'])==CASES,'All eight original plus actual-candidate cases mandatory')
    for name,params in target_parameters().items():
        require(gate['cases'][name]['parameters']==params,'Actual inhibition target/default runtime parameters differ')
    for name in ('mixed_ab','target_tau24_ab','target_tau24_ba','target_tau24_pair','target_tau24_inh105_ab','target_tau24_inh105_ba'):
        batch=sized.load_archive(archive.verified[root+f'cpu_{name}.npz'])
        for slot in range(2):
            path=root+f'cpu_{name}_isolated_{slot}.npz'
            require(path in archive.verified and gate['cases'][name][f'isolated_slot_{slot}']['passed'],'Saved isolated fixture missing')
            actual=sized.load_archive(archive.verified[path])
            require(sized.compare_snapshots(actual,_trial_snapshot(batch,slot,cfg))['passed'],'Isolated target circuit differs from batched CPU counterpart')

def verifier(sized):
    _,source=base.verifier(sized)
    old='set(gate["cases"]) == {"default", "mixed_ab", "mixed_ba", "target_tau24_ab", "target_tau24_ba", "target_tau24_pair"}'
    new='set(gate["cases"]) == {"default", "mixed_ab", "mixed_ba", "target_tau24_ab", "target_tau24_ba", "target_tau24_pair", "target_tau24_inh105_ab", "target_tau24_inh105_ba"}'
    source=base.base.replace(source,old,new)
    namespace=dict(vars(sized),verify_additional_cases=verify_additional_cases,sized=sized)
    exec(compile(source,__file__+':strict_eight_cases','exec'),namespace)
    return namespace['verify_kinetic'],source
