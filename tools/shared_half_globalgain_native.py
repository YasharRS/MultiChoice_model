"""Explicit global DATA gain on the unqualified half-head at fixed tauE24.

The inherited input identity names the canonical unscaled evidence/base model.
DATA rates use declared global_sensory_gain_by_role, then unchanged relative class gains. Full request,
physical identities and proofs bind both; no qualified head lock is invented.
"""
from __future__ import annotations
from tools.registered_cowdog24_gain_contract import install,REGISTRY_SHA256
install()
import hashlib,inspect
import numpy as np
from tools import shared_rank_one_wang_native as parent
from tools.filtered_wang_native import digest,require,gain_spec,validate_gain_spec,zero_gain_spec
PARENT_SHA256='42ac1a9cf80d77ffce05f0b5e9c612096e2581251570c657d673ff0018e9855d'
REQUEST_SCHEMA='fixed_half_K3_globalgain_native_request_v1'
MODE='exploratory_fixed_half_head_global_sensory_gain_tau24_R1'
REQUEST_FILE=parent.REQUEST_FILE
ASSET_FILE=parent.ASSET_FILE
ROLES=parent.ROLES
EXTRA_FIELDS={'parameters_by_role','class_gain_spec_by_role','research_head_status','parent_R3_review_sha256',
              'timing_review_sha256','parent_tau24_review_sha256','correction_proposal_sha256','registered_gain_registry_sha256','global_sensory_gain_by_role'}
REQUEST_FIELDS=parent.REQUEST_FIELDS|EXTRA_FIELDS
HALF_EVIDENCE_SHA256='506fe51a8b62e0a83bd03851e327b5dd8a9992d997be899f3837e7a2211e3d74'
HALF_HEAD_SHA256='584fe0554e74815aa493f34ed3079ec05b5772e2f2a8afcd3be0d0ea18578010'
PARENT_REVIEW_SHA256='c80641f6b01819dd043c8d4a8e281cf6369a1bce4f65c30ac5b81b557daf8706'
TIMING_REVIEW_SHA256='2c0e6c3ae3a818c29ac45d4f8633ab6f9a88bcaa3b589d2819426ca5479ec15d'
PARENT_TAU24_REVIEW_SHA256='32760de2d56a520e26ccd1a8657e7c537f0cd03150790e314463cbb1bf33d9c5'
PROPOSAL_SHA256='27c24de6a00197175dbe1d212c25d242251dfa9ed07f88a1a457eca1cef57f90'

def _parent_pin():
    from pathlib import Path
    require(hashlib.sha256(Path(parent.__file__).read_bytes()).hexdigest()==PARENT_SHA256,'Frozen parent routing changed')
def parent_contract(request):
    result={k:request[k] for k in parent.REQUEST_FIELDS};result.update(schema=parent.REQUEST_SCHEMA,mode=parent.MODE);return result
def parameters_by_role():
    from decision.synaptic_precision import SynapticCircuit
    value=SynapticCircuit(excitatory_tau_ms=24.).to_dict()
    return dict(reference=dict(value),candidate=dict(value))
def class_gain_specs():
    return dict(reference=gain_spec([0.,.05],3),candidate=gain_spec([0.,.05],3))

def global_gains():
    return dict(reference=1.0,candidate=0.5)
def validate_request(request):
    require(isinstance(request,dict) and set(request)==REQUEST_FIELDS and request['schema']==REQUEST_SCHEMA and request['mode']==MODE,
            'Explicit per-role shared-strength tau24 contract required')
    parent.validate_request(parent_contract(request))
    require(request['parameters_by_role']==parameters_by_role() and request['class_gain_spec_by_role']==class_gain_specs()
        and request['research_head_status']=='unqualified_R3_research_head_neutral_tie_SEM_unresolved'
        and request['parent_R3_review_sha256']==PARENT_REVIEW_SHA256 and request['timing_review_sha256']==TIMING_REVIEW_SHA256
        and request['parent_tau24_review_sha256']==PARENT_TAU24_REVIEW_SHA256 and request['correction_proposal_sha256']==PROPOSAL_SHA256 and request['registered_gain_registry_sha256']==REGISTRY_SHA256
        and request['input_identity']['candidate_evidence']==HALF_EVIDENCE_SHA256 and request['input_identity']['candidate_head']==HALF_HEAD_SHA256,
        'Only the frozen half-head, actual tau24 and single registered lower-dose global-gain point are eligible')
    require(request['global_sensory_gain_by_role']==global_gains()
        and all(type(v) is float for v in request['global_sensory_gain_by_role'].values()),
        'Exactly registered finite float DATA gains1.0/.5 required')
    for value in request['class_gain_spec_by_role'].values():validate_gain_spec(value,3)
    return request
def load_inputs(code,capsule,job,geometry,protocol,plan):
    _parent_pin();source=inspect.getsource(parent.load_inputs);scope=dict(vars(parent),validate_request=validate_request)
    exec(compile(source,__file__+':pinned_load_inputs','exec'),scope)
    return scope['load_inputs'](code,capsule,job,geometry,protocol,plan)
validate_role=parent.validate_role
def route_evidence(mode,original,index,role,inputs):
    row=parent.route_evidence(mode,original,index,role,inputs)
    return scaled_input_evidence(inputs.candidate[index],inputs.request,role) if mode=='data' else row

def scaled_input_evidence(evidence,request,role):
    validate_request(request);validate_role(role)
    value=np.asarray(evidence)
    require(value.dtype==np.float64 and value.shape in ((30,3),(540,30,3))
        and np.isfinite(value).all() and np.all(value>=0.),'Frozen finite K3 evidence required')
    factor=request['global_sensory_gain_by_role'][role]
    return value if factor==1.0 else value*factor
def head_identity(base_identity,request,role,*,mode='data'):
    validate_request(request);validate_role(role,mode=mode)
    if mode=='anchor':return base_identity
    return digest(dict(schema='fixed_half_K3_globalgain_physical_identity_v1',base_identity=base_identity,experiment_sha256=digest(request),
        role=role,mode=mode,native_parameters=request['parameters_by_role'][role],class_gain_spec=request['class_gain_spec_by_role'][role],
        global_sensory_gain=request['global_sensory_gain_by_role'][role] if mode=='data' else 1.0))
def proof_metadata(request,role,mode):
    validate_request(request);validate_role(role,mode=mode)
    value=parent.proof_metadata(parent_contract(request),role,mode)
    if mode=='anchor':return value
    value.update(head_intervention_sha256=digest(request),head_DATA_applied=mode=='data',
        input_role='nominal_technical_fixture' if mode=='control' else 'fixed_half_globalgain_'+role+'_DATA',
        registered_global_sensory_gain=request['global_sensory_gain_by_role'][role],
        global_sensory_gain_applied=request['global_sensory_gain_by_role'][role] if mode=='data' else 1.0,
        global_sensory_gain_scope='DATA_only_before_unchanged_relative_class_scaling',
        fixed_head_globalgain_parameters_sha256=digest(request['parameters_by_role'][role]),
        fixed_head_globalgain_class_scaling_sha256=digest(request['class_gain_spec_by_role'][role]),fixed_head_globalgain_schema=REQUEST_SCHEMA)
    return value
def raw_metadata(request,role,mode):return {k:np.asarray('' if v is None else v) for k,v in proof_metadata(request,role,mode).items()}
def configure_role(runner,role):
    validate_role(role);request=validate_request(runner.head_inputs.request)
    runner.head_role=role;runner.class_gain_spec=request['class_gain_spec_by_role'][role];return role
def validate_command(request,role,mode,parameters,spec):
    validate_request(request);validate_role(role,mode=mode);validate_gain_spec(spec,3,zero=mode=='anchor')
    expected=request['input_identity']['intrinsic_parameters'] if mode=='anchor' else request['parameters_by_role'][role]
    expected_spec=zero_gain_spec(3) if mode=='anchor' else request['class_gain_spec_by_role'][role]
    require(parameters==expected and spec==expected_spec,'Exact actual tau24/per-role strength required; original anchors remain theta0/zero')
def validate_stage(request,role,spec,parameters,repeats,phase,thresholds):
    validate_command(request,role,'data',parameters,spec)
    require(list(repeats)==[0] and all(type(x) is int for x in repeats) and phase=='all' and list(thresholds)==[25.],
            'Exactly full540 paired R1 with fixed strict25Hz readout required')
def _reroute(source):
    old='from tools.shared_rank_one_wang_native import ';new='from tools.shared_half_globalgain_native import '
    require(source.count(old)==1,'Frozen worker import boundary changed')
    result=source.replace(old,new,1);compile(result,'shared_half_globalgain_overlay.py','exec');return result
def worker_overlay(source):_parent_pin();return _reroute(parent.worker_overlay(source))
def staged_overlay(source):_parent_pin();return _reroute(parent.staged_overlay(source))
