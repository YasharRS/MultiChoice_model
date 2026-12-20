"""Two explicitly distinct human-supervised input heads at fixed tauE24/gain1.

input_identity is the authenticated canonical half-head base. The complete
request/physical identities additionally bind each actual head and evidence.
Only candidate DATA uses the new shared weights; anchors/controls stay original.
"""
from __future__ import annotations
from tools.registered_cowdog24_gain_contract import install,REGISTRY_SHA256
install()
import hashlib,inspect,copy
from pathlib import Path
from io import BytesIO
from types import SimpleNamespace
import numpy as np
from tools import shared_rank_one_wang_native as parent
from tools.filtered_wang_native import digest,require,gain_spec,validate_gain_spec,zero_gain_spec
PARENT_SHA256='42ac1a9cf80d77ffce05f0b5e9c612096e2581251570c657d673ff0018e9855d'
REQUEST_SCHEMA='shared_K3_crossing_credit_native_request_v1'
MODE='exploratory_two_human_supervised_heads_CrossingCredit_tau24_R1'
REQUEST_FILE=parent.REQUEST_FILE
ASSET_FILE=parent.ASSET_FILE
ROLES=parent.ROLES
EXTRA_FIELDS={'parameters_by_role','class_gain_spec_by_role','research_head_status','parent_R3_review_sha256',
              'timing_review_sha256','parent_tau24_review_sha256','correction_proposal_sha256','registered_gain_registry_sha256','global_sensory_gain_by_role','correction_input_identity'}
REQUEST_FIELDS=parent.REQUEST_FIELDS|EXTRA_FIELDS
HALF_EVIDENCE_SHA256='506fe51a8b62e0a83bd03851e327b5dd8a9992d997be899f3837e7a2211e3d74'
HALF_HEAD_SHA256='584fe0554e74815aa493f34ed3079ec05b5772e2f2a8afcd3be0d0ea18578010'
PARENT_REVIEW_SHA256='c80641f6b01819dd043c8d4a8e281cf6369a1bce4f65c30ac5b81b557daf8706'
TIMING_REVIEW_SHA256='2c0e6c3ae3a818c29ac45d4f8633ab6f9a88bcaa3b589d2819426ca5479ec15d'
PARENT_TAU24_REVIEW_SHA256='32760de2d56a520e26ccd1a8657e7c537f0cd03150790e314463cbb1bf33d9c5'
PROPOSAL_SHA256='1b24019a52d1ba7dbae62ae23b9e7b2913242b7b4d181874002e2eab2e8a95b7'
CORRECTION_IDENTITY={'schema': 'human_supervised_CrossingCredit_shared_weight_correction_v1', 'pair_identity_sha256': 'b744ccc2c480cb86b28532a6733487fd2442118c902214626c598f1fe7c4fbde', 'roles': {'reference': {'head_file_sha256': '584fe0554e74815aa493f34ed3079ec05b5772e2f2a8afcd3be0d0ea18578010', 'evidence_file_sha256': '506fe51a8b62e0a83bd03851e327b5dd8a9992d997be899f3837e7a2211e3d74', 'head_canonical_sha256': 'b13d32e5edf2b22306909f43bcde3e18b793b34cd560f3a0370c818149934e66', 'evidence_canonical_sha256': 'f59f7bf5bd7ccc04b78fdbcc93fa850dd590265cfb929d0df1edf5d8e02a6276'}, 'candidate': {'head_file_sha256': '728fedf685ea70f1b0294763352acb3e0e5200af1ee97a7f1b2081162e191967', 'evidence_file_sha256': 'c78727b5f50b617906928014a0bc3b06aec7fc0624f20c6d388ee54d65a97ed9', 'head_canonical_sha256': '7b7862cdb5aaf61dfe82dcb8f91fde1c7d6c1e92f829acfd7dd6aadc5f24262c', 'evidence_canonical_sha256': '53c88a173c44782bf52546287fd4cd7990f70e2ea76b5352304384ac8b25bc61'}}, 'independent_fit_review_sha256': 'e34863c6e30b304a9f3d8b3a325400ec4c7699c78bc29177a0163b1bfbc04f0a', 'supervision': 'same_cohort_human_minus_native_reference_crossing_credit_shared_weight_residual_no_per_image_runtime_parameters'}
CORRECTION_ASSET_FILE='crossingcredit_candidate_evidence.npy'
CORRECTION_HEAD_FILE='crossingcredit_candidate_head.npy'

def correction_identity():return copy.deepcopy(CORRECTION_IDENTITY)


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
    return dict(reference=1.0,candidate=1.0)
def validate_request(request):
    require(isinstance(request,dict) and set(request)==REQUEST_FIELDS and request['schema']==REQUEST_SCHEMA and request['mode']==MODE,
            'Explicit per-role shared-strength tau24 contract required')
    parent.validate_request(parent_contract(request))
    require(request["correction_input_identity"]==correction_identity(),"Exact two-head correction identity required")
    require(request['parameters_by_role']==parameters_by_role() and request['class_gain_spec_by_role']==class_gain_specs()
        and request['research_head_status']=='unqualified_R3_research_head_neutral_tie_SEM_unresolved'
        and request['parent_R3_review_sha256']==PARENT_REVIEW_SHA256 and request['timing_review_sha256']==TIMING_REVIEW_SHA256
        and request['parent_tau24_review_sha256']==PARENT_TAU24_REVIEW_SHA256 and request['correction_proposal_sha256']==PROPOSAL_SHA256 and request['registered_gain_registry_sha256']==REGISTRY_SHA256
        and request['input_identity']['candidate_evidence']==HALF_EVIDENCE_SHA256 and request['input_identity']['candidate_head']==HALF_HEAD_SHA256,
        'Only the frozen half-head, actual tau24 and registered feature-dependent shared correction are eligible')
    require(request['global_sensory_gain_by_role']==global_gains()
        and all(type(v) is float for v in request['global_sensory_gain_by_role'].values()),
        'Exactly registered finite float DATA gains1.0/1.0 required')
    for value in request['class_gain_spec_by_role'].values():validate_gain_spec(value,3)
    return request
def load_inputs(code,capsule,job,geometry,protocol,plan):
    _parent_pin();source=inspect.getsource(parent.load_inputs);scope=dict(vars(parent),validate_request=validate_request)
    exec(compile(source,__file__+':pinned_canonical_base_load','exec'),scope)
    base=scope['load_inputs'](code,capsule,job,geometry,protocol,plan)
    identities=base.request['correction_input_identity']['roles']
    ref=identities['reference'];candidate=identities['candidate']
    require(ref['head_file_sha256']==HALF_HEAD_SHA256 and ref['evidence_file_sha256']==HALF_EVIDENCE_SHA256,
        'Canonical half-head must remain the actual reference')
    raw=(Path(code)/CORRECTION_ASSET_FILE).read_bytes();headraw=(Path(code)/CORRECTION_HEAD_FILE).read_bytes()
    require(hashlib.sha256(raw).hexdigest()==candidate['evidence_file_sha256']
        and hashlib.sha256(headraw).hexdigest()==candidate['head_file_sha256'],'Corrected model payload changed')
    value=np.load(BytesIO(raw),allow_pickle=False);head=np.load(BytesIO(headraw),allow_pickle=False)
    require(value.dtype==head.dtype==np.float64 and value.shape==(540,30,3) and head.shape==(256,3)
        and np.isfinite(value).all() and np.isfinite(head).all() and np.all(value>=0.),'Corrected model domain differs')
    require(hashlib.sha256(value.tobytes(order='C')).hexdigest()==candidate['evidence_canonical_sha256']
        and hashlib.sha256(head.tobytes(order='C')).hexdigest()==candidate['head_canonical_sha256'],
        'Corrected model canonical arrays changed')
    require(not np.array_equal(value,base.candidate),'No new candidate evidence')
    value.setflags(write=False)
    return SimpleNamespace(request=base.request,candidate=base.candidate,correction=value)

validate_role=parent.validate_role
def route_evidence(mode,original,index,role,inputs):
    row=parent.route_evidence(mode,original,index,role,inputs)
    if mode!='data':return row
    validate_request(inputs.request)
    return inputs.candidate[index] if role=='reference' else inputs.correction[index]


def effective_data_evidence(inputs,request,role):
    validate_request(request);validate_role(role)
    name='candidate_evidence' if role=='reference' else 'correction_evidence'
    value=inputs[name]
    require(value.dtype==np.float64 and value.shape==(540,30,3) and np.isfinite(value).all()
        and np.all(value>=0.),'Exact full pre-class-scaling model evidence required')
    expected=request['correction_input_identity']['roles'][role]['evidence_canonical_sha256']
    require(hashlib.sha256(value.tobytes(order='C')).hexdigest()==expected,'Wrong role evidence payload')
    return value

def head_identity(base_identity,request,role,*,mode='data'):
    validate_request(request);validate_role(role,mode=mode)
    if mode=='anchor':return base_identity
    return digest(dict(schema='shared_K3_crossing_credit_physical_identity_v1',base_identity=base_identity,experiment_sha256=digest(request),
        role=role,mode=mode,native_parameters=request['parameters_by_role'][role],class_gain_spec=request['class_gain_spec_by_role'][role],
        global_sensory_gain=request['global_sensory_gain_by_role'][role] if mode=='data' else 1.0))
def proof_metadata(request,role,mode):
    validate_request(request);validate_role(role,mode=mode)
    value=parent.proof_metadata(parent_contract(request),role,mode)
    if mode=='anchor':return value
    value.update(head_intervention_sha256=digest(request),head_DATA_applied=mode=='data',
        input_role='nominal_technical_fixture' if mode=='control' else 'CrossingCredit_pair_'+role+'_DATA',
        registered_global_sensory_gain=request['global_sensory_gain_by_role'][role],
        global_sensory_gain_applied=request['global_sensory_gain_by_role'][role] if mode=='data' else 1.0,
        global_sensory_gain_scope='DATA_gain_fixed1_before_unchanged_relative_class_scaling',
        CrossingCredit_pair_parameters_sha256=digest(request['parameters_by_role'][role]),
        CrossingCredit_pair_class_scaling_sha256=digest(request['class_gain_spec_by_role'][role]),CrossingCredit_pair_schema=REQUEST_SCHEMA)
    actual=request['correction_input_identity']['roles'][role]
    value.update(model_pair_input_identity_sha256=request['correction_input_identity']['pair_identity_sha256'],
        effective_DATA_head_file_sha256=actual['head_file_sha256'] if mode=='data' else None,
        effective_DATA_evidence_file_sha256=actual['evidence_file_sha256'] if mode=='data' else None,
        human_supervised_connection_correction=mode=='data' and role=='candidate')
    if mode=='data':
        value['head_candidate_evidence_file_sha256']=actual['evidence_file_sha256']
        value['head_candidate_evidence_array_sha256']=actual['evidence_canonical_sha256']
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
    old='from tools.shared_rank_one_wang_native import ';new='from tools.shared_K3_crossing_credit_native import '
    require(source.count(old)==1,'Frozen worker import boundary changed')
    result=source.replace(old,new,1);compile(result,'shared_half_globalgain_overlay.py','exec');return result
def worker_overlay(source):_parent_pin();return _reroute(parent.worker_overlay(source))
def staged_overlay(source):_parent_pin();return _reroute(parent.staged_overlay(source))
