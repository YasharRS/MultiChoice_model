"""One registered human/native-feedback input correction with an NMDA change.

The visual-TRAIN parent head is frozen. The effective input gains and circuit
parameters form a new jointly declared identity; PRIMARY4 history is unchanged.
"""
from tools.filtered_wang_native import digest,gain_spec,require,validate_gain_spec,zero_gain_spec
from tools import intrinsic_filtered_wang_native as parent

REQUEST_SCHEMA='W0_NMDA_shared_gain_feedback_native_requests_v1'
BINDING_SCHEMA='W0_NMDA_shared_gain_feedback_execution_binding_v1'
VALIDATION_SCHEMA='W0_NMDA_shared_gain_feedback_trial_validation_v1'
BANK_SCHEMA='W0_NMDA_shared_gain_feedback_verified_bank_v1'
R3_REFERENCE=parent.R3_REFERENCE
RETAINED_REFERENCE=parent.RETAINED_REFERENCE
PROPOSAL_REVIEW_SHA256='86c75173ac7218f100e668ba1a0f1b16880a48e6bda73f18c4923d12bf5dc433'
COW_LOG_GAIN=-0.01999999992634384
REQUEST_FIELDS={'schema','task','phase','trials','registration','paired_plan_sha256',
    'filtered_target_sha256','filtered_target_file_sha256','base_bridge_sha256','base_evidence_sha256',
    'baseline_bank_sha256','scope','bridge_lock_sha256','selected_head_sha256',
    'selected_reference_bank_sha256','feedback_proposal_review_sha256'}

def parameter_pair():
    from decision.synaptic_precision import SynapticCircuit
    reference=SynapticCircuit(nmda_conductance_scale=.8705756446119527,tau_nmda_ms=115.).to_dict()
    candidate=SynapticCircuit().to_dict()
    return reference,candidate

def candidate_spec():return gain_spec([0.,COW_LOG_GAIN,0.],4)

def valid_trial(trial,center):
    reference,candidate=parameter_pair()
    require(center==reference,'Frozen W0 parent parameters changed')
    require(set(trial)=={'id','parameters','repeat_ids','threshold_hz','thresholds_hz','class_gain_spec'},'Unregistered trial field')
    require(trial['repeat_ids']==[0] and trial['threshold_hz']==25. and trial['thresholds_hz']==[25.],'Exact R1 and strict native readout required')
    if trial['id']=='reference-selected-head':
        require(trial['parameters']==reference and trial['class_gain_spec']==zero_gain_spec(4),'Reference must be the actual frozen W0 circuit and zero gains')
    else:
        require(trial['id']=='candidate-native-feedback-NMDA-Cow' and trial['parameters']==candidate
                and trial['class_gain_spec']==candidate_spec(),'Only the independently verified single feedback point is registered')
    validate_gain_spec(trial['class_gain_spec'],4)
    return True

def validate_trials(request,center,selected_spec,reference_mode=RETAINED_REFERENCE):
    require(set(request)==REQUEST_FIELDS and request['schema']==REQUEST_SCHEMA and request['task']=='4class' and request['phase']=='all'
            and request['feedback_proposal_review_sha256']==PROPOSAL_REVIEW_SHA256,'New scientific feedback scope required')
    require(reference_mode==RETAINED_REFERENCE and selected_spec==zero_gain_spec(4),'The neutral visual-TRAIN parent is retained, not a qualified new head')
    trials=request['trials']
    require(len(trials)==2 and [t['id'] for t in trials]==['reference-selected-head','candidate-native-feedback-NMDA-Cow'],'One exact reference/candidate pair required')
    for trial in trials:valid_trial(trial,center)
    return [0]

def identity_extra(request,binding):
    require(binding['feedback_proposal_review_sha256']==request['feedback_proposal_review_sha256']==PROPOSAL_REVIEW_SHA256,'Feedback proposal binding changed')
    value=parent.identity_extra(request,binding)
    value.update(executor_schema=BINDING_SCHEMA,feedback_proposal_review_sha256=PROPOSAL_REVIEW_SHA256,
        frozen_parent_head_sha256=request['selected_head_sha256'],
        effective_input_gains_are_human_native_feedback=True,
        effective_candidate_identity_includes_parameters_and_class_gain_spec=True,
        study_scope='bounded_joint_NMDA_and_shared_class_strength_feedback_not_PRIMARY4_history')
    return value
