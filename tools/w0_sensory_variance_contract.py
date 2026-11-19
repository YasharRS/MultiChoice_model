"""One sensory-event variance probe on the retained frozen W0 reference.

The signal mean, connection weights, input clock and all other Wang parameters
are fixed. This is a new physical parameter identity, not a PRIMARY4 prediction.
"""
from tools.filtered_wang_native import require,validate_gain_spec,zero_gain_spec
from tools import intrinsic_filtered_wang_native as parent

REQUEST_SCHEMA='W0_sensory_variance_native_requests_v1'
BINDING_SCHEMA='W0_sensory_variance_execution_binding_v1'
VALIDATION_SCHEMA='W0_sensory_variance_trial_validation_v1'
BANK_SCHEMA='W0_sensory_variance_verified_bank_v1'
R3_REFERENCE=parent.R3_REFERENCE
RETAINED_REFERENCE=parent.RETAINED_REFERENCE
PROPOSAL_REVIEW_SHA256='d1ade59bc40cb4ec47c497e6056dbebd0142b84f387be97c854be88163273a24'
REQUEST_FIELDS={'schema','task','phase','trials','registration','paired_plan_sha256',
    'filtered_target_sha256','filtered_target_file_sha256','base_bridge_sha256','base_evidence_sha256',
    'baseline_bank_sha256','scope','bridge_lock_sha256','selected_head_sha256',
    'selected_reference_bank_sha256','sensory_variance_proposal_review_sha256'}


def parameter_pair():
    from decision.synaptic_precision import SynapticCircuit
    reference=SynapticCircuit(nmda_conductance_scale=.8705756446119527,tau_nmda_ms=115.).to_dict()
    candidate=SynapticCircuit(nmda_conductance_scale=.8705756446119527,tau_nmda_ms=115.,sensory_event_scale=1.5).to_dict()
    return reference,candidate


def candidate_spec():return zero_gain_spec(4)


def valid_trial(trial,center):
    reference,candidate=parameter_pair()
    require(center==reference,'Retained W0 reference parameters changed')
    require(set(trial)=={'id','parameters','repeat_ids','threshold_hz','thresholds_hz','class_gain_spec'},'Unregistered trial field')
    require(trial['repeat_ids']==[0] and trial['threshold_hz']==25. and trial['thresholds_hz']==[25.],'Exact paired R1 and strict native readout required')
    require(trial['class_gain_spec']==zero_gain_spec(4),'Sensory variance study cannot alter class strengths')
    if trial['id']=='reference-selected-head':
        require(trial['parameters']==reference,'Reference is the frozen retained W0 circuit')
    else:
        require(trial['id']=='candidate-sensory-variance-a1p5' and trial['parameters']==candidate,'Only the one registered variance point is eligible')
    validate_gain_spec(trial['class_gain_spec'],4)
    return True


def validate_trials(request,center,selected_spec,reference_mode=RETAINED_REFERENCE):
    require(set(request)==REQUEST_FIELDS and request['schema']==REQUEST_SCHEMA and request['task']=='4class' and request['phase']=='all'
        and request['sensory_variance_proposal_review_sha256']==PROPOSAL_REVIEW_SHA256,'Explicit independently reviewed variance scope required')
    require(reference_mode==RETAINED_REFERENCE and selected_spec==zero_gain_spec(4),'Original visual-TRAIN reference retained; no new learned head')
    trials=request['trials']
    require(len(trials)==2 and [t['id'] for t in trials]==['reference-selected-head','candidate-sensory-variance-a1p5'],'One exact reference/variance pair required')
    for trial in trials:valid_trial(trial,center)
    return [0]


def identity_extra(request,binding):
    require(binding['sensory_variance_proposal_review_sha256']==request['sensory_variance_proposal_review_sha256']==PROPOSAL_REVIEW_SHA256,'Variance proof binding changed')
    value=parent.identity_extra(request,binding)
    value.update(executor_schema=BINDING_SCHEMA,sensory_variance_proposal_review_sha256=PROPOSAL_REVIEW_SHA256,
        frozen_parent_head_sha256=request['selected_head_sha256'],
        connection_weights_and_class_strengths_unchanged=True,
        mean_sensory_event_increment_preserved=True,
        actual_candidate_identity_includes_sensory_event_scale=True,
        study_scope='single_registered_mean_matched_sensory_event_variance_probe_not_PRIMARY4_history')
    return value
