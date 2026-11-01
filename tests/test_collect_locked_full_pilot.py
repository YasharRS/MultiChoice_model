from copy import deepcopy
import json
import pytest
from behavioral.pilot.common import sha
from behavioral.research.locked_full_pilot import make_plan,NATIVE_SEED
from tests.test_locked_full_pilot import setup
from tools.collect_locked_full_pilot import controlled_coupling_scope,reconstruct_plan


def test_collector_reconstructs_full_R1_but_rejects_other_stage_or_missing_image():
    capsule,setting,policy=setup()
    plan=make_plan(capsule,'3class',setting)
    job=dict(tasks=['3class'],native_plan=plan,native_seed=NATIVE_SEED,
             recurrent_fitting=False,snn_training=False,full_pilot=True,decision_readout=policy)
    assert reconstruct_plan(job,capsule)==plan
    changed=deepcopy(job);changed['native_plan']['batches'].pop()
    with pytest.raises(ValueError):reconstruct_plan(changed,capsule)
    changed=deepcopy(job);changed['native_plan']['stage']='robust_full_repeated'
    with pytest.raises(ValueError):reconstruct_plan(changed,capsule)


def test_collector_locks_actual_gate_dwell_input_and_full_original_circuit(tmp_path):
    capsule,setting,policy=setup()
    path=tmp_path/'lock.json'
    lock=dict(status='locked_for_prospective_input_controls',snn_case='trained',
              snn_case_identity=dict(checkpoint='fixed'),view_spec=dict(setting=setting,**policy))
    path.write_text(json.dumps(lock),encoding='utf-8')
    job=dict(full_pilot=True,recurrent_fitting=False,snn_training=False,
             native_plan=make_plan(capsule,'3class',setting),deployment_lock=str(path),
             deployment_lock_sha256=sha(path),evaluation_lock_sha256=sha(path),
             snn_case_identity=lock['snn_case_identity'],decision_readout=policy)
    assert controlled_coupling_scope(job)['model_selection_performed'] is False
    for change in ({'decision_readout':dict(policy,dwell_ms=100.)},
                   {'decision_readout':dict(policy,rule='threshold_gate')},
                   {'snn_case_identity':dict(checkpoint='changed')},
                   {'recurrent_fitting':True}):
        with pytest.raises(ValueError):controlled_coupling_scope(dict(job,**change))
