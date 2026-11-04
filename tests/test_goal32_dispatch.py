import base64
from copy import deepcopy
import json
import lzma

import pytest

from tools import goal32_native_api as api
from behavioral.research.goal32_gp_search import new_history,append_record,evaluation_key
from behavioral.research.joint_intrinsic_domain import key


def files(tmp_path):
    objective=tmp_path/'objective.json';objective.write_text('{}',encoding='utf-8')
    identity=dict(task='3class',context='source_0',head_sha256='1'*64,
                  objective_sha256=api.sha(objective),support_sha256='2'*64,
                  noise_assumption='unresolved_R1_prior',assumed_R1_observation_variance=.01)
    history=new_history(identity);unit=[.5]*6
    row=dict(id='center',unit_point=unit,parameter_key=key('3class','source_0',unit),
             evaluation_key=evaluation_key(identity,unit),identity_sha256=history['identity_sha256'],
             status='pending',objective=None,held_outcomes_used=False)
    history=append_record(history,row)
    path=tmp_path/'history.json';path.write_text(json.dumps(history),encoding='utf-8')
    job=dict(tasks=['3class'],GP_pending_record_id='center',GP_history_identity_sha256=history['identity_sha256'],
             native_plan=dict(candidates=[dict(mapping_sha256='1'*64)]),GP_support_sha256='2'*64,
             objective_registration_sha256=api.sha(objective),joint_intrinsic_design=dict(parameter_key=row['parameter_key'],unit_point=unit),
             GP_evaluation_key=row['evaluation_key'])
    prep=dict(bindings=dict(objective_registration=api.bind(objective)))
    design=dict(bindings=deepcopy(prep['bindings']),reserved_histories={'3class':api.bind(path)})
    return dict(jobs=[job]),prep,design


def test_prospective_history_and_job_bindings_pass(tmp_path):
    api.history_bindings(*files(tmp_path))


@pytest.mark.parametrize('field',('GP_pending_record_id','GP_history_identity_sha256','GP_support_sha256',
                                  'objective_registration_sha256','GP_evaluation_key'))
def test_foreign_pending_point_rejected_before_gpu_dispatch(tmp_path,field):
    manifest,prep,design=files(tmp_path)
    manifest['jobs'][0][field]='changed'
    with pytest.raises(ValueError):api.history_bindings(manifest,prep,design)


def test_changed_native_coordinates_rejected_before_dispatch(tmp_path):
    manifest,prep,design=files(tmp_path)
    manifest['jobs'][0]['joint_intrinsic_design']['unit_point']=[.6]*6
    with pytest.raises(ValueError):api.history_bindings(manifest,prep,design)


def test_embedded_notebook_literal_roundtrip(tmp_path):
    expected=dict(job='synthetic',tasks=['3class'],raw_human_uploaded=False)
    token=base64.b64encode(lzma.compress(json.dumps(expected).encode())).decode()
    body='import json,lzma,base64\nJOB=json.loads(lzma.decompress(base64.b64decode('+repr(token)+')))'
    path=tmp_path/'native.ipynb'
    path.write_text(json.dumps(dict(cells=[{},dict(source=body)])),encoding='utf-8')
    assert api.embedded_job(path)==expected
