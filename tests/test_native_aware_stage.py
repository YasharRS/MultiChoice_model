from pathlib import Path
from copy import deepcopy
import json,zipfile
import pytest
from behavioral.pilot.common import read
from tools.native_aware_collector_source import derive
from tools.collect_native_aware_coupling import controlled_coupling_scope,parent_job
from tools.run_native_aware_stage import check_preflight
from tools.verify_native_aware_submission import stage_jobs

ROOT=Path(__file__).resolve().parents[1]


def prepared():
    result=read(ROOT.parent/'work/pooled_human_fit_20261103_v29/native_aware_build_result_01.json')
    path=Path(result['jobs']);return path,Path(result['state']).parent,read(path)


def test_actual_two_job_source_scope_and_frozen_native_preflight():
    jobs,root,manifest=prepared()
    assert check_preflight(jobs,root)==manifest
    assert {j['account'] for j in stage_jobs(manifest)}=={'yasharrs','yshahir'}
    for job in manifest['jobs']:
        assert controlled_coupling_scope(job)['SNN_and_Wang_parameters_frozen']
    bad=deepcopy(manifest);bad['jobs'][0]['recurrent_fitting']=True
    with pytest.raises(ValueError):stage_jobs(bad)
    with pytest.raises(ValueError):controlled_coupling_scope(bad['jobs'][0])


def test_independent_collector_preserves_physics_and_source_lineage():
    assert derive(ROOT)==(ROOT/'tools/collect_native_aware_coupling.py').read_bytes()
    _,_,manifest=prepared();job=manifest['jobs'][0];parent=parent_job(job)
    with zipfile.ZipFile(job['bundle_path']) as z:
        source=json.loads(z.read('source_manifest.json'))
        assert source['verified_parent_bundle_sha256']==parent['bundle_sha256']
        assert source['immediate_reviewed_H_bundle_sha256']!=parent['bundle_sha256']
        assert source['runtime_circuit_parameter_search'] is False
        assert not source['contains_human_data'] and not source['human_outcomes_included']
        assert source['extra_coupling_manifest_sha256']==job['coupling_capsule']['manifest_sha256']
    with zipfile.ZipFile(parent['bundle_path']) as z:
        assert source['retained_runtime_sha256']==json.loads(z.read('source_manifest.json'))['files']
