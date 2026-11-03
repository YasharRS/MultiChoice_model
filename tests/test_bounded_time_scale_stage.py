from pathlib import Path
from copy import deepcopy
import pytest
from behavioral.pilot.common import read
from tools.time_scale_controller_source import derive
from tools.time_scale_submission_source import derive as derive_audit
from tools.run_bounded_time_scale_stage import check_preflight
from tools.verify_bounded_time_scale_submission import stage_jobs
from tools.collect_bounded_time_scale import controlled_coupling_scope

ROOT=Path(__file__).resolve().parents[1]


def prepared():
    result=read(ROOT.parent/'work/pooled_human_fit_20261103_v29/time_scale_build_result_01.json')
    jobs=Path(result['jobs'])
    return jobs,Path(result['state']).parent,read(jobs)


def test_all_physical_jobs_are_exactly_owned_registered_and_input_verified():
    jobs,root,manifest=prepared()
    assert check_preflight(jobs,root)==manifest
    actual=stage_jobs(manifest)
    assert {j['account'] for j in actual}=={'yasharrs','yshahir','aahm18766'}
    assert sum(j['native_plan']['coverage']['native_data_paths'] for j in actual)==1620
    for job in actual:
        scope=controlled_coupling_scope(job)
        assert scope['SNN_and_connector_frozen']
        assert scope['changed_circuit_parameters']==['excitatory_tau_ms','tau_nmda_ms']
    forged=deepcopy(manifest);forged['jobs'][0]['recurrent_fitting']=False
    with pytest.raises(ValueError):stage_jobs(forged)


def test_finite_controller_and_official_audit_preserve_original_rules():
    assert derive(ROOT)==(ROOT/'tools/run_bounded_time_scale_stage.py').read_bytes()
    assert derive_audit(ROOT)==(ROOT/'tools/verify_bounded_time_scale_submission.py').read_bytes()
    source=(ROOT/'tools/run_bounded_time_scale_stage.py').read_text()
    assert 'Existing/ambiguous submission must be reconciled, never repeated' in source
    assert 'child_status_unresolved' in source
    assert 'Observe the same untouched child; do not duplicate' in source
    assert 'All published' not in source or 'inventories_ready' in source
