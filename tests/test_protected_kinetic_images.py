from copy import deepcopy
from pathlib import Path
import json
import numpy as np
import pytest
from behavioral.pilot.common import fingerprint
from behavioral.research.protected_kinetic_image_plan import make_plan,dispatch,load_capsule,HEAD
from tools.protected_kinetic_image_source import derive,derive_validation,derive_collector
from tools.protected_kinetic_api import ROOT,BASE


def original():
    path=ROOT/'dist/kaggle_parallel_vision/20261031t201300z-incumbent-wang-20261103t103824z/jobs_manifest.json'
    if not path.exists():pytest.skip('Requires preserved actual protected-model artifacts')
    job=json.loads(path.read_text())['jobs'][0]
    scope=json.loads((BASE/'protected_kinetic_paired_image_scope_01.json').read_text())['tasks']['3class']
    return job,make_plan(job['native_plan'],scope['paired_paths'])


def rehash(plan):plan['plan_sha256']=fingerprint({k:v for k,v in plan.items() if k!='plan_sha256'})


def test_all_actual_R3_images_slots_and_native_parameters_are_preserved():
    job,plan=original();allocation=dispatch(plan)
    assert len(plan['candidates'])==1 and plan['coverage']['native_data_paths']==405
    assert plan['candidates'][0]['mapping_sha256']==HEAD
    assert plan['candidates'][0]['circuit']['tau_nmda_ms']==120
    assert set(allocation['batches_by_gpu']['0']).isdisjoint(allocation['batches_by_gpu']['1'])


def test_nominally_new_identity_or_slot_drift_is_rejected():
    _,plan=original();plan['candidates'][0]['mapping_sha256']='wrong';rehash(plan)
    with pytest.raises(ValueError,match='Only prospective'):dispatch(plan)
    _,plan=original();b=next(b for b in plan['batches'] if b['index']>4)
    slot=next(i for i,x in enumerate(b['items']) if x is not None);b['items'][slot]['expected_slot']=(slot+1)%20;rehash(plan)
    with pytest.raises(ValueError,match='alignment'):dispatch(plan)


def test_new_time_constant_does_not_change_frozen_sensory_evidence_or_rates():
    from bridge.synaptic_image_capsule import batch_input
    from decision.config import WangConfig
    job,plan=original();path=Path(job['evidence_origin_manifest'])
    cap=load_capsule(path.parent,job['evidence_capsule']['manifest_sha256'],'3class',job['expected_checkpoint_sha256']['3class'])
    cfg=WangConfig(3,batch_size=20,seed=2026110201,stim_on_ms=50,stim_off_ms=1050)
    b=plan['batches'][5];neutral=deepcopy(b);neutral['setting']['circuit']['tau_nmda_ms']=100.
    left=batch_input(cap,b,cfg);right=batch_input(cap,neutral,cfg)
    for i in (0,4):np.testing.assert_array_equal(left[i],right[i])
    assert left[1]==right[1] and left[2]==right[2]
    assert left[5]['spec']['mapping_sha256']==HEAD and left[5]['human_supervision_used']


def test_worker_and_independent_review_are_exact_retained_derivations():
    import importlib
    checked=importlib.import_module('behavioral.research.protected_kinetic_image_validation')
    assert checked.NATIVE_SEED==2026110201 and callable(checked.validate_rows)
    for name,fn in [('behavioral/research/protected_kinetic_image_gpu.py',derive),
                    ('behavioral/research/protected_kinetic_image_validation.py',derive_validation),
                    ('tools/collect_protected_kinetic_images.py',derive_collector)]:
        assert (ROOT/name).read_bytes()==fn(ROOT)
    assert 'schedule[500:10500,slot,:]' in derive_collector(ROOT).decode()
    assert 'run_verified_argument_transport' in derive(ROOT).decode()


def test_dashboard_does_not_confuse_nominal_qualification_with_a_human_fit(tmp_path):
    from tools.goal30_followup_dashboard import kinetic_image_stage
    from tools.watch_research import current_wang_bo
    assert current_wang_bo(dict(current_protected_kinetic_image_v30=True))
    entries=[dict(state_path=tmp_path/'deployment.json')]
    assert 'native measurement' in kinetic_image_stage(entries)
    folder=tmp_path/'verified_images_01';folder.mkdir();(folder/'comparison.json').write_text(json.dumps(dict(status='verified')))
    assert 'behavioral scoring pending' in kinetic_image_stage(entries)
