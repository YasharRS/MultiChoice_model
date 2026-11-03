from copy import deepcopy
from pathlib import Path
import ast
import json
import pytest
from behavioral.pilot.common import read,fingerprint
from behavioral.research.bounded_time_scale_plan import make_plan,dispatch,DATA_PHASE,candidate
from behavioral.research.bounded_time_scale_validation import parameter_cases,checked_reference
from bridge.native_aware_capsule import EvidenceCapsule
from tools.bounded_time_scale_source import derive_gpu,derive_validation
from tools.bounded_time_scale_collector_source import derive as derive_collector

ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT/'dist/kaggle_parallel_vision/20261031t201300z-bounded-coupling-20261103t123456z/jobs_manifest.json'


def build(points):
    job=read(OLD)['jobs'][0];base=job['native_plan']['candidates'][0];spec=job['native_aware_design']
    capsule=EvidenceCapsule(Path(job['evidence_origin_manifest']).parent,
        job['evidence_capsule']['manifest_sha256'],'3class',job['expected_checkpoint_sha256']['3class'])
    return make_plan(capsule,job['native_plan']['reference_candidate'],base,spec['owner'],spec['image_indices'],points)


def test_multiple_intrinsic_points_preserve_exact_paired_data_and_distinct_physical_paths():
    old=read(OLD)['jobs'][0]['native_plan']
    plan=build(['E15','E30']);allocation=dispatch(plan)
    assert len(plan['batches'])==65 and plan['coverage']['native_data_paths']==810
    assert plan['batches'][:3]==old['batches'][:3]
    expected={(i['index'],i['repeat'],slot) for b in old['batches'] if b['phase']=='bounded_coupling_TRAIN_paired_R3_images'
              for slot,i in enumerate(b['items']) if i is not None}
    for point in plan['candidates']:
        actual={(i['index'],i['repeat'],slot) for b in plan['batches'] if b['phase']==DATA_PHASE and b['setting']==point
                for slot,i in enumerate(b['items']) if i is not None}
        assert actual==expected and len(actual)==405
    a,b=map(set,allocation['batches_by_gpu'].values())
    assert not a&b and a|b==set(range(65))


def test_plan_rejects_foreign_context_head_unregistered_circuit_and_slot():
    original=build(['N75'])
    for change in ('owner','head','circuit','slot'):
        plan=deepcopy(original)
        if change=='owner':next(iter(plan['coverage']['candidate_owners'].values()))[0]['context']='source_1'
        if change=='head':plan['candidates'][0]['mapping_sha256']='0'*64
        if change=='circuit':plan['candidates'][0]['circuit']['w_plus']=1.7
        if change=='slot':
            item=next(i for b in plan['batches'] if b['phase']==DATA_PHASE for i in b['items'] if i is not None)
            item['expected_slot']=(item['expected_slot']+1)%20
        plan.pop('plan_sha256');plan['plan_sha256']=fingerprint(plan)
        with pytest.raises(ValueError):dispatch(plan)


def test_retained_neural_functions_and_all_original_CPU_CUDA_cases_are_preserved():
    assert derive_gpu(ROOT)==(ROOT/'behavioral/research/bounded_time_scale_gpu.py').read_bytes()
    assert derive_validation(ROOT)==(ROOT/'behavioral/research/bounded_time_scale_native_validation.py').read_bytes()
    assert derive_collector(ROOT)==(ROOT/'tools/collect_bounded_time_scale.py').read_bytes()
    cases=parameter_cases()
    assert len(cases)==13
    assert set(cases)=={'default','mixed_ab','mixed_ba','excitation_only','membrane_only',
        'E15_ab','E15_ba','E30_ab','E30_ba','N75_ab','N75_ba','N150_ab','N150_ba'}
    proof,case,ps,cfg=checked_reference(ROOT.parent/'work/pooled_human_fit_20261103_v29/bounded_time_scale_CPU_combined_01',3)
    assert cfg.n_e+cfg.n_i==2000 and cfg.batch_size==2 and cfg.dt_ms==.1
    assert ps==cases and len(case['files'])==14


def test_tampered_registered_validation_vector_is_not_accepted(tmp_path):
    old=ROOT.parent/'work/pooled_human_fit_20261103_v29/bounded_time_scale_CPU_combined_01/report.json'
    value=json.loads(old.read_text());value['parameter_cases']['E15_ab'][1]['excitatory_tau_ms']=14.
    (tmp_path/'report.json').write_text(json.dumps(value),encoding='utf-8')
    with pytest.raises(ValueError,match='exact registered'):checked_reference(tmp_path,3)
