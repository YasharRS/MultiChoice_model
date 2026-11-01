from copy import deepcopy
from pathlib import Path
import numpy as np
import pytest
from behavioral.research.locked_full_pilot import (
    make_plan,reconstruct_plan,validate_rows,runtime_overlay,STAGE,NATIVE_SEED)
from behavioral.research.case_locked_readout import row_metadata
from decision.extended import ExtendedCircuit
from tests.test_repeated_wang_plan import Capsule


def setup(k=3):
    c=Capsule(k)
    s=dict(id='locked',evidence_case='locked',gain=8.,contrast=1.,window_ms=1000.,
           mapping_sha256='fixed',circuit=ExtendedCircuit().to_dict())
    p=dict(rule='gated_sustained_same_winner',threshold_hz=20.,margin_hz=0.,dwell_ms=50.,gate_fraction=.25)
    return c,s,p


@pytest.mark.parametrize('k',[3,4])
def test_pilot_covers_all_noisy_images_once_and_never_claims_R10(k):
    c,s,p=setup(k);plan=make_plan(c,f'{k}class',s)
    actual=[(i['source_id'],i['noise_level']) for b in plan['batches'][2:] for i in b['items'] if i]
    expected={(i['source_id'],i['noise_level']) for i in c.samples['test_noisy']}
    assert len(actual)==len(set(actual))==180*k and set(actual)==expected
    assert len(plan['batches'])==2+180*k//20
    assert plan['coverage']['native_repeats_per_image']==1
    assert not plan['coverage']['final_R10_confirmation'] and not plan['goal_complete']
    job=dict(tasks=[f'{k}class'],native_plan=plan,native_seed=NATIVE_SEED,full_pilot=True,
             recurrent_fitting=False,snn_training=False,decision_readout=p)
    assert reconstruct_plan(job,c)==plan
    with pytest.raises(ValueError):reconstruct_plan(dict(job,recurrent_fitting=True),c)


def test_test_labels_do_not_change_model_or_sampling_streams():
    c,s,p=setup();first=make_plan(c,'3class',s)
    for row in c.samples['test_noisy']:row['label']=(row['label']+1)%3
    second=make_plan(c,'3class',s)
    for a,b in zip(first['batches'],second['batches']):
        assert a['setting']==b['setting']
        assert [(i['source_id'],i['noise_level'],i.get('expected_slot')) for i in a['items'] if i]==[
               (i['source_id'],i['noise_level'],i.get('expected_slot')) for i in b['items'] if i]


def rows_for(c,s,p):
    plan=make_plan(c,'3class',s);rows=[]
    for batch in plan['batches'][2:]:
        for slot,item in enumerate(batch['items']):
            if item is None:continue
            rows.append(dict(item,phase=batch['phase'],setting=s,candidate=s['id'],
                threshold_hz=p['threshold_hz'],readout_gate_fraction=p['gate_fraction'],**row_metadata(p),
                native_seed=NATIVE_SEED,batch=batch['index'],slot=slot,
                physical_native_path=dict(ref='owner/pilot',version=1,seed=NATIVE_SEED,batch=batch['index'],slot=slot)))
    return rows


def test_raw_validation_rejects_missing_duplicate_or_changed_policy_paths():
    c,s,p=setup();rows=rows_for(c,s,p)
    assert validate_rows(rows,c,s,p)['native_data_paths']==540
    for wrong in (rows[:-1],rows+[rows[0]]):
        with pytest.raises(ValueError):validate_rows(wrong,c,s,p)
    wrong=deepcopy(rows);wrong[0]['readout_dwell_ms']=100.
    with pytest.raises(ValueError):validate_rows(wrong,c,s,p)
    wrong=deepcopy(rows);wrong[0]['physical_native_path']['seed']=1729
    with pytest.raises(ValueError):validate_rows(wrong,c,s,p)


def test_probabilities_and_fresh_stream_domain_are_checked():
    c,s,p=setup()
    with pytest.raises(ValueError):make_plan(c,'3class',s,neural_seed=1729)
    with pytest.raises(ValueError):make_plan(c,'3class',dict(s,mapping_sha256='other'))
    with pytest.raises(ValueError):make_plan(c,'3class',dict(s,gain=100000.))
    c.evidence=lambda name,item:np.zeros((30,3))
    assert make_plan(c,'3class',s)['coverage']['native_repeats_per_image']==1


def test_runtime_adds_fresh_pilot_seed_without_changing_legacy_search():
    root=Path(__file__).resolve().parents[1]
    a,b=runtime_overlay((root/'behavioral/research/intrinsic_gpu.py').read_text(),
                        (root/'behavioral/research/connector_gpu.py').read_text())
    namespace=dict(__name__='test_pilot_executor',__package__='behavioral.research',
                   __file__=str(root/'behavioral/research/intrinsic_gpu.py'))
    exec(compile(a,'patched_intrinsic','exec'),namespace)
    seed=namespace['neural_seed_for_job']
    assert seed(dict(native_plan=dict(stage='intrinsic_search')))==1729
    assert seed(dict(native_plan=dict(stage=STAGE,neural_seed=NATIVE_SEED),native_seed=NATIVE_SEED))==NATIVE_SEED
    with pytest.raises(ValueError):seed(dict(native_plan=dict(stage=STAGE,neural_seed=NATIVE_SEED),native_seed=1729))
    assert 'from .case_locked_readout import apply_policy' in b
