from copy import deepcopy
import json
import pytest
from tools.v30_native_behavior_inputs import load_paths,fit_cells,bind,comparisons


def row(repeat):
    return dict(task='3class',split='test_noisy',index=2,repeat=repeat,slot=repeat,source_id='source-A',label=0,
        noise_level=.92,native_seed=2026110201,threshold_hz=20.,readout_gate_fraction=.25,
        readout_rule='gated_sustained_same_winner',readout_dwell_ms=50.,readout_margin_hz=0.,
        choice=0,tie=False,timeout=False,L_s=.3,gap_hz=2.,setting={'frozen':'setting'},
        physical_native_path=dict(ref='account/exact-run',version=1,batch=repeat,slot=repeat,seed=2026110201))


def policy():return dict(rule='gated_sustained_same_winner',threshold_hz=20.,margin_hz=0.,dwell_ms=50.,gate_fraction=.25)


def test_every_image_requires_actual_distinct_physical_R3_and_disjoint_outcomes(tmp_path):
    p=tmp_path/'paths.jsonl';rows=[row(r) for r in range(3)]
    def check(values):
        p.write_text(''.join(json.dumps(v)+'\n' for v in values))
        return load_paths(bind(p),[2],'3class',policy(),{'frozen':'setting'})
    assert len(check(rows)[0])==3
    with pytest.raises(ValueError):check(rows[:2])
    corrupt=deepcopy(rows);corrupt[2]['slot']=0;corrupt[2]['physical_native_path']['slot']=0
    with pytest.raises(ValueError):check(corrupt)
    corrupt=deepcopy(rows);corrupt[0]['timeout']=True
    with pytest.raises(ValueError):check(corrupt)
    corrupt=deepcopy(rows);corrupt[0]['setting']={'frozen':'other'}
    with pytest.raises(ValueError):check(corrupt)


def test_descriptive_ablation_reporting_cannot_promote_failed_precision_or_mask_choices():
    cases=[]
    for pair in comparisons():
        cases.append(dict(pair,native_controls_eligible=True,eligible_precision_candidate=False))
    qualified,needed=fit_cells(cases,{})
    assert qualified==[]
    assert set(needed)=={'K3_ON20','K3_ON_label_free','K3_OFF35','K4_ON20','K4_ON_label_free','K4_OFF35'}
    cases[0]['eligible_precision_candidate']=True
    qualified,needed=fit_cells(cases,{})
    assert qualified==['K3_a1p5'] and 'K3_a1p5' in needed and 'K3_a2p5' not in needed


def test_reporting_and_independent_validation_helpers_import_without_simulation():
    import tools.fit_v30_native_observers
    import tools.review_v30_native_choices
    import tools.review_v30_native_observers
