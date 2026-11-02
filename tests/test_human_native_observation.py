"""Synthetic tests; no real human observations are optimized by this suite."""
from copy import deepcopy
import pytest
from behavioral.research.human_native_comparison import training_rows,native_rows,context_native,calibrate_train,CONTEXTS
from behavioral.research.pooled_protocol import training_signature


def fixture():
    from tests.test_pooled_observation import samples,NORMS
    rows,native=samples()
    for i,r in enumerate(rows):r['trial_id']='trial'+str(i)
    sources=sorted({r['source_id'] for r in rows});selected=sources[::2]
    train=[r for r in rows if r['source_id'] in selected]
    fold=dict(train_ids=selected,validation_ids=[s for s in sources if s not in selected],
        train_signature=training_signature(train),norms=NORMS)
    return rows,native.rows,fold


def test_held_outcome_changes_cannot_affect_training_or_preregistered_head_policy():
    rows,native,fold=fixture();first=training_rows(rows,fold,'source')
    changed=deepcopy(rows)
    for r in changed:
        if r['source_id'] in fold['validation_ids']:
            r.update(choice_vision=-1,decision_time_s=99.,reaction_time_s=100.,confidence_0_100=0.)
    assert first==training_rows(changed,fold,'source')
    nf=native_rows(native,fold,'source')
    assert {r['source_id'] for r in nf}==set(fold['train_ids'])
    heads={c:[c] for c in CONTEXTS};reference=['reference']
    assert context_native(reference,heads,'source_0') is heads['source_0']
    assert context_native(reference,heads,'source_1') is reference
    assert context_native(reference,heads,'subject_4') is heads['subject_4']
    with pytest.raises(ValueError):context_native(reference,{},'source_0')


def test_train_calibration_saves_common_observer_without_held_scores(tmp_path):
    rows,native,fold=fixture();train=training_rows(rows,fold,'source');nf=native_rows(native,fold,'source')
    r=calibrate_train(train,nf,3,fold,tmp_path/'fit',limits={'histogram':10.,'parametric':10.})
    assert r['status']=='TRAIN_calibrations_locked' and not r['held_evaluation_performed']
    assert r['primary_confidence']=='parametric' and not r['native_choices_fitted']
    assert all(c['status']=='converged' and 'validation' not in c for c in r['calibrations'])
    assert r['calibrations'][0]['calibration']['confidence']['common_across_classes_noise']
    assert r['calibrations'][0]['calibration']['training']['DT_mean_mae_s']<1e-12


def test_missing_decisions_do_not_get_an_observer_or_fabricated_times(tmp_path):
    rows,native,fold=fixture();train=training_rows(rows,fold,'source');nf=native_rows(native,fold,'source')
    for r in nf:r.update(choice=-1,timeout=True,L_s=None,gap_hz=None)
    r=calibrate_train(train,nf,3,fold,tmp_path/'fit',limits={'histogram':1.,'parametric':1.})
    assert r['status']=='invalid_calibrations_preserved'
    assert not any(c['status']=='converged' for c in r['calibrations'])


def test_independent_vertex_proof_rejects_rewritten_suboptimal_time_fit(tmp_path):
    from tools.review_human_bridge_observers import check_calibration,time_vertex_check
    from behavioral.research.pooled_observation import make_target,score
    from behavioral.pilot.observation import make_native
    rows,native,fold=fixture();train=training_rows(rows,fold,'source');nf=native_rows(native,fold,'source')
    r=calibrate_train(train,nf,3,fold,tmp_path/'fit',limits={'histogram':10.,'parametric':10.})
    cal=r['calibrations'][0]['calibration']
    proof=check_calibration(train,nf,fold,cal)
    assert proof['status']=='verified' and abs(proof['time_optimality']['optimality_gap'])<1e-9
    assert not proof['time_optimality']['new_optimization_performed']
    altered=deepcopy(cal);altered['theta'][0]+=.3
    target=make_target(train,3,norms=fold['norms'])
    altered['training']=score(target,make_native(nf,3),altered)
    with pytest.raises(ValueError,match='optimum'):time_vertex_check(target,nf,altered)
