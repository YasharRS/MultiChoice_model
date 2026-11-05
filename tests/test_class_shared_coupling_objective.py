from copy import deepcopy
from pathlib import Path
import pytest
from behavioral.research import class_shared_coupling_objective as objective
from bridge.class_shared_coupling_capsule import mapping_identity
from test_class_shared_coupling_capsule import setup
from tools.class_shared_coupling_scoring_source import verify


def test_new_parameters_can_change_only_registered_family_coordinates(tmp_path,monkeypatch):
    _,template,_,_=setup(tmp_path,monkeypatch)
    actual=deepcopy(template);actual['parameters']=dict(mix=.7,gain=.6,temporal_tilt=-.25)
    actual['mapping_sha256']=mapping_identity(actual)
    objective.check_family_manifest(actual,template)
    for edit in (
        lambda m:m['parent'].update(positive_scale95=2.),
        lambda m:m['weights'].update(sha256='0'*64),
        lambda m:m.update(TRAIN_signature='f'*64),
        lambda m:m.update(per_image_normalization=True),
        lambda m:m.update(human_supervision_used=False),
        lambda m:m['parent']['circuit'].update(tau_nmda_ms=120.),
    ):
        wrong=deepcopy(actual);edit(wrong);wrong['mapping_sha256']=mapping_identity(wrong)
        with pytest.raises(ValueError):objective.check_family_manifest(wrong,template)
    wrong=deepcopy(actual);wrong['parameters']['gain']=3.;wrong['mapping_sha256']=mapping_identity(wrong)
    with pytest.raises(ValueError):objective.check_family_manifest(wrong,template)


def test_old_six_intrinsic_bank_is_not_relabelled_a_new_supervised_native_bank(monkeypatch):
    monkeypatch.setattr(objective,'read',lambda path:{} if path=='reg' else dict(
        schema='verified_six_intrinsic_full_noisy_R1_v30',status='verified'))
    with pytest.raises(ValueError,match='NEW connection bank'):
        objective.load_native_entry('old-bank','reg','4class','key',[],{})


def test_original_joint_weights_and_all_five_choice_guards_stay_separate():
    raw=dict(choice_jsd=1.,accuracy_mae=2.,DT_mean_mae_s=3.,RT_mean_mae_s=4.,C_mean_mae=5.)
    margins=dict(choice_jsd=1.,accuracy=1.,DT=1.,RT=1.,C=1.)
    assert objective.joint_from_raw(raw,margins)['total']==pytest.approx(10/3)
    reference=dict(choice_jsd=.1,accuracy_mae=.1,max_response_bias=.1,tie_fraction=0.,timeout_fraction=0.)
    for key in reference:
        candidate=dict(reference);candidate[key]+=1e-4
        gate=objective.choice_gate(candidate,reference,True)
        assert not gate['eligible'] and not gate['guards'][key]


def test_reporting_fitter_and_cache_acceptance_are_exact_derived():
    proof=verify(Path(__file__).resolve().parents[1])
    assert proof['constraints']=='unchanged_five_separate_nonworse_guards'
