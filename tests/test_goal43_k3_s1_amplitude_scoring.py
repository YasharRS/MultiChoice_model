import json

import numpy as np
import pytest

from tools import score_goal43_k3_s1_amplitude as scorer


def test_true_no_image_uses_only_other_groups_at_the_same_noise():
    target = np.array([[1.,0.,0.],[0.,1.,0.],[0.,0.,1.],
                       [.5,.5,0.],[0.,.5,.5],[.5,0.,.5]])
    groups = np.array([0,1,2,0,1,2])
    noise = np.repeat([.68,.92],3)
    forecast = scorer.noise_only_prediction(target,noise,groups)
    np.testing.assert_allclose(forecast[0],[0.,.5,.5])
    np.testing.assert_allclose(forecast[3],[.25,.25,.5])
    changed = target.copy()
    changed[0] = [0.,0.,1.]
    np.testing.assert_array_equal(scorer.noise_only_prediction(changed,noise,groups)[0],forecast[0])


def test_bank_validates_fixed_axes_and_sorted_identity(tmp_path):
    ids = np.arange(scorer.prior.N,dtype=np.int32)
    cues = np.zeros((len(ids),2,54),dtype=np.float64)
    cues[1,0,3] = 5.
    cues[2,1,3] = 2.
    feature = tmp_path/"cues.npz"
    np.savez(feature,ids=ids,cues=cues)
    registration = tmp_path/"registration.json"
    registration.write_text("{}",encoding="utf-8")
    bank = dict(schema=scorer.BANK_SCHEMA,status="verified_target_free_S1_feature_bank",epochs=scorer.prior.EPOCHS,
                cue_axis=scorer.CUE_AXIS,ownTRAIN_targets_opened=False,held_outcomes_opened=False,
                registration=scorer.bind(registration),tasks={"3class":dict(images=len(ids),data=scorer.bind(feature))})
    manifest = tmp_path/"bank.json"
    manifest.write_text(json.dumps(bank),encoding="utf-8")
    np.testing.assert_array_equal(scorer.read_bank(scorer.bind(manifest),ids)[0],cues)
    bank["cue_axis"] = list(reversed(scorer.CUE_AXIS))
    manifest.write_text(json.dumps(bank),encoding="utf-8")
    with pytest.raises(ValueError,match="target-free fixed S1"):
        scorer.read_bank(scorer.bind(manifest),ids)


def test_synthetic_paired_scores_preserve_protections_and_rename_arms():
    rng = np.random.default_rng(42)
    cells = np.tile(np.arange(15),3)
    groups = np.repeat(np.arange(3),15)
    labels = cells//5
    noise = np.array([.68,.74,.80,.86,.92])[cells%5]
    n = len(cells)
    target = rng.uniform(.1,.9,size=(4,n,3))
    target /= target.sum(axis=2,keepdims=True)
    scores,primary,protections = scorer.score(rng.normal(size=(n,12)),rng.uniform(size=(n,2,54)),
        rng.uniform(size=(n,9)),target,labels,noise,cells,groups)
    assert set(scores) == {"raw_Conv3","class_noise","t11_sensory_Hz","raw_Conv3_plus_S1_amplitude",
                           "raw_Conv3_plus_S1_count","no_image_noise_only"}
    assert "matched_count_shuffle_tail" in primary
    assert "matched_count_focal_gain" in protections and "cow92_wrong_alternative_and_dog_error_improve" in protections
    assert len(scores["no_image_noise_only"]["folds"]) == 3
