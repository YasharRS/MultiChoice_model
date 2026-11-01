import numpy as np

from tools.summarize_pooled_human_fit import (
    learn_noimage, predict_noimage, summarize_records, weighted_summary,
)


def human(source, label, subject, choice, dt, noise=.68):
    return dict(trial_id=f"{source}-{subject}-{noise}",source_id=source,
                subject_id=subject,true_label_vision=label,choice_vision=choice,
                noise_level=noise,decision_time_s=dt,reaction_time_s=dt+.5,
                confidence_0_100=dt*10,valid_choice=True,valid_DT=True,
                valid_RT=True,valid_C=True)


def test_noimage_balances_train_classes_subjects_sources_and_ignores_test_labels():
    # Unequal source and subject observations do not let the frequent class or
    # subject dominate the TRAIN-only noise control.
    rows=[human("a",0,"s0",0,1),human("a",0,"s1",1,3),
          human("b",0,"s0",0,1),human("c",1,"s0",1,5)]
    mapping=learn_noimage(rows,2)
    predicted=predict_noimage(mapping,[.68,.68])
    np.testing.assert_allclose(predicted["matrix"],[[.25,.75,0,0]]*2)
    np.testing.assert_allclose(predicted["means"]["DT"],[3.5,3.5])
    # The prediction API takes only noise; assigning different unseen true
    # classes cannot change any prediction.
    np.testing.assert_allclose(predicted["matrix"][0],predicted["matrix"][1])
    rows[0]["confidence_0_100"]=100
    assert learn_noimage(rows,2)!=mapping  # TRAIN changes can alter the map.


def test_fold_aggregation_uses_validation_count_and_preserves_macro():
    records=[dict(status="converged",validation_rows=100,metrics=dict(error=1.)),
             dict(status="converged",validation_rows=300,metrics=dict(error=3.)),
             dict(status="failed",validation_rows=600,error="deadline")]
    result=weighted_summary(records,"metrics")
    assert result["weighted"]["error"]==2.5
    assert result["macro_fold"]["error"]==2.
    assert result["validation_rows"]==400
    assert "metrics" not in records[-1]


def test_failed_only_has_no_accuracy_or_acceptance():
    result=summarize_records([dict(status="failed",fold=i,validation_rows=20)
                              for i in range(5)],3)
    assert result["metrics"] is None
    assert result["oof"] is None
    assert result["valid_folds"]==0
    assert not result["all_required_folds_valid"]
    assert not any(result["separate_acceptance"].values())
    assert all("accuracy_mae" not in f for f in result["folds"])


def test_missing_model_group_blocks_acceptance_even_when_ratios_small():
    metrics=dict(choice_jsd=.01,accuracy_mae=.02,DT_mean_mae_s=.03,
                 RT_mean_mae_s=.04,C_mean_mae=.05)
    group=[[.68,0]]
    records=[]
    for fold in range(5):
        records.append(dict(status="converged",fold=fold,validation_rows=20,
            metrics=metrics,ratios={n:.1 for n in metrics},missing_model_groups=1 if fold==0 else 0,
            condition_groups=group,curves=[dict(human=dict(DT=1.,RT=2.,C=60.),
                model=dict(DT=None if fold==0 else 1.,RT=2.,C=60.))],
            human_valid_counts={n:[20] for n in ("choice","DT","RT","C")},
            human_response_matrix=[[1.,0.,0.,0.,0.]],
            native_response_matrix=[[1.,0.,0.,0.,0.]]))
    # pooled_curves requires all class rows in a real bank; use k=1 here to
    # isolate the acceptance/missingness invariant without fabricating rows.
    for record in records:
        record["human_response_matrix"]=[[1.,0.,0.]]
        record["native_response_matrix"]=[[1.,0.,0.]]
    result=summarize_records(records,1)
    assert result["all_required_folds_valid"]
    assert not result["all_observed_groups_predicted"]
    assert not any(result["separate_acceptance"].values())
