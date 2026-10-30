"""Marginal confidence agreement cannot substitute for image-specific agreement."""
import numpy as np
import pytest
from behavioral.research.validation_relationships import aggregate_images,relationships,human_split_reliability


def fixture():
    rows=[]
    for label in range(3):
        for image in range(3):
            for noise in (.68,.74,.8,.86,.92):
                c=20+image*15+label*3+(1-noise)*20
                for subject in range(20):rows.append(dict(source_id=f'{label}/{image}',true_label_vision=label,noise_level=noise,subject_id=str(subject),
                    correct=bool(image%2),decision_time_s=2-c/100,reaction_time_s=3-c/100,confidence_0_100=c))
    return rows


def test_human_split_reliability_preserves_image_identity_and_requires_complete_subjects():
    rows=fixture();result=human_split_reliability(rows,5)
    np.testing.assert_allclose(result['bounds']['C']['quantiles_5_50_95'],np.ones(3))
    assert not result['pre_search_acceptance_threshold'] and result['human_images']==45
    with pytest.raises(ValueError,match='aligned complete'):human_split_reliability(rows[:-1],2)


def test_fold_aggregation_averages_calibrations_without_inventing_missing_reports():
    images=[]
    for fold in range(5):
        for image in range(4):
            values=dict(accuracy=float(image%2),DT=1+image,RT=2+image,C=20+image*10)
            model=dict(values,unique_fraction=1.)
            if image==3:model.update(DT=None,RT=None,C=None,unique_fraction=0.)
            images.append(dict(source_id=str(image),noise_level=.8,label=0,human=dict(values,n=4),model=model))
    combined=aggregate_images(images);assert len(combined)==4 and combined[-1]['model']['C'] is None
    summary=relationships(combined);assert summary['C']['n']==3 and summary['C']['rho']==1.
    assert all(row['folds']==5 for row in combined)
