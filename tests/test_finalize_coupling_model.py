import json
import pytest
from behavioral.pilot.common import sha
from tools.finalize_coupling_model import checked_review


def test_deployment_requires_complete_verified_folds_not_a_success_label(tmp_path):
    fit=tmp_path/'fit.json';review=tmp_path/'review.json'
    rows=[dict(grouping=g,fold=i,status='converged') for g in ('source','subject') for i in range(5)]
    f=dict(status='complete',binding={'bank_sha256':'bound'},folds=rows)
    fit.write_text(json.dumps(f));r=dict(status='verified',proof={'fit_result_sha256':sha(fit),'bank_sha256':'bound'})
    review.write_text(json.dumps(r));assert checked_review(fit,review)[0]['status']=='complete'
    f['folds'][-1]['status']='nonconverged';fit.write_text(json.dumps(f))
    r['proof']['fit_result_sha256']=sha(fit);review.write_text(json.dumps(r))
    with pytest.raises(ValueError,match='Ten converged'):checked_review(fit,review)


def test_a_changed_fit_cannot_keep_a_prior_review_receipt(tmp_path):
    fit=tmp_path/'fit.json';review=tmp_path/'review.json'
    fit.write_text(json.dumps(dict(status='complete',binding={'bank_sha256':'bound'},folds=[])))
    review.write_text(json.dumps(dict(status='verified',proof={'fit_result_sha256':'older','bank_sha256':'bound'})))
    with pytest.raises(ValueError,match='independently reconstructed'):checked_review(fit,review)
