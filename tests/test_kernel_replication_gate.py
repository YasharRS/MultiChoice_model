import copy
import json
import pytest
from behavioral.pilot.common import sha
from tools.finalize_kernel_model import checked_review


def example(tmp_path):
    fit=tmp_path/'fit.json';review=tmp_path/'review.json'
    folds=[dict(grouping=g,fold=i,status='converged') for g in ('source','subject') for i in range(5)]
    fit.write_text(json.dumps(dict(status='complete',binding={'bank_sha256':'bound'},folds=folds)))
    reference=dict(total=.3,choice_jsd=.3,time_quantile=.3,confidence_quantile=.3)
    selected={k:v*.9 for k,v in reference.items()}
    value=dict(schema='verified_nested_kernel_human_review_v1',status='verified',
        proof=dict(fit_result_sha256=sha(fit),bank_sha256='bound'),
        aggregate=dict(reference=reference,selected=selected),noise_only_null=reference)
    review.write_text(json.dumps(value))
    return fit,review,value


def test_replication_nomination_requires_improvement_in_each_component_not_only_total(tmp_path):
    fit,review,value=example(tmp_path)
    assert checked_review(fit,review)[1]['status']=='verified'
    for metric in ('choice_jsd','time_quantile','confidence_quantile'):
        altered=copy.deepcopy(value)
        altered['aggregate']['selected'][metric]=.31
        review.write_text(json.dumps(altered))
        with pytest.raises(ValueError,match='all three'):
            checked_review(fit,review)


def test_replication_does_not_replace_failed_folds_or_a_stale_review_with_a_success_label(tmp_path):
    fit,review,value=example(tmp_path)
    f=json.loads(fit.read_text());f['folds'][-1]['status']='nonconverged'
    fit.write_text(json.dumps(f));value['proof']['fit_result_sha256']=sha(fit)
    review.write_text(json.dumps(value))
    with pytest.raises(ValueError,match='Ten converged'):
        checked_review(fit,review)
