import json
import numpy as np
import pytest
from behavioral.pilot.common import fingerprint,sha
from tools.audit_causal_train_evidence import cached_fold,choose_nominees


def test_cached_fold_recovers_intact_weights_only_with_converged_original_training_identity(tmp_path):
    path=tmp_path/'folds';path.mkdir();npz=path/'lambda-0.1-f0.npz'
    w=np.ones((3,400));rms=np.ones(400);np.savez_compressed(npz,weights=w,rms=rms)
    assignment={'a':0,'b':1};folds=np.array([0,1]);report=dict(binding=dict(proof_sha256='locked'))
    identity=fingerprint(dict(binding=report['binding'],fold=0,lambda_value=.1,assignment=assignment))
    record=dict(input_sha256=identity,status='converged',training_rows=1,effective_sum_loss_alpha=.1,
        model_sha256=sha(npz),linear_fits=[dict(istop=2) for _ in range(3)])
    (path/'lambda-0.1-f0.json').write_text(json.dumps(record))
    data=dict(classes=['a','b','c'],matrices=dict(times=np.zeros((60,400))))
    actual,r,_,binding=cached_fold(tmp_path,report,data,folds,assignment,0,.1,False)
    np.testing.assert_array_equal(actual,w);assert binding['sha256']==sha(npz)
    with pytest.raises(ValueError):cached_fold(tmp_path,report,data,folds,dict(assignment,a=1),0,.1,False)
    np.savez_compressed(npz,weights=w*2,rms=rms)
    with pytest.raises(ValueError):cached_fold(tmp_path,report,data,folds,assignment,0,.1,False)


def candidate(name,case,accuracy,recall,late,reference=False):
    return dict(id=name,base_case=case,status='complete',noisy_balanced_accuracy=accuracy,noisy_recall=recall,
        late_support_balanced_accuracy=late,gain8_max_step_probability=.2,class_rms_beta=0.,time_power=0.,
        base_parameters=100,mode='instant',reference_input=reference)


def test_three_class_nominee_does_not_reward_horse_accuracy_at_the_expense_of_cow_dog():
    reference=candidate('ref','global',.53,[.43,.40,.76],.5,True)
    horse=candidate('horse','regional',.60,[.3,.5,1.],.7)
    balanced=candidate('balanced','global',.55,[.5,.51,.64],.52)
    poor=candidate('poor','third',.4,[.4,.4,.4],.9)
    selected=choose_nominees([reference,horse,balanced,poor],3)
    assert selected[0]['id']=='balanced' and selected[1]['base_case']!='global'
    assert selected[0]['noisy_balanced_accuracy']>=reference['noisy_balanced_accuracy']-.01


def test_four_class_late_nominee_may_differ_from_highest_integrated_accuracy():
    a=candidate('first','temporal',.8,[.8]*4,.4,True)
    b=candidate('second','shared',.76,[.76]*4,.8)
    c=candidate('out_of_domain','another',.9,[.9]*4,.9);c['gain8_max_step_probability']=1.01
    selected=choose_nominees([a,b,c],4)
    assert [r['id'] for r in selected]==['first','second']
