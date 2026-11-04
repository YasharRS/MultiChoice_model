from tools.review_v30_noimage_control import nested_means


def test_means_balance_people_sources_and_repeats_and_mask_each_endpoint():
    rows=[]
    for subject,source,value,repeats in [('A','x',0,10),('A','y',100,1),('B','x',100,1)]:
        for _ in range(repeats):rows.append(dict(subject_id=subject,source_id=source,noise_level=.92,true_label_vision=1,
            confidence_0_100=value,valid_C=True,decision_time_s=1.,valid_DT=True))
    # Person A contributes50, person B contributes100; row multiplicity cannot
    # turn the pooled confidence into the ordinary12-row mean.
    assert nested_means(rows,'confidence_0_100','valid_C')=={(.92,1):75.}
    rows[-1]['valid_C']=False
    assert nested_means(rows,'confidence_0_100','valid_C')=={(.92,1):50.}
    assert nested_means(rows,'decision_time_s','valid_DT')=={(.92,1):1.}
