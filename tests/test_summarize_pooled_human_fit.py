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


def test_current_bank_budget_carry_keeps_registered_attempt_set(tmp_path,monkeypatch):
    """Carried numeric seconds must not overwrite the expected fit identities."""
    import json
    from tools import summarize_pooled_human_fit as summary
    from behavioral.research.pooled_protocol import training_signature
    from behavioral.pilot.common import sha
    def save(path,value):
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(value))
        return str(path)
    rows=[dict(human(f'p{i}',0,f's{j}',0,1.),task='3class') for i in range(5) for j in range(5)]
    dataset={}
    for name in ('trials','cohort','preprocessing_manifest'):
        p=tmp_path/(name+'.json');save(p,{})
        dataset[name+'_path']=str(p);dataset[name+'_sha256']=sha(p)
    folds={}
    for grouping,field,prefix in (('source','source_id','p'),('subject','subject_id','s')):
        folds[grouping]=[]
        for i in range(5):
            train=[r for r in rows if r[field]!=prefix+str(i)]
            folds[grouping].append(dict(fold=i,train_ids=[prefix+str(j) for j in range(5) if j!=i],
                validation_ids=[prefix+str(i)],train_signature=training_signature(train),
                norms={'choice_jsd':1.,'DT':1.,'RT':1.,'C':1.},accuracy_margin=1.,
                human_human_margins={},bootstrap={}))
    protocol=tmp_path/'protocol.json'
    save(protocol,dict(schema='pooled_human_fit_protocol_v1',dataset=dataset,
                       tasks={'3class':dict(classes=['a'],folds=folds)}))
    monkeypatch.setattr(summary,'read_rows',lambda p:rows)
    def figure(task,result,output,**kwargs):
        p=output/(task+'.png');p.write_bytes(b'unit-test-plot');return p
    monkeypatch.setattr(summary,'render_task',figure)
    fits=tmp_path/'fits';attempts=[]
    native=tmp_path/'native.json';save(native,[])
    proof=tmp_path/'bank.json';save(proof,dict(schema='locked_trained_full_noisy_pilot_bank_v1'))
    allowance=tmp_path/'allowance.json';save(allowance,{})
    for grouping in summary.GROUPINGS:
        for i in range(5):
            for arm in summary.ARMS:
                p=fits/f'{grouping}_{i}_{arm}'/'result.json'
                binding=dict(task='3class',grouping=grouping,fold=i,confidence=arm,
                             protocol_sha256=sha(protocol),dataset=dataset)
                for name,path in (('native',native),('native_proof',proof),('allowance',allowance)):
                    binding[name+'_path']=str(path);binding[name+'_sha256']=sha(path)
                save(p,dict(schema='pooled_mean_observation_fold_v1',status='failed',binding=binding,
                            error='Synthetic failed fit; no valid model scores',charged_wall_seconds=.25))
                log=p.with_suffix('.log');log.write_text('failed')
                attempts.append(dict(task='3class',process_wall_seconds=.25,result_path=str(p),
                                     result_sha256=sha(p),log_path=str(log),log_sha256=sha(log)))
    prior=tmp_path/'prior.json';save(prior,{'observed_fit_costs':{'3class':{'retained_after_outer_process_charges':100.}}})
    plan=tmp_path/'plan.json';save(plan,{})
    save(fits/'outer_ledger.json',dict(status='complete',protocol_sha256=sha(protocol),
        plan_path=str(plan),plan_sha256=sha(plan),budget_source_path=str(prior),budget_source_sha256=sha(prior),
        retained_before_run={'3class':100.},code_sha256={},attempts=attempts,
        total_process_wall_seconds={'3class':5.}))
    result=summary.run(protocol,fits,tmp_path/'out')
    assert result['expected_attempts']==20 and result['attempts_present']==20
    assert result['observed_fit_costs']['3class']['retained_after_outer_process_charges']==95.
    assert not result['all_40_fits_converged']
