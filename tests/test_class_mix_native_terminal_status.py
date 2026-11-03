import hashlib
import json

from tools.class_mix_native_dashboard_status import verified_review, stage_label


def test_native_negative_closure_is_exact_and_not_human_fit_acceptance(tmp_path):
    root=tmp_path/'repo';(root/'research').mkdir(parents=True)
    run='class-mix-run';base=tmp_path/'work/kaggle_parallel_vision'/run/'verified_01';base.mkdir(parents=True)
    def save(name,data):
        p=base/name;p.write_text(json.dumps(data))
        return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    result=dict(status='scientific_negative_independently_verified',run_id=run,
        human_fit_accepted=False,best_replaced=False,new_observer_fits=0,all_available_outputs_preserved=True,
        native_bank=save('comparison.json',dict(status='verified',native_data_paths=600)),
        choice_TRAIN_review=save('choices.json',dict(status='verified',eligible_for_matched_TRAIN_observer_calibration=False)),
        preservation=save('preservation.json',dict(status='verified_all_published_hashes',files=1088)))
    path=root/'research/POST_RELU_CLASS_MIX_NATIVE_RESULT_20261103_v29.json'
    path.write_text(json.dumps(result))
    assert verified_review(root,run)==result
    assert verified_review(root,'other-run') is None
    assert 'no new time/confidence fit' in stage_label()
    path.write_text(json.dumps(dict(result,human_fit_accepted=True)))
    assert verified_review(root,run) is None
    path.write_text(json.dumps(result));(base/'choices.json').write_text('{}')
    assert verified_review(root,run) is None
