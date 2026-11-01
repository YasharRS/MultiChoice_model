import json
from pathlib import Path
from tools import update_experiment_register as register


def test_failed_methods_are_preserved_and_human_rows_are_not_published(tmp_path,monkeypatch):
    repo=tmp_path/'repo';repo.mkdir();root=tmp_path/'work/iterative_human_fit'/register.PHASE
    monkeypatch.setattr(register,'ROOT',repo);monkeypatch.setattr(register,'WORKSPACE',tmp_path)
    def save(relative,value):
        p=root/relative;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(value));return p
    save('learning_review_02/comparison.json',dict(cases=[dict(ref='owner/failure',version=1,task='3class',
        variant='synaptic_normalization',worker_status='failed',status='failed_preserved_excluded')]))
    metrics=dict(n=60,presented_counts=[20]*3,response_counts=[15,20,25],response_frequencies=[.25,1/3,5/12])
    save('human_class_bias_audit_20261101/summary.json',dict(interpretation='descriptive; not pure criterion',
        tasks={'3class':dict(classes=['cow','dog','horse'],subjects=20,all_noisy=metrics,by_noise={'0.92':metrics},
                            per_subject={'DO_NOT_PUBLISH_SUBJECT':{'raw_trial':'DO_NOT_PUBLISH_TRIAL'}})}))
    class Git:
        stdout='abc123|2026-11-01T00:00:00+00:00|Meaningful source change\n'
    monkeypatch.setattr(register.subprocess,'run',lambda *a,**k:Git())
    value=register.publish(repo/'research');raw=(repo/'research/experiment_register.json').read_text()
    assert not value['goal_complete'] and not value['human_fit_accepted']
    assert value['entries'][0]['status']=='failed_preserved_excluded'
    assert 'DO_NOT_PUBLISH' not in raw
    assert (repo/'research/CODE_CHANGELOG.txt').exists()
    for entry in value['entries']:
        for proof in entry['evidence']:
            assert len(proof['sha256'])==64 and (tmp_path/proof['workspace_path']).exists()
