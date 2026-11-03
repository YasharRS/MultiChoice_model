import hashlib,json
from tools.wang_bo_dashboard import _coupling_stage_progress


def test_coupling_proxy_and_prepared_inputs_are_not_native_or_human_fit(tmp_path):
    def save(name,value):
        p=tmp_path/name;p.write_text(json.dumps(value))
        return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    config=dict(K4_TRAIN_review=save('TRAIN.json',dict(status='verified_negative_proposal_preserved',fits_replayed=9,
                 selected=dict(baseline_mean_NLL=1.6853552887163357,mean_NLL=1.6755757293696687))),
                K3_input_preflight=save('input.json',dict(status='capsule_and_all_input_programs_verified_not_native_submitted')))
    rows=_coupling_stage_progress(config)
    assert len(rows)==2 and '0.58%' in rows[0]['phase']
    assert rows[0]['status']=='verified_negative_proposal_preserved'
    assert rows[1]['status']=='inputs_verified_native_not_submitted'
    assert all(not r['full_human_fit_acceptance_met'] and not r['process_liveness_verified']
               and r['new_native_paths']==0 and r['calibrations_complete']==0 for r in rows)
