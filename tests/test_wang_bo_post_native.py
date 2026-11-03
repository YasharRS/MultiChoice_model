import json
from tools.run_wang_bo_post_native import native_ready

def test_complete_status_alone_cannot_start_human_fitting(tmp_path):
    for name in ('stage_controller.json','native_controller.json'):(tmp_path/name).write_text(json.dumps(dict(status='native_bank_verified')))
    assert not native_ready(tmp_path)
    folder=tmp_path/'verified_01';folder.mkdir();bank=dict(status='verified',schema='native_Wang_context_GP_bank_v29',native_data_paths=9000,physical_candidates=[{}]*14,logical_context_views=[{}]*20)
    (folder/'comparison.json').write_text(json.dumps(bank));assert native_ready(tmp_path)
    bank['native_data_paths']=8999;(folder/'comparison.json').write_text(json.dumps(bank));assert not native_ready(tmp_path)
    bank['native_data_paths']=9000;(folder/'comparison.json').write_text(json.dumps(bank));(tmp_path/'native_controller.json').write_text(json.dumps(dict(status='needs_review')));assert not native_ready(tmp_path)
