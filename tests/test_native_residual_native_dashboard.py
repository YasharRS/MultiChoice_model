from pathlib import Path
from datetime import datetime,timezone
from behavioral.pilot.common import read
from tools.watch_research import enrich,current_wang_bo
from tools.research_dashboard import attach_context


def test_rank1_transfer_scope_is_separate_from_accepted_human_fit_or_live_gpu(tmp_path):
    root=Path(__file__).resolve().parents[1]
    run='20261031t201300z-rank1-native-20261103t041511z'
    manifest=read(root/'dist/kaggle_parallel_vision'/run/'jobs_manifest.json');rows=[]
    for j in manifest['jobs']:
        assert current_wang_bo(j) and j['human_supervised_connector'] and not j['recurrent_fitting']
        row=dict(job=j['job'],account=j['account'],version=1,status='RUNNING',lines=[])
        entry=dict(round_id=manifest['round_id'],job=j,saved={},state_path=tmp_path/'deployment.json')
        r=enrich(row,entry,datetime.now(timezone.utc));rows.append(r)
        assert 'rank1 human-TRAIN connector transfer' in r['role'] and 'pairedR3' in r['role']
        assert 'fit pending' in r['role'] and r['gpu'] is None
    value=attach_context(dict(round_id=manifest['round_id'],related_rounds=[manifest['round_id']],rows=rows),root)
    assert value['context']['fit_report_kind']=='previous_reviewed_incumbents'
    assert not value['context']['Wang_added_value_established']
