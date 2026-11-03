from pathlib import Path
import json
import pytest
from behavioral.pilot.common import read
from tools import review_background_variance_canaries as reviewer
from tools import run_background_variance_repair_stage as stage
from tools import review_background_variance_construction_canaries as new_reviewer
from tools import run_background_variance_construction_stage as new_stage
ROOT=Path(__file__).resolve().parents[1]
RUN='20261031t201300z-wang-bgvar-repair-20261103t072047z'


@pytest.mark.parametrize('background,expected',[(0,True),(2,False)])
@pytest.mark.parametrize('reviewer',[reviewer,new_reviewer])
def test_scientifically_ineligible_canaries_cannot_release_remaining_accounts(tmp_path,monkeypatch,background,expected,reviewer):
    manifest=read(ROOT/'dist/kaggle_parallel_vision'/RUN/'jobs_manifest.json')
    manifest['jobs']=[j for j in manifest['jobs'] if j['native_plan']['coverage']['shard_index']==0]
    p=tmp_path/'canary.json';p.write_text(json.dumps(manifest))
    state=tmp_path/'deployment.json';state.write_text(json.dumps(dict(jobs={j['job']:{} for j in manifest['jobs']})))
    def fake(job,saved,root,out):
        h=str(job['decision_readout']['threshold_hz']);names=[c['id'] for c in job['native_plan']['candidates']]
        return dict(status='verified',background_crossings={n:{h:background} for n in names},
            preferred_controls={n:{h:dict(eligible=True)} for n in names})
    monkeypatch.setattr(reviewer,'verify',fake)
    value=reviewer.review(p,state,tmp_path/'out')
    assert value['actual_CUDA_CPU_anchor_concurrency_verified']
    assert value['remaining_four_shards_allowed'] is expected
    assert not value['human_fit_accepted'] and not value['goal_complete']


@pytest.mark.parametrize('stage',[stage,new_stage])
def test_existing_repair_controller_is_never_duplicated(tmp_path,monkeypatch,stage):
    p=tmp_path/'jobs.json';p.write_text(json.dumps(dict(jobs=[])))
    record=tmp_path/'stage_controller.json';record.write_text('{"status":"running","pid":123}')
    original=record.read_bytes()
    def forbidden(*a,**k):raise AssertionError('Duplicate controller launched work')
    monkeypatch.setattr(stage.subprocess,'Popen',forbidden)
    with pytest.raises(FileExistsError):stage.run(p,tmp_path/'deployment.json',Path('python.exe'),Path('python.exe'),7)
    assert record.read_bytes()==original
