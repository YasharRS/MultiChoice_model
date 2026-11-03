import json
from datetime import datetime, timezone

from tools.watch_research import current_wang_bo, enrich, research_round_id, submitted
from tools.wang_bo_dashboard import attach


def test_class_mix_manifest_discovery_without_mutating_submitted_bytes(tmp_path):
    root = tmp_path / 'repo'; run = '20261031t201300z-class-mix-test'
    folder = root / 'dist/kaggle_parallel_vision' / run; folder.mkdir(parents=True)
    manifest = dict(run_id=run, jobs=[dict(job='mix', account='ibrainbytes',
        kernel_slug='ibrainbytes/mix', current_class_mix_image_v29=True)])
    path = folder / 'jobs_manifest.json'; path.write_text(json.dumps(manifest))
    before = path.read_bytes()
    state = tmp_path / 'work/kaggle_parallel_vision' / run; state.mkdir(parents=True)
    (state / 'deployment.json').write_text(json.dumps(dict(run_id=run,
        jobs=dict(mix=dict(ref='ibrainbytes/mix', version_number=1, status='RUNNING')))))
    assert research_round_id(manifest) == '20261031t201300z'
    assert research_round_id(dict(manifest, jobs=[{}])) is None
    assert len(submitted(root, '20261031t201300z')) == 1
    assert path.read_bytes() == before


def test_native_class_mix_row_never_promotes_CPU_or_GPU_assignment(tmp_path, monkeypatch):
    monkeypatch.setattr('tools.watch_research.retained_lines', lambda entry: [])
    monkeypatch.setattr('tools.wang_bo_dashboard.current', lambda root: dict(run_id='mix'))
    job = dict(job='mix', account='ibrainbytes', tasks=['4class'], n_choices=4,
        kernel_slug='ibrainbytes/mix', run_id='mix', current_class_mix_image_v29=True,
        human_supervised_connector=True, native_plan=dict(coverage=dict(native_data_paths=300)))
    entry = dict(job=job, saved=dict(version_number=1, ref=job['kernel_slug'], status='RUNNING'),
                 state_path=tmp_path / 'deployment.json')
    row = dict(job='mix', account='ibrainbytes', version=1, status='RUNNING', lines=[])
    value = enrich(row, entry, datetime.now(timezone.utc))
    assert current_wang_bo(job) and not value['gpu_fresh']
    assert '300 pairedR3' in value['role'] and 'human-TRAIN12parameter' in value['role']
    assert 'native human fit pending' in value['role']
    view = attach(dict(rows=[value], controller=None), tmp_path, lambda files: {})
    assert 'class mix through frozen full Wang' in view['context']['research_stage']['name']
    assert view['context']['research_stage']['human_goal_complete'] is False
