from datetime import datetime,timezone
from tools.watch_research import enrich,current_wang_bo,research_round_id
from tools.wang_bo_dashboard import attach


def test_missing_round_field_is_inferred_only_for_registered_image_schema():
    manifest=dict(stage='research_NMDA_area_fixed_images',run_id='20261031t201300z-nmda-images-test',
                  jobs=[dict(current_NMDA_area_image_v29=True)])
    assert research_round_id(manifest)=='20261031t201300z'
    assert research_round_id(dict(manifest,stage='unrelated')) is None
    assert research_round_id(dict(manifest,run_id='not-a-valid-round')) is None
    assert research_round_id(dict(manifest,jobs=[{}])) is None


def test_native_image_rows_do_not_claim_measured_GPU_or_human_fit(tmp_path,monkeypatch):
    monkeypatch.setattr('tools.watch_research.retained_lines',lambda entry:[])
    monkeypatch.setattr('tools.wang_bo_dashboard.current',lambda root:dict(run_id='images'))
    job=dict(job='image-test',account='yasharrs',tasks=['3class'],n_choices=3,
        kernel_slug='yasharrs/image-test',run_id='images',current_NMDA_area_image_v29=True,
        human_supervised_connector=True,current_trained_R10=True,native_plan=dict(coverage=dict(native_data_paths=405),
        candidates=[dict(circuit=dict(tau_nmda_ms=75.,nmda_conductance_scale=1.3294215237444917))]))
    row=dict(job='image-test',account='yasharrs',version=1,status='RUNNING',
             url='https://www.kaggle.com/code/yasharrs/image-test',lines=[])
    entry=dict(job=job,saved=dict(version_number=1,ref=job['kernel_slug'],status='RUNNING'),state_path=tmp_path/'deployment.json')
    assert current_wang_bo(job)
    value=enrich(row,entry,datetime.now(timezone.utc))
    assert '405 pairedR3 image paths' in value['role'] and '75ms' in value['role']
    assert 'human fit pending' in value['role'] and not value['gpu_fresh']
    view=attach(dict(rows=[value],controller=None),tmp_path,lambda files:{})
    assert 'human fit unverified' in view['context']['research_stage']['name']
    assert view['context']['research_stage']['human_goal_complete'] is False


def test_full_TRAIN_confirmation_has_distinct_role_and_no_live_GPU_inference(tmp_path,monkeypatch):
    monkeypatch.setattr('tools.watch_research.retained_lines',lambda entry:[])
    monkeypatch.setattr('tools.wang_bo_dashboard.current',lambda root:dict(run_id='confirmation'))
    job=dict(job='confirmation-test',account='yasharrs',tasks=['3class'],n_choices=3,
        kernel_slug='yasharrs/confirmation-test',run_id='confirmation',
        current_NMDA_train_confirmation_v29=True,current_NMDA_area_image_v29=False,
        native_plan=dict(coverage=dict(native_data_paths=570)))
    entry=dict(job=job,saved=dict(version_number=1,ref=job['kernel_slug'],status='RUNNING'),
               state_path=tmp_path/'deployment.json')
    row=dict(job=job['job'],account='yasharrs',version=1,status='RUNNING',lines=[])
    value=enrich(row,entry,datetime.now(timezone.utc))
    assert current_wang_bo(job) and not value['gpu_fresh']
    assert '570 new R3 paths' in value['role'] and 'not held/final fit' in value['role']
    view=attach(dict(rows=[value],controller=None),tmp_path,lambda files:{})
    assert 'full ownTRAIN paired NMDA100/75 confirmation' in view['context']['research_stage']['name']
    assert view['context']['research_stage']['human_goal_complete'] is False
