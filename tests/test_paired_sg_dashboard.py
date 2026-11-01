"""Read-only paired-pilot display tests; no terminal,API or training launch."""
import copy,io,json
from datetime import datetime,timedelta,timezone
from rich.console import Console
import pytest
from tools import watch_research as watch
from tools import watch_kaggle_vision as integrated
from tools import research_dashboard as ui


def fixture(tmp_path,*,status='RUNNING',version=1):
    now=datetime(2026,11,1,12,tzinfo=timezone.utc)
    job=dict(job='paired',account='ibrainbytes',kernel_slug='ibrainbytes/paired',tasks=['3class'],
        family='paired_sg_stdp',stage='research_paired_sg_stdp_pilot',run_id='pilot',gpu_required=True,max_epochs=2)
    state=tmp_path/'deployment.json'
    entry=dict(job=job,state_path=state,saved=dict(ref=job['kernel_slug'],version_number=1))
    payload=dict(task='3class',family='paired_sg_stdp',phase='paired_conv3_training',epoch=1,done=125,total=897,
        matched_completed_pairs=125,measured_at=now.isoformat(),remaining_seconds=2300,elapsed_seconds=1000,
        arms={a:dict(completed_presentations=125,counts=dict(updates=100,silence=25),epochs=[]) for a in ('sg','stdp')},
        metrics=dict(sg=dict(loss=.7,conv3_gradient_norm_before_clip=.123),stdp=dict(winner_updates=8)))
    gpu=dict(ref=job['kernel_slug'],version_number=1,measured_at=now.isoformat(),
        gpus=[dict(index=0,name='Tesla T4',utilization_percent=83,memory_used_bytes=1024**3)])
    row=dict(account=job['account'],job=job['job'],version=version,status=status,
        url='https://www.kaggle.com/code/'+job['kernel_slug'],all_lines=['VISION_TRAIN '+json.dumps(payload),'VISION_GPU '+json.dumps(gpu)])
    return row,entry,now,payload,gpu


def shown(renderable,width=160):
    stream=io.StringIO();Console(file=stream,width=width,color_system=None).print(renderable)
    return stream.getvalue()


def test_long_pair_reports_keep_valid_json_and_redact_credentials():
    payload=dict(family='paired_sg_stdp',phase='paired_conv3_training',token='do-not-display',arms={})
    for arm in ('sg','stdp'):
        payload['arms'][arm]=dict(counts={f'class_{i}_noise_{j}':100 for i in range(3) for j in range(6)},
            epochs=[dict(records=[dict(noise=n,recall=[.3,.4,.5],balanced_accuracy=.4,zero_activity=3,n=225) for n in range(6)]) for _ in range(2)])
    raw='VISION_TRAIN '+json.dumps(payload)
    assert len(raw)>2048
    parsed=list(integrated._event_lines(raw))
    actual=json.loads(parsed[0].split(' ',1)[1])
    assert actual['arms']==payload['arms'] and 'do-not-display' not in parsed[0]
    assert len(parsed[0])<=32768


def test_pair_role_epoch_perarm_updates_and_gpu_are_visible_without_wang_claim(tmp_path):
    row,entry,now,p,_=fixture(tmp_path);result=watch.enrich(row,entry,now)
    assert 'paired SG / class-modulated STDP' in result['role'] and 'human fit pending' in result['role']
    assert result['paired_training']['epoch']==1 and 'SG 100 / class-STDP 100 updates' in result['stage_line']
    progress=ui.progress(result)
    assert progress['done']==125 and progress['total']==1794 and progress['source']=='paired_worker_log'
    text=shown(ui.card(result,now,160,height=46))
    for label in ('3 CHOICES','Epoch 1/2','125/897','SG: 125 presentations','100 updates','25 silent',
            'Class-modulated STDP','Conv3 gradient 0.123','Last reported work budget:','83%','LIVE'):
        assert label in text
    assert 'frozen SNN + full Wang' not in text
    overview=shown(ui.overview_panel(dict(rows=[result],context={}),now,160,height=50))
    assert 'SG / class-STDP' in overview and 'epoch 1/2' in overview and '125/1794' in overview
    assert 'no new SNN training' not in overview


def test_validation_phase_keeps_last_pair_counts_and_does_not_treat_images_as_pairs(tmp_path):
    row,entry,now,p,_=fixture(tmp_path)
    newer=dict(task='3class',family='paired_sg_stdp',phase='training_diagnostic',done=200,total=225,
        measured_at=(now+timedelta(seconds=10)).isoformat(),remaining_seconds=2200,matched_completed_pairs=125)
    row['all_lines'].append('VISION_TRAIN '+json.dumps(newer))
    result=watch.enrich(row,entry,now+timedelta(seconds=10))
    assert ui.progress(result)['done']==125 and ui.progress(result)['total']==1794
    assert 'held-out visual TRAIN' in ui.phase(result)
    assert result['paired_training']['epoch']==1 and result['progress']['done']==200


@pytest.mark.parametrize('version',(True,2,None))
def test_paired_progress_and_gpu_require_literal_exact_version1(tmp_path,version):
    row,entry,now,_,_=fixture(tmp_path,version=version);result=watch.enrich(row,entry,now)
    assert not result.get('paired_training') and result['gpu'] is None and not result['gpu_fresh']
    assert ui.progress(result) is None


@pytest.mark.parametrize('damage',('ref','version','bool_version','stale','future','ended'))
def test_real_gpu_samples_never_infer_live_use_from_assignment_or_stale_status(tmp_path,damage):
    row,entry,now,p,g=fixture(tmp_path)
    if damage=='ref':g['ref']='another/notebook'
    elif damage=='version':g['version_number']=2
    elif damage=='bool_version':g['version_number']=True
    elif damage=='stale':g['measured_at']=(now-timedelta(seconds=91)).isoformat()
    elif damage=='future':g['measured_at']=(now+timedelta(seconds=120)).isoformat()
    else:row['status']='COMPLETE'
    row['all_lines'][-1]='VISION_GPU '+json.dumps(g)
    result=watch.enrich(row,entry,now)
    assert not result['gpu_fresh'] and not any(v['fresh'] for v in ui.gpu_rows(result,now))


def test_complete_and_old_worker_events_do_not_claim_completed_training_or_healthy_progress(tmp_path):
    row,entry,now,_,_=fixture(tmp_path)
    stale=watch.enrich(copy.deepcopy(row),entry,now+timedelta(seconds=301))
    text=shown(ui.card(stale,now+timedelta(seconds=301),160))
    assert 'progress unverified' in text and 'LIVE' not in text
    row['status']='COMPLETE';result=watch.enrich(row,entry,now)
    assert ui.progress(result)['done']==125 and 'validate paired coverage' in ui.phase(result)
    assert not result['gpu_fresh']


def test_old_or_wrong_source_progress_does_not_replace_newer_matched_pair_report(tmp_path):
    row,entry,now,p,_=fixture(tmp_path)
    old=dict(p,done=50,matched_completed_pairs=50,measured_at=(now-timedelta(seconds=10)).isoformat())
    for arm in old['arms']:old['arms'][arm]=dict(completed_presentations=50,counts=dict(updates=30,silence=20))
    invalid=dict(p,matched_completed_pairs=999,measured_at=(now+timedelta(seconds=20)).isoformat())
    row['all_lines']+=['VISION_TRAIN '+json.dumps(old),'VISION_TRAIN '+json.dumps(dict(p,task='4class')),
        'VISION_TRAIN '+json.dumps(invalid)]
    result=watch.enrich(row,entry,now)
    assert result['paired_training']['matched_completed_pairs']==125 and result['progress']['measured_at']==p['measured_at']


def test_restart_discovers_newly_submitted_pilot_but_not_prepared_only_jobs(tmp_path,monkeypatch):
    root=tmp_path/'repo';directory=root/'dist/kaggle_parallel_vision/pilot';directory.mkdir(parents=True)
    row,entry,now,p,g=fixture(tmp_path)
    (directory/'jobs_manifest.json').write_text(json.dumps(dict(stage=entry['job']['stage'],run_id='pilot',round_id='round',jobs=[entry['job']])))
    assert watch.submitted(root,'round')==[]
    state=root.parent/'work/kaggle_parallel_vision/pilot/deployment.json';state.parent.mkdir(parents=True)
    state.write_text(json.dumps(dict(run_id='pilot',jobs={'paired':dict(ref=entry['job']['kernel_slug'],version_number=1,status='RUNNING',submitted_at=now.isoformat())})))
    monkeypatch.setattr(watch,'poll_one',lambda job,saved,lines:copy.deepcopy(row))
    restarted=watch.snapshot('round',root)
    active=next(r for r in restarted['rows'] if r['account']=='ibrainbytes')
    assert active['paired_training']['matched_completed_pairs']==125 and active['gpu_fresh'] is False
    # The old fixed timestamp is intentionally stale at a real cold-start clock.
    assert 'paired SG' in active['role']


def test_artifact_note_does_not_claim_snn_training_never_occurs_for_sg_pilot(tmp_path):
    row,entry,now,_,_=fixture(tmp_path);result=watch.enrich(row,entry,now)
    note=shown(ui.artifacts_panel(dict(rows=[result]),42))
    assert 'trains Conv3 only' in note and 'these Wang runs do not retrain' not in note
