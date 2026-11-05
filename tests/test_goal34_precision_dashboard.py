from datetime import datetime, timezone
import json
from rich.console import Console
from tools import watch_research as watcher, research_dashboard as ui


def entries(tmp_path):
    folder=tmp_path/'work/kaggle_parallel_vision/goal34-incumbent-precision-new'
    folder.mkdir(parents=True)
    result=[]
    for k in (3,4):
        for a in (1.5,2.5):
            name=f'K{k}a{a}'
            spec=dict(job=name,account=name,kernel_slug=name+'/private-point',tasks=[f'{k}class'],
                n_choices=k,run_id=folder.name,incumbent_precision_v34=True,
                incumbent_precision_design=dict(amplitude=a),
                native_plan=dict(batches=[dict(items=[{}]*20)]*34,
                    coverage=dict(native_data_paths=180*k)))
            result.append(dict(job=spec,state_path=folder/'deployment.json',stamp='new',
                saved=dict(ref=spec['kernel_slug'],version_number=1)))
    return folder,result


def test_exact_current_precision_controller_and_full_R1_scope(tmp_path):
    folder,items=entries(tmp_path)
    (folder/'class_shared_coupling_native_controller.json').write_text(json.dumps(dict(
        schema='finite_goal33_class_shared_native_controller_v33',status='running',phase='wrong-old-controller')))
    path=folder/'incumbent_precision_native_controller.json'
    path.write_text(json.dumps(dict(schema='finite_goal34_incumbent_precision_native_controller_v34',
        status='running',phase='monitoring_exact_versions')))
    value=watcher.precision_view(items)
    assert value['jobs']==4 and value['native_paths']==2520
    assert 'Goal34' in value['stage'] and 'source_0' in value['stage'] and 'NOT ACCEPTED' in value['stage']
    assert watcher.controller_label(value['controller']).startswith('Goal34 native precision:')
    path.write_text(json.dumps(dict(schema='foreign',phase='wrong')))
    assert watcher.precision_view(items)['controller'] is None


def test_amplitude_rate_compensation_and_pending_fit_render(tmp_path):
    folder,items=entries(tmp_path)
    rows=[watcher.enrich(dict(account=e['job']['account'],status='RUNNING',version=1,lines=[]),e,
        datetime.now(timezone.utc)) for e in items]
    assert 'event x1.5; Poisson rate /1.5' in rows[0]['role']
    assert all(not r['gpu_fresh'] and 'NOT ACCEPTED' in r['role'] for r in rows)
    value=dict(rows=rows,round_id='round',local=[],updated_at=datetime.now(timezone.utc),
        goal34_precision=watcher.precision_view(items),active_goal_stage=watcher.precision_view(items)['stage'])
    view=watcher.dashboard_context(value,tmp_path)
    assert view['context']['fit_report_kind']=='Goal34_precision_pending'
    assert not view['context']['fit_report'] and 'goal33' not in view
    console=Console(record=True,width=180,height=48)
    console.print(ui.build_dashboard(view,width=180,height=48,overview=True))
    text=console.export_text()
    assert 'Goal34' in text and 'NOT ACCEPTED' in text
    assert 'Pending Ax trials' not in text and 'Goal33 Ax' not in text


def test_terminal_status_requires_fresh_native_review_not_fit_claim(tmp_path):
    _,items=entries(tmp_path)
    row=watcher.enrich(dict(account=items[0]['job']['account'],status='COMPLETE',version=1,lines=[]),
        items[0],datetime.now(timezone.utc))
    assert 'independently verify' in row['stage_line'] and 'NOT ACCEPTED' in row['stage_line']
    assert not row['gpu_fresh']
