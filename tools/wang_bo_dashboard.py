"""Small current-stage indexes; avoid parsing the88MB historical continuation."""
from pathlib import Path
import json

def read_small(path):
    try:
        p=Path(path)
        if p.stat().st_size>2*1024**2:return {}
        return json.loads(p.read_text(encoding='utf-8-sig'))
    except (OSError,ValueError,TypeError):return {}

def current(root):
    return read_small(Path(root)/'research/GOAL_EXECUTION_20261103_v29.json')

def attach(value,root,categories):
    value=dict(value);state=current(root);rows=value['rows']
    best=read_small(Path(root)/'research/CURRENT_BEST_FIT_DISPLAY_20261103.json')
    result=best.get('manifest',{}).get('path')
    value['context']=dict(focus_run_id=state.get('run_id'),
        history=[dict(account=r['account'],ref=r.get('job_spec',{}).get('kernel_slug'),version=r.get('version'),status=r.get('status')) for r in rows],
        fit_report={},fit_report_kind='previous_reviewed_incumbents',
        incumbent_review=best,result_directory=str(Path(result).parent) if result else None,
        backup_directory=str(Path(state['state_path']).parent) if state.get('state_path') else None,
        report_is_previous_stage=True,
        research_stage=dict(name='Goal29: native Wang BO initialization; behavioral fit follows verified paths',human_goal_complete=False),
        Wang_added_value_established=False,current_objective='Human choices, DT, RT and confidence; no new accepted fit')
    for row in rows:
        folder=row.get('state_directory');job=row.get('job_spec',{})
        if not folder:continue
        inv=read_small(Path(folder)/'artifact_inventory'/(row.get('job','')+'.json'))
        if inv.get('ref')!=job.get('kernel_slug') or inv.get('version_number')!=row.get('version'):continue
        files=inv.get('files',[])
        row['artifact_details']=dict(bytes=inv.get('downloaded_bytes',sum(f.get('downloaded_bytes',0) for f in files)),
            verified_files=sum(f.get('backup_status') in ('downloaded','verified') for f in files),
            log_retained=bool(inv.get('live_log_backup',{}).get('manifest_path')),errors=inv.get('errors',[])[:2],categories=categories(files))
    return value

def incumbent_panel(value):
    from rich.panel import Panel
    from rich.table import Table
    best=value.get('context',{}).get('incumbent_review',{})
    table=Table(expand=True)
    for name in ('Task','Choice JSD','DT MAE ms','RT MAE ms','Confidence MAE'):
        table.add_column(name)
    for task,record in best.get('selected',{}).items():
        m=record['metrics'];table.add_row(task,f"{m['choice_jsd']:.3f}",f"{1000*m['DT_mean_mae_s']:.1f}",f"{1000*m['RT_mean_mae_s']:.1f}",f"{m['C_mean_mae']:.2f}/100")
    return Panel(table,title='Preserved reviewed fits — previous stage, neither fully accepted',subtitle='Current GPU points are not new human-fit results')
