from pathlib import Path
from datetime import datetime,timezone
from rich.console import Console
from behavioral.pilot.common import read
from tools.watch_research import enrich
from tools.research_dashboard import attach_context,build_dashboard

ROOT=Path(__file__).resolve().parents[1]
RUN='20261031t201300z-wang-bo-init-20261103t005211z'

def test_current_parameters_and_previous_incumbents_are_not_new_fit_results():
    m=read(ROOT/'dist/kaggle_parallel_vision'/RUN/'jobs_manifest.json');work=ROOT.parent/'work/kaggle_parallel_vision'/RUN;state=read(work/'deployment.json');now=datetime.now(timezone.utc);rows=[]
    for j in m['jobs']:
        entry=dict(round_id=m['round_id'],job=j,saved=state['jobs'][j['job']],state_path=work/'deployment.json',stamp=state['jobs'][j['job']]['submitted_at'])
        row=dict(job=j['job'],account=j['account'],version=1,status=entry['saved']['status'],lines=[],url=entry['saved'].get('url',''))
        r=enrich(row,entry,now);assert 'parameter points' in r['role'] and 'human-fit score pending' in r['role'];rows.append(r)
    v=attach_context(dict(round_id=m['round_id'],related_rounds=[m['round_id']],rows=rows,local=[],updated_at=now,active_goal_stage='Goal29 initialization'),ROOT)
    assert v['context']['fit_report_kind']=='previous_reviewed_incumbents' and v['context']['Wang_added_value_established'] is False
    console=Console(record=True,width=180,height=55);console.print(build_dashboard(v,width=180,height=55,now=now,overview=True))
    text=console.export_text();assert 'yasharrs' in text and 'ibrainbytes' in text
