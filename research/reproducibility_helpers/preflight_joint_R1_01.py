from pathlib import Path
import json,traceback
SOURCE=Path(__file__).with_name('preflight_next_R3_pair_02.py')
text=SOURCE.read_text(encoding='utf8')
changes={
"p.add_argument('--other-deployment',type=Path,required=True)": "p.add_argument('--other-deployment',type=Path)\np.add_argument('--active-deployment',type=Path,action='append',default=[])\np.add_argument('--active-wall-quote',type=float,action='append',default=[])",
"doc, other=read(a.deployment),read(a.other_deployment)": "doc=read(a.deployment)\nassert len(a.active_deployment)==len(a.active_wall_quote) and all(x>0 for x in a.active_wall_quote)\nactive={}\nfor path,quote in zip(a.active_deployment,a.active_wall_quote):\n    current=read(path)\n    assert current['status']=='exact_private_v1' and current['submission']['version_number']==1\n    assert current['job']['account']==doc['job']['account'] and current['job']['kernel_slug']!=doc['job']['kernel_slug']\n    assert current['job']['kernel_slug'] not in active\n    active[current['job']['kernel_slug']]=dict(deployment=pin(path),quote=quote,source_fingerprint=current['source_fingerprint'],version=1)\nreserved=sum(x['quote'] for x in active.values())",
"local=[read(path.parent/'local_preparation.json') for path in (a.deployment,a.other_deployment)]": "paths=[a.deployment]+([a.other_deployment] if a.other_deployment else [])+a.active_deployment\nassert len(set(paths))==len(paths)\nlocal=[read(path.parent/'local_preparation.json') for path in paths]",
"schema='next_paired_R3_exact_operational_preflight_v1'": "schema='focused_R1_exact_operational_preflight_v1'",
"other_deployment=pin(a.other_deployment)": "other_deployment=pin(a.other_deployment) if a.other_deployment else None, active_deployments=active",
"expected={}": "expected={ref:entry['source_fingerprint'] for ref,entry in active.items()}",
"assert state['status'] not in ('RUNNING','QUEUED','PENDING'), 'Another recent exact owned run is active; reserve its quota or use another account'": "if state['status'] in ('RUNNING','QUEUED','PENDING'):\n            assert ref in active and int(version)==active[ref]['version'], 'Unreconciled active owned run'\n            exact,fp=exact_kernel(client,ref,int(version))\n            assert exact.is_private is True and fp==active[ref]['source_fingerprint'], 'Active source differs from exact submitted project point'",
"assert remaining>=a.quote, 'Measured conservative wall quote exceeds actual remaining quota'": "assert remaining>=a.quote+reserved, 'Measured wall quote plus conservative active reservations exceeds actual quota'",
"reserved_seconds=0.": "reserved_seconds=reserved",
"First25 owner PROFILE entries, with both known exact private parent positive controls required": "First25 owner PROFILE entries, with all declared exact private parent/active positive controls required",
"Every addressable listed owned run is terminal. Blank-ref entries remain unknown; this is not an all-account absence proof.": "Every addressable listed owned run is terminal or an explicitly pinned active project point with its full wall quote reserved. Blank-ref entries remain unknown; no all-account absence claim.",
}
for before,after in changes.items():
    assert text.count(before)==1,(before,text.count(before))
    text=text.replace(before,after,1)
try:
    exec(compile(text,str(Path(__file__).resolve())+'::audited_operational_adapter','exec'),globals())
except Exception as exc:
    # SDK exception strings may include signed URLs. Keep only safe source locations.
    failure=dict(schema='focused_R1_preflight_failure_v1',error_type=type(exc).__name__,
        source_locations=[dict(file=Path(x.filename).name,line=x.lineno,function=x.name) for x in traceback.extract_tb(exc.__traceback__)],
        native_submissions=0,signed_urls_recorded=False)
    target=Path(__file__).with_name('joint_R1_preflight_failure_'+__import__('datetime').datetime.now().strftime('%H%M%S%f')+'.json')
    target.write_text(json.dumps(failure,indent=2),encoding='utf8')
    print(json.dumps(dict(status='preflight_needs_review',receipt=str(target),error_type=type(exc).__name__)))
    raise SystemExit(2)
