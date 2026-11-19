"""Show the independently closed K3 experiment and unique new W0 run."""
from pathlib import Path
from datetime import datetime,timezone
import ast,hashlib,json,shutil
B=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
R=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
O=B/'output/filtered_wang_fit_20261118_01';I=B/'output/filtered_wang_fit_20261118_01_independent';P=Path(__file__).resolve().parent
def pin(p):
    raw=p.read_bytes();return dict(path=str(p),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))
def read(p):return json.loads(p.read_bytes())
def put(p,x):
    with p.open('x',encoding='utf8',newline='\n') as f:json.dump(x,f,indent=2,ensure_ascii=False);f.write('\n')
    return pin(p)
def main():
    previous=I/'serve_reviewed_native_portal_10.py'
    template='''"""Display actual closed K3 results and the newly submitted W0 model."""
import argparse,hashlib,importlib.util
from pathlib import Path
from http.server import ThreadingHTTPServer
PREVIOUS=Path(__file__).with_name('serve_reviewed_native_portal_10.py')
assert hashlib.sha256(PREVIOUS.read_bytes()).hexdigest()=='PREVIOUS_HASH'
spec=importlib.util.spec_from_file_location('_reviewed_portal10',PREVIOUS)
previous=importlib.util.module_from_spec(spec);spec.loader.exec_module(previous);base=previous.base
base.portal_http.ASSETS=set(base.portal_http.ASSETS)|{'k3_cowhorse_review.html','k3_cowhorse_r1_pooled.svg','k3_cowhorse_r1_by_class.svg'}
def refresh(baseline,configuration,gate):
    state=previous.refresh(baseline,configuration,gate)
    for item in configuration.get('independently_reviewed_CowHorse_feature_R1_jobs',[]):
        report=base.checked(item['review']);assert report['status']=='passed' and report['files_rehashed']==370 and report['DATA_paths']==1080 and not report['accepted']
        assert report['independent_reference_array_comparison']['array_comparisons']==351
        rows=[row for account in state['accounts'] for row in account.get('jobs',[]) if row['ref']==item['ref']];assert len(rows)==1
        row=rows[0];assert row['status']=='COMPLETE'
        row['batches']=dict(done=54,total=54,percent=100.,source='independent_full_native_R1_review')
        row['stage']='بررسی مستقل کامل؛ هزینه۵٫۱٪ بدتر شد؛ اتصال قبلی حفظ شد.'
        row['scientific_review']=dict(review=item['review'],accepted=False,actual_R1_only=True,J_reduction_percent=report['reduction_J_percent'],figures='/k3_cowhorse_review.html')
    for item in configuration.get('prospective_W0_CowRest_native_jobs',[]):
        doc=base.checked(item['deployment']);att=base.checked(item['attestation'])
        assert doc['job']['kernel_slug']==att['ref']==item['ref'] and att['submitted_deployment']==item['deployment']
        assert att['version_number']==1 and att['is_private'] and att['enable_gpu'] and not att['enable_tpu']
        rows=[row for account in state['accounts'] for row in account.get('jobs',[]) if row['ref']==item['ref']];assert len(rows)==1
        row=rows[0];batches=row.get('batches') or {}
        if row['status']=='RUNNING':row['stage']=(f"شبیه‌سازی تصاویر؛ {batches['done']}/{batches['total']} دسته" if batches.get('done',0)>0 else 'آماده‌سازی و کنترل‌های فنی؛ هزینهٔ رفتاری تازه هنوز ثبت نشده است.')
        row['intervention']='اصلاح محدود وزن‌های مشترک گاو در برابر سه گزینهٔ دیگر؛ پارامترهای ونگ ثابت'
        row['scientific_review']=dict(accepted=False,CPU_grouped_stability_is_not_native_fit=True,actual_R1_only=True)
        state['current_scientific_stage']='اصلاح تازهٔ سه‌کلاسه نتیجه را بهتر نکرد؛ آزمون وزن‌های مشترک چهارکلاسه در جریان است. هر دو معیار اصلی و تمام کنترل‌های نهایی برقرارند.'
    return state
def main():
    p=argparse.ArgumentParser()
    for name in ('directory','baseline','cache','configuration','API-gate'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--port',type=int,default=8766);a=p.parse_args()
    refresh(base.read(a.baseline),base.read(a.configuration),a.API_gate)
    a.cache.parent.mkdir(parents=True,exist_ok=True)
    state=base.PortalState(lambda:refresh(base.read(a.baseline),base.read(a.configuration),a.API_gate),20,a.cache)
    with ThreadingHTTPServer(('127.0.0.1',a.port),base.PortalHandler) as server:
        server.static_root=a.directory.resolve();server.portal_state=state;state.start()
        print(f'Reviewed native portal http://127.0.0.1:{a.port}/?view=live',flush=True)
        try:server.serve_forever()
        finally:state.close()
if __name__=='__main__':main()
'''.replace('PREVIOUS_HASH',pin(previous)['sha256'])
    ast.parse(template);source=I/'serve_reviewed_native_portal_11.py'
    with source.open('x',encoding='utf8',newline='\n') as f:f.write(template)
    assets=R/'tools/research_portal_assets';figures=O/'K3_CowHorse_feature_figures_01'
    for a,b in [('K3_CowHorse_feature_R1_pooled.svg','k3_cowhorse_r1_pooled.svg'),('K3_CowHorse_feature_R1_by_class.svg','k3_cowhorse_r1_by_class.svg')]:
        shutil.copyfile(figures/a,assets/b);assert (figures/a).read_bytes()==(assets/b).read_bytes()
    d=Path(read(O/'W0_CowRest_native_preparation_02/report.json')['deployment']['path']);doc=read(d);ref=doc['job']['kernel_slug']
    config=read(O/'local_observer_portal_configuration_12.json');config['jobs'].append(dict(ref=ref,version=1,deployment=pin(d)))
    config['independently_reviewed_CowHorse_feature_R1_jobs']=[dict(ref='yasharkhiabanian/t11-cowhorsefeat-a84be87b8581',review=pin(O/'K3_CowHorse_feature_independent_review_01/report.json'))]
    config['prospective_W0_CowRest_native_jobs']=[dict(ref=ref,deployment=pin(d),attestation=pin(d.with_name('official_start_attestation.json')))]
    cp=put(O/'local_observer_portal_configuration_13.json',config)
    baseline=read(O/'portal_baseline_CowHorse_09.json');account=next(a for a in baseline['accounts'] if a['account']=='yasharkhiabanian')
    assert not any(j['ref']==ref for a in baseline['accounts'] for j in a.get('jobs',[]))
    account['jobs'].append(dict(id=doc['job']['job'],ref=ref,version=1,status=doc['submission']['status'],checked_at=doc['submission']['checked_at'],source='Official exact-v1 submitted source',url=doc['submission']['url'],latest_only=False,
        phase='shared_W0_CowRest_R1',stage='Awaiting exact worker telemetry',batches=None,gpu=dict(fresh=False,age_seconds=None,measured_at=None,devices=[]),artifacts=dict(verified_files=0,bytes=0),logs=[],error='',cli=None))
    admission=read(d.with_name('fresh_feedback_admission_01.json'));q=admission['quota'];account['quota']=dict(status='available',checked_at=admission['checked_at'],total_hours=q['total_seconds']/3600.,used_hours=q['used_seconds']/3600.,remaining_hours=q['unreserved_seconds']/3600.,error='',source='official_authenticated_quota_before_this_submission')
    bp=put(O/'portal_baseline_CowRest_10.json',baseline)
    print(json.dumps(dict(source=pin(source),configuration=cp,baseline=bp,remote_API_requests=0)))
if __name__=='__main__':main()
