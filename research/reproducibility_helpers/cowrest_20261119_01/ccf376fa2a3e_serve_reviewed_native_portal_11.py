"""Display actual closed K3 results and the newly submitted W0 model."""
import argparse,hashlib,importlib.util
from pathlib import Path
from http.server import ThreadingHTTPServer
PREVIOUS=Path(__file__).with_name('serve_reviewed_native_portal_10.py')
assert hashlib.sha256(PREVIOUS.read_bytes()).hexdigest()=='7ee59df2ced5fe6feacab9c934426b41129ef064c696bba9cc4b812c96e3cf9f'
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
