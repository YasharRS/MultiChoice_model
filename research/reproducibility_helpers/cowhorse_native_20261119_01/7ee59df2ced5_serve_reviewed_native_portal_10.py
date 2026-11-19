"""Show the new two-head K3 experiment from its unique exact-version observer."""
import argparse,hashlib,importlib.util
from pathlib import Path
from http.server import ThreadingHTTPServer
PREVIOUS=Path(__file__).with_name('serve_reviewed_native_portal_09.py')
assert hashlib.sha256(PREVIOUS.read_bytes()).hexdigest()=='d01da546f0ba82cd707f3fd78f02f8dba536f746f8beeccd3b5aa83228531494'
spec=importlib.util.spec_from_file_location('_reviewed_portal09',PREVIOUS)
previous=importlib.util.module_from_spec(spec);spec.loader.exec_module(previous)
base=previous.base

def refresh(baseline,configuration,gate):
    state=previous.refresh(baseline,configuration,gate)
    for item in configuration.get('prospective_CowHorse_native_jobs',[]):
        deployment=base.checked(item['deployment']);attestation=base.checked(item['official_attestation'])
        assert deployment['job']['kernel_slug']==attestation['ref']==item['ref']
        assert attestation['submitted_deployment']==item['deployment'] and attestation['version_number']==1
        assert attestation['is_private'] and attestation['enable_gpu'] and not attestation['enable_tpu']
        assert deployment['request']['global_sensory_gain_by_role']==dict(reference=1.,candidate=1.)
        matches=[row for account in state['accounts'] for row in account.get('jobs',[]) if row['ref']==item['ref']]
        assert len(matches)==1
        row=matches[0];row['intervention']='اصلاح محدود وزن‌های مشترک گاو–اسب؛ ونگ و قدرت کلی ورودی ثابت'
        row['scientific_review']=dict(accepted=False,new_effective_head=True,CPU_proxy_is_not_native_fit=True,
                                      full_pair_identity=deployment['request']['correction_input_identity']['pair_identity_sha256'])
        if not row.get('batches') and row['status']=='RUNNING':
            row['stage']='کگل اجرا را فعال اعلام کرده؛ مدرک پیشرفت شبیه‌سازی هنوز منتشر نشده است.'
        if row['status']=='RUNNING':
            state['current_scientific_stage']='آزمون تازهٔ اتصال گاو–اسب سه‌کلاسه فعال است؛ ۵۴۰ تصویر برای اتصال قبلی و اصلاح‌شده، با مدار ثابت.'
        elif row['status']=='QUEUED':
            state['current_scientific_stage']='آزمون اتصال تازه در صف کگل است؛ اجرای واقعی هنوز تأیید نشده است.'
        else:
            state['current_scientific_stage']='خروجی آزمون اتصال تازه در حال حفظ و بررسی مستقل است؛ نتیجهٔ فیت هنوز تأیید نشده است.'
    return state

def main():
    parser=argparse.ArgumentParser()
    for name in ('directory','baseline','cache','configuration','API-gate'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--port',type=int,default=8766);args=parser.parse_args()
    refresh(base.read(args.baseline),base.read(args.configuration),args.API_gate)
    args.cache.parent.mkdir(parents=True,exist_ok=True)
    state=base.PortalState(lambda:refresh(base.read(args.baseline),base.read(args.configuration),args.API_gate),20,args.cache)
    with ThreadingHTTPServer(('127.0.0.1',args.port),base.PortalHandler) as server:
        server.static_root=args.directory.resolve();server.portal_state=state
        print(f'Reviewed native portal http://127.0.0.1:{args.port}/?view=live',flush=True)
        state.start()
        try:server.serve_forever()
        finally:state.close()
if __name__=='__main__':main()
