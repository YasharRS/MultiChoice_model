"""Show the reviewed Cow/Dog result beside the unique live variance observer."""
import argparse,hashlib,importlib.util
from pathlib import Path
from http.server import ThreadingHTTPServer
PREVIOUS=Path(__file__).with_name('serve_reviewed_native_portal_06.py')
PREVIOUS_SHA256='ed3d72e58a57c720574f36c09d8a1449481806f23cce7ed87300049bd7afb37a'
assert hashlib.sha256(PREVIOUS.read_bytes()).hexdigest()==PREVIOUS_SHA256
spec=importlib.util.spec_from_file_location('_reviewed_portal06',PREVIOUS)
previous=importlib.util.module_from_spec(spec);spec.loader.exec_module(previous)
base=previous.previous
base.portal_http.ASSETS=set(base.portal_http.ASSETS)|{'k3_cowdog24p_review.html','k3_cowdog24p_r1_pooled.svg','k3_cowdog24p_r1_by_class.svg'}


def refresh(baseline,configuration,gate):
    state=previous.refresh(baseline,configuration,gate)
    for item in configuration.get('independently_reviewed_cowdog24p_R1_jobs',[]):
        report=base.checked(item['review']);bank=base.checked(report['verified_bank'])
        inventory=base.checked(bank['inventory']);deployment=base.checked(bank['deployment'])
        assert report['status']=='passed' and report['files_rehashed']==370
        assert report['images_per_arm']==540 and report['DATA_paths']==1080 and report['repeats']==[0]
        assert report['full_raw_auditor_replayed_per_role']
        assert report['independent_reference_array_comparison']['array_comparisons']==351
        assert inventory['session_status']=='COMPLETE' and inventory['backup_complete']
        assert inventory['ref']==item['ref']==deployment['job']['kernel_slug'] and inventory['version_number']==1
        for account in state['accounts']:
            for row in account.get('jobs',[]):
                if row['ref']!=item['ref']:continue
                assert row['status']=='COMPLETE'
                row['batches']=dict(done=54,total=54,percent=100.,source='independent_full_native_R1_review')
                row['stage']='بررسی کامل؛ هزینه۸٫۱٪ بدتر؛ اصلاح رد شد.'
                row['scientific_review']=dict(review=item['review'],accepted=False,
                    J_reduction_percent=report['reduction_J_percent'],actual_R1_only=True,
                    failed_guards=[name for name,value in report['comparisons']['paired_working_reference']['guard_deltas'].items() if value>1e-12],
                    figures='/k3_cowdog24p_review.html')
    for account in state['accounts']:
        for row in account.get('jobs',[]):
            if row.get('status')=='RUNNING':
                if row.get('phase')=='fresh_technical_gates':row['stage']='کنترل‌های فنی مدار؛ هزینهٔ رفتاری هنوز ثبت نشده'
                elif row.get('phase')=='native_measurement':
                    batches=row.get('batches') or {}
                    row['stage']=f"شبیه‌سازی تصاویر؛ {batches.get('done','?')}/{batches.get('total','?')} دسته"
            elif row.get('status')=='QUEUED':row['stage']='در صف کگل'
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
