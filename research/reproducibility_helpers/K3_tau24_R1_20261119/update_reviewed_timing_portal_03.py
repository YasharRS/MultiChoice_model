"""Publish reviewed terminal facts to the existing local portal, no API."""
import hashlib,json,os
from pathlib import Path
from datetime import datetime,timezone
B=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
O=B/'output/filtered_wang_fit_20261118_01';I=B/'output/filtered_wang_fit_20261118_01_independent'
def pin(p):
    p=Path(p).resolve();d=p.read_bytes();return dict(path=str(p),sha256=hashlib.sha256(d).hexdigest(),bytes=len(d))
def main():
    old=I/'serve_reviewed_native_portal_02.py';source=old.read_text(encoding='utf8')
    marker='    return state\n';assert source.count(marker)==1
    addition='''    for spec in configuration.get('independently_reviewed_timing_R1_jobs',[]):
        report=checked(spec['review']);bank=checked(report['verified_bank']);inventory=checked(bank['inventory']);deployment=checked(bank['deployment'])
        assert report['status']=='passed' and report['files_rehashed']==358 and report['DATA_paths']==1080
        assert report['full_raw_auditor_replayed_per_role'] and report['independent_reference_array_comparison']['array_comparisons']==351
        assert inventory['session_status']=='COMPLETE' and inventory['backup_complete'] and inventory['ref']==spec['ref']==deployment['job']['kernel_slug']
        failed=[key for key,value in report['comparisons']['paired_working_reference']['guard_deltas'].items() if value>1e-12]
        for account in state['accounts']:
            for row in account.get('jobs',[]):
                if row['ref']==spec['ref']:
                    assert row['status']=='COMPLETE'
                    row['batches']=dict(done=54,total=54,percent=100.,source='independent_full_native_R1_review')
                    row['stage']='بررسی مستقل: هزینه۷٫۹٪ کمتر؛ بایاس، تساوی و بی‌تصمیمی بدتر. ارتقا نیافت.'
                    row['scientific_review']=dict(source=spec['review'],accepted=False,J_reduction_percent=report['reduction_J_percent'],failed_guards=failed,actual_R1_only=True)
'''
    new=I/'serve_reviewed_native_portal_03.py'
    with new.open('x',encoding='utf8',newline='\n') as f:f.write(source.replace(marker,addition+marker,1))
    compile(new.read_text(encoding='utf8'),str(new),'exec')
    configpath=O/'local_observer_portal_configuration_07.json';config=json.loads(configpath.read_bytes())
    config['independently_reviewed_timing_R1_jobs']=[dict(ref='arminarabi/t11-half-time-3506f7696cec',review=pin(O/'K3_half_tau24_independent_review_02/report.json'))]
    baselinepath=O/'portal_baseline_timing_migration_06.json';baseline=json.loads(baselinepath.read_bytes())
    baseline['current_scientific_stage']='Goal فعال است. سه‌کلاسه: آزمون۲۰/۲۴ms کامل و مستقل بررسی شد؛ هزینه۷٫۹٪ کمتر ولی چند کنترل بدتر. چهارکلاسه: آخرین GP بهبود نداد. هیچ مسئله پذیرفته نشده است.'
    baseline['local'][0].update(status='complete',stage='۵۴ دسته و۱۰۸۰مسیر واقعی بررسی شد؛ خطای دقت۱۰٫۶۶→۹٫۸۲pp، بایاس۳٫۳۹→۵٫۰۵pp. نامزد رد شد؛ اصلاح مشترک قدرت ورودی بعدی است.',measured_at=datetime.now(timezone.utc).isoformat())
    for path,doc in ((configpath,config),(baselinepath,baseline)):
        with path.with_name(path.stem+'_before_timing_review_03.json').open('xb') as f:f.write(path.read_bytes())
        temporary=path.with_name(path.name+'.timing03.pending');temporary.write_text(json.dumps(doc,indent=2,ensure_ascii=False)+'\n',encoding='utf8');os.replace(temporary,path)
    print(json.dumps(dict(source=pin(new),config=pin(configpath),baseline=pin(baselinepath),remote_calls=0)))
if __name__=='__main__':main()
