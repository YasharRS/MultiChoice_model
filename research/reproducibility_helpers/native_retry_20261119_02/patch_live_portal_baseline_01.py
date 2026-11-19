"""Add new real jobs to the local UI baseline; no remote polling or model edits."""
import hashlib
import json
import os
from pathlib import Path

B=Path(r'C:\Users\YRS\Documents\ChatGPT\Multi alternative decision making project')
R=Path(r'C:\Users\YRS\Documents\ChatGPT\Multi Alternative Decision-Making\Multichoice_goal38_restart')
O=B/'output/filtered_wang_fit_20261118_01'
V=R/'research/reviews/native_retry_20261119_02'


def read(p):return json.loads(Path(p).read_bytes())


def pin(p):
    p=Path(p).resolve();raw=p.read_bytes()
    return dict(path=str(p),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))


def write(p,value):
    temporary=p.with_name(p.name+'.ui-pending')
    with temporary.open('w',encoding='utf8',newline='\n') as stream:
        json.dump(value,stream,indent=2,ensure_ascii=False);stream.write('\n')
    os.replace(temporary,p)


def main():
    baseline=O/'portal_baseline_variance_08.json'
    backup=V/'portal_baseline_before_new_rows.json';assert not backup.exists()
    backup.write_bytes(baseline.read_bytes())
    value=read(baseline)
    owner=next(a for a in value['accounts'] if any(x['ref'].startswith('yasharkhiabanian/') for x in a.get('jobs',[])))
    additions=[]
    for relative,total in [('K3_global_gain_R1_01/yasharkhiabanian/t11-globalgain-0ae1e35a2d17',54),
        ('W0_sensory_variance_fix_R1_01/yasharkhiabanian/w0-sensory-varfix-fe47294e7cb8',72)]:
        d=B/'work'/relative/'deployment.json';doc=read(d);watch=read(d.with_name('watch.json'));ref=doc['job']['kernel_slug']
        assert not any(x['ref']==ref for x in owner['jobs'])
        additions.append(dict(id=doc['job']['job'],ref=ref,version=1,status=watch['status'],
            checked_at=watch['checked_at'],source='Unique official exact-version backup observer',
            latest_only=False,url='https://www.kaggle.com/code/'+ref,phase='fresh_technical_gates',
            stage='کنترل‌های فنی؛ هزینهٔ رفتاری هنوز ثبت نشده',
            batches=dict(done=0,total=total,percent=0.,source='awaiting_exact_worker_measurement'),
            gpu=None,artifacts=dict(verified_files=0,available_files=0,backup_complete=False),
            logs=[],error='',cli=None))
    owner['jobs']=additions+owner['jobs'];write(baseline,value)
    portal=R/'research/FILTERED_NATIVE_PORTAL_FEEDBACK_20261119.json'
    doc=read(portal);doc.update(baseline=pin(baseline),new_jobs_require_both_baseline_and_configuration=True)
    write(portal,doc)
    for name in ('FILTERED_NATIVE_CONTINUATION_20261118.json','FILTERED_NATIVE_WANG_EXECUTION_20261118.json'):
        path=R/'research'/name;data=read(path);data['local_portal']=pin(portal);write(path,data)
    receipt=dict(schema='local_UI_baseline_new_job_rows_v1',source=pin(__file__),previous_baseline=pin(backup),
        baseline=pin(baseline),new_refs=[x['ref'] for x in additions],
        issue='The existing adapter refreshes existing baseline rows. Configuration-only additions were insufficient.',
        extra_API_calls=0,scientific_or_model_change=False,accepted=False)
    write(V/'portal_baseline_hot_reload.json',receipt)
    print(json.dumps(receipt))


if __name__=='__main__':main()
