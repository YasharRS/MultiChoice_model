"""Display actual local dispatch status without making remote calls."""
import json,os
from pathlib import Path
from datetime import datetime,timezone
B=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
O=B/'output/filtered_wang_fit_20261118_01'
path=O/'portal_baseline_timing_migration_06.json'
doc=json.loads(path.read_bytes())
old=path.with_name('portal_baseline_before_YPK_dispatch_01.json')
with old.open('xb') as f:f.write(path.read_bytes())
stage='بستهٔ حساب yasharkhiabanian آماده و بررسی شده؛ فرایند ارسال فعال و منتظر پایان محدودیت API کگل است. اجرای قبلی لغو نشده؛ اجرای هم‌بذر تکرار آماری تازه نیست.'
doc['local'][0].update(status='pending',stage=stage,measured_at=datetime.now(timezone.utc).isoformat())
doc['current_scientific_stage']='سه‌کلاسه: ارسال یک نسخهٔ همسان روی yasharkhiabanian طبق دستور تازهٔ کاربر؛ بررسی زندهٔ ارسال هنوز تأیید GPU ندارد. چهارکلاسه: نتیجهٔ تازه بهبود هزینه نداشت؛ هیچ مسئله پذیرفته نشده است.'
def update(value):
    if isinstance(value,dict):
        if value.get('ref')=='arminarabi/t11-half-time-3506f7696cec':
            value['stage']='آخرین وضعیت تأییدشده صف؛ لغو نشده. نسخهٔ حساب جایگزین طبق دستور کاربر در مسیر ارسال است.'
        for item in value.values():update(item)
    elif isinstance(value,list):
        for item in value:update(item)
update(doc)
tmp=path.with_name(path.name+'.YPK.pending')
tmp.write_text(json.dumps(doc,indent=2,ensure_ascii=False)+'\n',encoding='utf8');os.replace(tmp,path)
print('Portal reflects the actual requested-account dispatch; zero remote calls.')
