"""Save the already-running best search, with no new optimization starts.

The user requested the current result and no further strict optimization.
This continuation waits only for the existing worker, aggregates completed
checkpoints, materializes rates, and runs the prepared numerical input audit.
No new figures or Wang runs are made.
"""
import ctypes
from ctypes import wintypes
from pathlib import Path
from datetime import datetime,timezone
import json
import shutil
import subprocess
import sys

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];OUT=ROOT/'output'/HERE.name
def write(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def main():
    pid=int(sys.argv[1]);api=ctypes.WinDLL('kernel32',use_last_error=True)
    api.OpenProcess.argtypes=(wintypes.DWORD,wintypes.BOOL,wintypes.DWORD);api.OpenProcess.restype=wintypes.HANDLE
    api.WaitForSingleObject.argtypes=(wintypes.HANDLE,wintypes.DWORD);api.WaitForSingleObject.restype=wintypes.DWORD
    api.CloseHandle.argtypes=(wintypes.HANDLE,)
    handle=api.OpenProcess(0x00100000,False,pid)
    if handle:
        api.WaitForSingleObject(handle,0xffffffff);api.CloseHandle(handle)
    # No fitting can be entered by the aggregator because all six exact
    # checkpoints must already exist before it is invoked.
    assert all((OUT/'4class'/f'interleaved_start_{i}.json').is_file() for i in range(6))
    for script in ('run_interleaved_selection.py','evaluate_unit.py','verify_unit.py'):
        subprocess.run([sys.executable,'-B','-X','utf8',str(HERE/script)],cwd=ROOT,check=True)
    report=json.loads((OUT/'report.json').read_text(encoding='utf-8'))
    write(OUT/'completion_status.json',dict(status='complete_numeric_inputs_verified',at_utc=datetime.now(timezone.utc).isoformat(),
        further_optimization_starts=0,new_Wang_runs=0,parent_files_or_jobs_modified=False,
        tasks={task:dict(MAE_pp=t['metrics']['unit_reselected']['MAE_pp'],max_error_pp=t['metrics']['unit_reselected']['max_error_pp'],counts=t['selected_counts']) for task,t in report['tasks'].items()},
        figures='interim_comparison_01 is the earlier reviewed snapshot; final numeric inputs are inreport.json andcandidate_packet.'))
    code=OUT/'code';code.mkdir(exist_ok=True)
    for path in HERE.glob('*.py'):shutil.copy2(path,code/path.name)
    for name in ('registration.json','registration_v2.json'):shutil.copy2(HERE/name,OUT/name)
    subprocess.run([sys.executable,'-B','-X','utf8',str(HERE/'prepare_replay_sources.py')],cwd=ROOT,check=True)
    (OUT/'README_NUMERIC_FA.txt').write_text('نتایج عددی و جریان‌های ورودی نهایی بدون وزن درreport.json وcandidate_packet ذخیره شده‌اند.\nضریب همهٔ نورون‌ها۱، بایاس۰، دمایSoftmax۱؛ هدف فقط سایکومتریک کلاس×نویز روی۵۴۰/۷۲۰تصویر است.\nشکل‌هایinterim_comparison_01 مربوط به مرحلهٔ قبلی‌اند؛ برای نتیجهٔ نهایی از اعدادreport.json استفاده شود.\nهیچ شروع بهینه‌سازی جدید یا اجرای ونگ در مرحلهٔ ذخیره انجام نشده است.\n',encoding='utf-8')
    saved=ROOT/'saved_results'/(HERE.name+'_numeric_01')
    assert not saved.exists();shutil.copytree(OUT,saved)
    shutil.make_archive(str(saved),'zip',root_dir=saved)
    print(json.dumps(dict(status='saved_numeric_inputs',path=str(saved),new_optimization_starts=0)),flush=True)


if __name__=='__main__':
    try:main()
    except Exception as error:
        write(OUT/'completion_status.json',dict(status='needs_attention',error=repr(error),new_optimization_starts=0));raise
