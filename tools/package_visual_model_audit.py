"""Package requested private local weight/activity evidence; never uploads anything."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json,shutil,sys,time,zipfile
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.native_step_behavior_inputs import bind,bound
from tools.kaggle_parallel_vision import write_json


def run(report_path):
    cpu,tick=time.process_time(),time.monotonic();report_path=Path(report_path).resolve();out=report_path.parent
    archive=out/'vision_weights_potentials_spikes_20261103.zip'
    if archive.exists() or (out/'delivery.json').exists():raise FileExistsError('Preserve each delivered archive')
    report=json.loads(report_path.read_text(encoding='utf8'));v=json.loads((out/'verification.json').read_text(encoding='utf8'));catalog=bound(report['catalog'])
    display=json.loads((out/'connectivity_display_v2.json').read_text(encoding='utf8'))
    if v['status']!='verified' or v['report']!=bind(report_path) or display['verification']!=bind(out/'verification.json'):raise ValueError('Independent visual-data proof required')
    files={}
    def add(name,path):
        if name in files or Path(name).is_absolute() or '..' in Path(name).parts:raise ValueError('Unsafe or duplicate archive path')
        files[name]=bind(path)
    for name in ('catalog.json','report.json','verification.json','C_statistics.csv','current_Conv1_2_3_weights.npz',
                 'connectivity_display.json','connectivity_display_v2.json','weight_connectivity_summaries.npz'):
        add(name,out/name)
    for spec in catalog['entries']:
        if bind(spec['checkpoint']['path'])!=spec['checkpoint']:raise ValueError('Checkpoint changed before packaging')
        add('weights/'+spec['id']+'.net',spec['checkpoint']['path'])
        if spec['metadata']:add('metadata/'+spec['id']+'.json',spec['metadata']['path'])
    for ref in report['figures']+[display['figure']]:
        if bind(ref['path'])!=ref:raise ValueError('A reviewed figure changed')
        add('figures/'+Path(ref['path']).name,ref['path'])
    for record in report['activity']:
        if bind(record['raw']['path'])!=record['raw']:raise ValueError('Direct trace changed')
        add('activity/'+Path(record['raw']['path']).name,record['raw']['path'])
        name='inputs/'+record['model'].split('_')[0]+'_'+record['condition']+Path(record['input']['path']).suffix
        if name not in files:add(name,record['input']['path'])
    for name in ('plot_visual_model_audit.py','verify_visual_model_audit.py','plot_visual_weight_connectivity_v1.py','plot_visual_weight_connectivity.py','package_visual_model_audit.py'):
        add('source/'+name,ROOT/'tools'/name)
    text='''این بسته شامل وزن‌های کامل ۱۰ checkpoint و پتانسیل/اولین اسپایک Conv3 برای یک تصویر گاو تمیز و همان تصویر با نویز ۰٫۹۲ است.
آموزش یا برازش تازه انجام نشده است. فایل current_Conv1_2_3_weights.npz شش آرایهٔ دقیق Conv1–3 دو مدل اصلی فعلی را دارد؛ checkpoint کامل و metadata نیز در پوشه‌های weights و metadata هستند.
C برابر میانگین w(1-w) در کل لایه است. هر سه لایهٔ دو مدل فعلی زیر ۰٫۰۰۱ هستند؛ این شرط در توقف آموزش تکمیلی R-STDP استفاده نشده بود. checkpoint با اعتبارسنجی TRAIN انتخاب شده و توقف پس از پنج epoch بدون بهبود بوده است. همهٔ نسخه‌های آزمایشی، از جمله SG و Conv3 مرجع تاریخی چهارکلاسه، زیر این حد نیستند.
فعالیت‌ها صرفاً نمونهٔ توصیفی‌اند و برای انتخاب مدل استفاده نشده‌اند. تصویرِ نشان‌داده‌شده و تنظیمات دقیق هر مدل در catalog ثبت‌اند؛ مثال مرجع، تکرار تازهٔ سنجش دقت تاریخی نیست.
محور زمان ۳۰ بین ترتیبی است، نه میلی‌ثانیه. پتانسیل‌ها واحد داخلی مدل دارند، نه mV. counts تعداد رویداد اولین شلیک در هر کانال/بین هستند، نه Hz؛ پرچم تجمعی دوباره شمرده نشده است.
در شکل all_channel_weight_connectivity_v2.png جمع فضایی وزن‌های Conv2/3 فقط برای نمایش است و مقیاس رنگ log10(1+sum) است؛ وزن مدل یا ورودی آن نرمال نشده است. شکل actual_weight_kernels برش‌های شاخص ثابت را نشان می‌دهد و برخی برش‌ها واقعاً تقریباً صفرند.
verification.json محاسبهٔ مستقل C، هش ورودی، سازگاری خلاصه‌ها و برابری بایت‌های وزن‌های صادرشده را ثبت می‌کند؛ این بررسی، اجرای دوم تمام نورون‌ها یا تأیید برازش انسانی نیست.
'''
    (out/'README_FA.txt').write_text(text,encoding='utf8');add('README_FA.txt',out/'README_FA.txt')
    maximum=sum(Path(v['path']).stat().st_size for v in files.values())
    if shutil.disk_usage(ROOT.anchor).free<512*1024**2+maximum:raise OSError('Conservative archive plus remote-save reserve unavailable')
    manifest=dict(schema='private_local_visual_audit_delivery_v1',created_at=datetime.now(timezone.utc).isoformat(),files=files,
        source_report=bind(report_path),independent_verification=bind(out/'verification.json'),new_training=False,new_behavioral_fit=False,network_upload_performed=False)
    write_json(out/'delivery_manifest.json',manifest)
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=5,allowZip64=True) as z:
        for name,ref in files.items():z.write(ref['path'],name)
        z.write(out/'delivery_manifest.json','delivery_manifest.json')
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None:raise ValueError('Archive CRC failed')
        for name,ref in files.items():
            with z.open(name) as stream:
                digest=hashlib.file_digest(stream,'sha256').hexdigest()
            if digest!=ref['sha256']:raise ValueError('Archived payload bytes changed')
    value=dict(schema='verified_local_visual_delivery_receipt_v1',status='verified',archive=bind(archive),bytes=archive.stat().st_size,
        manifest=bind(out/'delivery_manifest.json'),payload_files=len(files),full_checkpoints=10,exact_current_convolution_arrays=6,
        new_training=False,new_behavioral_fit=False,network_upload_performed=False,source=bind(__file__),
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(out/'delivery.json',value);return value


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--report',type=Path,required=True);a=p.parse_args();r=run(a.report)
    print(json.dumps(dict(status=r['status'],bytes=r['bytes'],payload_files=r['payload_files'],full_checkpoints=10)))
