"""Validate and save the isolated unit-neuron experiment; no parent-state edits."""
from datetime import datetime,timezone
from hashlib import file_digest
from html.parser import HTMLParser
from pathlib import Path
import json
import shutil
import zipfile
from PIL import Image
import pdfplumber
from pypdf import PdfReader
from pypdf.generic import ContentStream

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];OUT=ROOT/'output'/HERE.name
SOURCE=ROOT/'saved_results/causal_psychometric_reselection_20261121_01';SAVE=ROOT/'saved_results'/HERE.name
def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def write(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def sha(path):
    with Path(path).open('rb') as f:return file_digest(f,'sha256').hexdigest()
def pin(path):
    path=Path(path).resolve();return dict(path=str(path),sha256=sha(path),bytes=path.stat().st_size)
class Links(HTMLParser):
    def __init__(self):super().__init__();self.links=[]
    def handle_starttag(self,tag,attrs):self.links.extend(v for k,v in attrs if (tag,k) in (('img','src'),('a','href')))


def main():
    assert not SAVE.exists(),'Preserve existing saved versions.'
    report=read(OUT/'report.json');qa=read(OUT/'numerical_QA.json');spec=read(OUT/'figure_manifest.json')
    assert report['all_neuron_coefficients_one'] and not report['continuous_neuron_weights_fitted'] and not report['image_loss_used']
    assert report['new_Wang_runs']==report['remote_submissions']==0 and not report['parent_files_or_jobs_modified']
    assert qa['status']=='passed' and qa['future_suffix_tests']==58
    assert report['evaluation_code']['sha256']==sha(HERE/'evaluate_unit.py') and qa['code']['sha256']==sha(HERE/'verify_unit.py')
    pdf=Path(spec['pdf']['path']);assert sha(pdf)==spec['pdf']['sha256'] and spec['figure_code']['sha256']==sha(HERE/'build_unit_figures.py')
    visual=read(HERE/'visual_inspection.json');assert visual['status']=='passed' and visual['all_pages_inspected'] and visual['pdf_sha256']==sha(pdf)
    reader=PdfReader(pdf);assert len(reader.pages)==2;pages=[]
    with pdfplumber.open(pdf) as document:
        for i,(page,figure) in enumerate(zip(reader.pages,spec['figures'])):
            width=float(page.mediabox.width)*25.4/72;height=float(page.mediabox.height)*25.4/72
            assert abs(width-figure['width_mm'])<.01 and abs(height-figure['height_mm'])<.01
            fonts=[]
            for value in page['/Resources']['/Font'].get_object().values():
                font=value.get_object();child=font.get('/DescendantFonts',[font])[0].get_object();desc=child['/FontDescriptor'].get_object()
                fonts.append(dict(name=str(font['/BaseFont']),embedded_truetype='/FontFile2' in desc))
            assert fonts and all('Arial' in f['name'] and f['embedded_truetype'] for f in fonts)
            sizes=sorted({float(args[1]) for args,op in ContentStream(page['/Contents'],reader).operations if op==b'Tf'})
            assert min(sizes)>=7 and {8.,9.,10.5}.issubset(sizes)
            objects=page['/Resources'].get('/XObject',{});objects=objects.get_object() if hasattr(objects,'get_object') else objects
            assert not [v for v in objects.values() if v.get_object().get('/Subtype')=='/Image']
            pg=document.pages[i]
            assert not [c for c in pg.chars if c['x0']<-.1 or c['x1']>pg.width+.1 or c['top']<-.1 or c['bottom']>pg.height+.1]
            svg=(OUT/(figure['name']+'.svg')).read_text(encoding='utf-8');assert '<text' in svg and '<image' not in svg
            with Image.open(OUT/(figure['name']+'.png')) as image:
                assert all(abs(x-500)<.1 for x in image.info['dpi'])
                assert abs(image.width/500*25.4-width)<.1 and abs(image.height/500*25.4-height)<.1
            pages.append(dict(page=i+1,size_mm=[width,height],fonts=fonts,text_sizes_pt=sizes,raster_images=0,clipped_characters=0,png_dpi=500))
    write(OUT/'figure_QA.json',dict(status='passed',pages=pages,visual_inspection=visual));spec['visual_inspection']='passed';write(OUT/'figure_manifest.json',spec)
    shutil.copy2(pdf,OUT/pdf.name)
    code=OUT/'code';code.mkdir(exist_ok=True)
    for path in HERE.glob('*.py'):shutil.copy2(path,code/path.name)
    shutil.copy2(HERE/'registration.json',OUT/'registration.json')
    if (HERE/'registration_v2.json').exists():shutil.copy2(HERE/'registration_v2.json',OUT/'registration_v2.json')
    source=OUT/'source_reference';source.mkdir(exist_ok=True)
    # Store only membership IDs and pooled behavioral targets for replay.
    # No existing learned neuron-weight array is needed in this unit model.
    import subprocess
    scientific=ROOT.parent/'Multi Alternative Decision-Making/work/vision_runtime/Scripts/python.exe'
    prepare=HERE/'prepare_replay_sources.py'
    assert prepare.is_file()
    subprocess.run([str(scientific),'-B','-X','utf8',str(prepare)],check=True,cwd=ROOT)
    (OUT/'README_FA.txt').write_text(
        'این نسخهٔ مستقل فقط انتخاب نورون با ضریب۱ و خطای سایکومتریک کلاس×نویز را بررسی می‌کند.\n'
        'هیچ وزن پیوسته، بایاس یا دمای Softmax آموزش ندیده؛ وزن همهٔ اعضا دقیقاً۱ است.\n'
        'گزارش: report_fa.html؛ اعداد: report.json و class_noise_comparison.csv؛ شناسه‌ها:3class/selected_neurons.csv و4class/selected_neurons.csv.\n'
        'همهٔ۵۴۰/۷۲۰ تصویر؛ ۳۵سلول کلاس×نویز با۳۶تصویر درهرسلول. هدف انسانی نسبت صحیح به کل پاسخ معتبرِ تجمیعی است.\n'
        'فقط عضویت نورون‌ها با افزودن/حذف/جابه‌جایی عوض شده؛ معیار تصویر، همبستگی تصویر وDT/RT درهدف نیستند.\n'
        '۳۰گام علّی حفظ شده؛ مشاهده۵۰..۵۵۰ms و انتشار۶۶٫۷..۵۶۶٫۷ms. گروه‌ها برای همهٔنویزها مشترک‌اند.\n'
        'یک ضریب مشترک ثابت فقط بعدSoftmax برای تبدیل واحد بهHz و حفظ میانگین دوز مرجع اعمال می‌شود؛ این ضریب با خطای انتخاب فیت نشده و سهم گزینه‌ها را تغییر نمی‌دهد.\n'
        'تولید نرخ: python candidate_packet/unit_causal_generator.py --capsule candidate_packet/3class/input_capsule.npz --indices 0 1 2 --out batch.npz\n'
        'بازاجرای یک شروع جست‌وجو: python code/replay_unit_search.py --task 3class --start 2 --out replay3\n'
        'فایل‌های موردنیازِ رویدادهای۹۰۰۰۰نورون، نامزدها، اعضای اولیه و هدف انسانی درsource_reference هستند.\n'
        'نرخ ازقبلHz است؛ Softmaxیا نرمال‌سازی کل تصویر دوباره اعمال نشود. برای استفادهٔ آتی درونگ، گیت باید تا۵۶۶٫۷ms باز باشد.\n'
        '۴۰۹۶ تکرار صرفاً نمونه‌گیری ازمنبع پواسونی است؛ ونگ دراین نسخه اجرا نشده است.\n'
        'گروه منتخب بهترین مورد یافت‌شده دراین جست‌وجوی چندشروعی است، نه اثبات بهینهٔسراسری. برازش روی همین تصاویر است.\n'
        'برایچهارکلاسه، نسخهٔدوم جست‌وجو تعویض دقیقِ نامزدهای فهرست‌کوتاه را هنگام کندشدن افزودن/حذف زودتر بررسی می‌کند. تابع هدف و ضرایب۱ تغییر نکرده‌اند؛ اصلاح پروتکل درregistration_v2.json ثبت شده است.\n'
        'هیچ فایل/اشاره‌گر/کارGPUگفت‌وگوی اصلی تغییر نکرده است. این خروجی صرفاً نسخهٔ مستقل برای مقایسه است.\n'
        'شکل‌ها: عرض۱۷۳٫۸mm، ارتفاع۱۰۰/۱۴۰mm، Arial؛ PDFبرداری بافونت تعبیه‌شده، SVGمتن ویرایش‌پذیر وPNG۵۰۰dpi.\n',encoding='utf-8')
    parser=Links();parser.feed((OUT/'report_fa.html').read_text(encoding='utf-8'));assert parser.links and all((OUT/p).is_file() for p in parser.links)
    members=[dict(path=p.relative_to(OUT).as_posix(),sha256=sha(p),bytes=p.stat().st_size) for p in sorted(OUT.rglob('*')) if p.is_file()]
    write(OUT/'delivery_manifest.json',dict(schema='isolated_causal_unit_neuron_delivery_v1',files=members))
    shutil.copytree(OUT,SAVE)
    for item in members:assert sha(SAVE/item['path'])==item['sha256']
    bundle=SAVE.with_suffix('.zip');assert not bundle.exists()
    with zipfile.ZipFile(bundle,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for path in sorted(SAVE.rglob('*')):
            if path.is_file():z.write(path,path.relative_to(SAVE))
    with zipfile.ZipFile(bundle) as z:assert z.testzip() is None
    receipt=dict(event='side_unit_neuron_causal_selection_saved',at_utc=datetime.now(timezone.utc).isoformat(),status='complete_verified',
        all_images=1260,all_neuron_coefficients_one=True,continuous_neuron_weights_fitted=False,
        new_Wang_runs=0,remote_submissions=0,parent_files_or_jobs_modified=False,
        report=pin(SAVE/'report.json'),archive=pin(bundle),readable=str(SAVE/'report_fa.html'),pdf=pin(pdf),packet=str(SAVE/'candidate_packet'),
        tasks={task:dict(images=t['images'],counts=t['selected_counts'],new_memberships=t['new_memberships'],
            unit_drop_MAE_pp=t['metrics']['unit_drop_no_reselection']['MAE_pp'],
            unit_reselected_MAE_pp=t['metrics']['unit_reselected']['MAE_pp'],
            unit_reselected_max_error_pp=t['metrics']['unit_reselected']['max_error_pp'],
            sampled_Poisson_MAE_pp=t['metrics']['unit_reselected_Poisson_mean']['MAE_pp']) for task,t in report['tasks'].items()})
    write(HERE/'completion_receipt.json',receipt);write(ROOT/'saved_results'/(HERE.name+'_receipt.json'),receipt)
    # Intentionally no writes to parent pointers, project logs, git or any job.
    print(json.dumps(dict(status='saved_verified',archive=str(bundle),archive_bytes=bundle.stat().st_size,Wang_runs=0,parent_changed=False)))


if __name__=='__main__':main()
