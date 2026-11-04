"""Evidence-linked experiment-family tree; display only, with Goal still paused."""
import argparse
import csv
import hashlib
import html
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESEARCH = ROOT / "research"
WORK = ROOT.parent / "work"


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def evidence(p):
    p = Path(p).resolve()
    return {"path": str(p), "sha256": sha(p)}


def export(output):
    families = []

    def family(title, entries):
        cases = []
        for label, status, note, source in entries:
            cases.append(dict(label=label,status=status,note=note,evidence=evidence(RESEARCH/source)))
        families.append(dict(title=title,cases=cases))

    family("۱. مدل بینایی و قاعدهٔ آموزش", [
        ("وزن‌های آماده و پیش‌پردازش مرجع", "tested", "کنترل بینایی؛ دقت تشخیص تصویر به‌تنهایی برازش انسان نیست. کنترل تاریخی ۹۷٫۲۲٪ چهارکلاسه با بهترین مدل متصل فعلی یکی نیست.", "VISUAL_C_WEIGHTS_ACTIVITY_REVIEW_20261103_v29.json"),
        ("STDP / R-STDP و آموزش نویزی Conv3", "tested", "چند خانوادهٔ یادگیری بررسی شدند. وزن هر آزمایش و محدودهٔ آموزش جدا ثبت شده است؛ موفقیت یک خوانش به‌معنی موفقیت کل مدل نیست.", "experiment_register.json"),
        ("R-STDP کلاس‌محور چندبرنده، K=8", "tested", "SNN ثابت در هر دو بهترین فعلی از این شاخه است؛ Conv1/2 در این آموزش تغییر نکردند. برچسب تصویری پاداش/تنبیه را تعیین می‌کرد، نه انتخاب مصنوعی برنده را.", "BIOLOGICAL_MODEL_SCOPE_RESOLUTION_20261102.json"),
        ("تاریخچهٔ برنده‌ها، آستانه براساس ورودی، بودجهٔ سیناپسی", "tested", "نسخه‌های جدا با وزن‌های بررسی‌شده؛ شواهد کافی برای معرفی آن‌ها به‌عنوان بهترین برازش انسانی نداریم.", "experiment_register.json"),
        ("نرمال‌سازی سیناپسی", "excluded", "نسخه‌های ناموفق محفوظ و کنار گذاشته شدند؛ شکست اجرا/اعتبار را نتیجهٔ معتبر برازش تلقی نمی‌کنیم.", "experiment_register.json"),
        ("Surrogate gradients برای Conv3 سه‌کلاسه", "tested", "پایلوت جفت‌شده با STDP و مسیر واقعی ونگ بررسی شد؛ این کار به معنی انجام SG چهارکلاسه یا بازآموزی همهٔ لایه‌ها نیست.", "experiment_register.json"),
    ])
    family("۲. نمایش Conv3 و کنترل کیفیت شواهد", [
        ("جمع سراسری، حضور سراسری و جمع ناحیه‌ای ۳×۳", "tested", "۳۰ بین زمانی حفظ شد. نمایش ناحیه‌ای و RFF علّی در مسیرهای فعلی به کار می‌روند؛ فقط اولین رویداد شمرده می‌شود.", "GOAL_APPROACH_COVERAGE_20261102_v27.json"),
        ("پتانسیل‌ها، LogReg و SVM", "tested", "کنترل تفکیک‌پذیری بینایی؛ پتانسیل به‌عنوان اسپایک یا احتمال طبقه‌بند به‌عنوان ورودی ونگ استفاده نمی‌شود.", "EVIDENCE_CHOICE_REVIEW_20261102.json"),
        ("فعالیت صفر، نمایش‌های تکراری و پیشوندهای زمانی", "tested", "اطلاعات موجود پیش از تصمیم با کل اطلاعات ۳۰ بین جدا بررسی شد. ضعف یک خوانش به‌تنهایی فقدان اطلاعات SNN را ثابت نمی‌کند.", "WANG_EVIDENCE_DEFICITS_RESULT_20261103_v29.json"),
    ])
    family("۳. اتصال بینایی به ونگ", [
        ("انتخاب کانال کلاس‌گزین و تجمیع نرم", "tested", "مسیرهای ابتدایی با اتصال‌های نرم‌تر و خطی مقایسه شدند. وجود کانال فعال تضمین‌کنندهٔ شواهد مفید نیست.", "experiment_register.json"),
        ("Ridge، نگاشت زمانی و نمایش RFF علّی", "tested", "نگاشت کم‌پارامتر/منظم‌شده از اسپایک‌ها؛ RFF تبدیل ویژگی غیرخطی است و سر خروجی خطی دارد. شواهد خام غیرمنفی وارد ونگ می‌شود.", "HUMAN_GUIDED_BRIDGE_CPU_REVIEW_20261102.json"),
        ("اتصال با انتخاب‌های TRAIN انسانی: MSE و cross-entropy", "partial", "در سه‌کلاسه به خط فعلی کمک کرد؛ در چهارکلاسه شرط بهبود را پاس نکرد. نظارت انسانی صریح است و این آموزش عددی STDP نیست.", "HUMAN_GUIDED_BRIDGE_LIKELIHOOD_REVIEW_20261102.json"),
        ("سر آگاه از ونگ، on-policy و critic", "tested", "چند پیشنهاد مبتنی بر جانشین با مدار کامل سنجیده شدند؛ بهترشدن جانشین به‌تنهایی موفقیت مدار نیست.", "ONPOLICY_NATIVE_TRANSFER_REVIEW_20261102.json"),
        ("اصلاح residual رتبه‌یک و اندازهٔ گام", "negative", "کاهش بعضی خطاها با بدترشدن معیارهای دیگر همراه بود؛ هیچ‌کدام همهٔ نگهبان‌های انتخاب را پاس نکردند.", "NATIVE_STEP_RANK1_NATIVE_REVIEW_20261103_v29.json"),
        ("اختلاط مثبت کلاس‌ها پس از ReLU", "negative", "احتمال CPU بهتر شد، اما در پایلوت واقعی چهارکلاسه خطای توزیع انتخاب و بی‌تصمیمی بدتر شدند؛ بهترین عوض نشد.", "POST_RELU_CLASS_MIX_NATIVE_RESULT_20261103_v29.json"),
    ])
    family("۴. ورودی و پارامترهای خود ونگ", [
        ("gain، کنتراست و مدت ورودی", "partial", "شدت مطلق و تفاوت نسبی کلاس‌ها جدا آزمایش شدند. کاهش کنتراست در خط سه‌کلاسه کمک کرد؛ این نتیجه برای همهٔ مدل‌ها و شدت‌ها تعمیم ندارد.", "HUMAN_HEAD_CONTRAST_HUMAN_REVIEW_20261102.json"),
        ("جست‌وجوی واقعی نقاط اولیه و GP بیزی", "negative", "پیشنهادهای واقعی با مدار کامل اجرا شدند؛ در بلوک ثبت‌شده برندهٔ معتبر تازه‌ای نسبت به مرجع پیدا نشد. این نتیجه رد همهٔ پارامترهای ممکن نیست.", "WANG_BO_ADAPTIVE_REVIEW_20261103_v29.json"),
        ("w_plus، مهار، تقویت انتخابی و ثابت‌های زمانی", "tested", "آزمایش‌های ورودی/مدار با کنترل CPU–CUDA و حفظ ۲۰۰۰ نورون انجام شدند؛ بهترین نهایی جدید تأیید نشده است.", "WANG_TIME_SCALE_RESULT_20261103_v29.json"),
        ("پس‌زمینهٔ E/I با ضریب ۰٫۹۷۵ و ۱٫۰۲۵", "negative", "هر دو بانک کامل بررسی شد؛ همهٔ contextها مرجع را نگه داشتند و سود انتخاب‌شده صفر بود.", "BACKGROUND_DRIVE_REVIEW_20261102.json"),
        ("واریانس پس‌زمینه با میانگین ثابت", "negative", "افزایش اندازهٔ جهش‌ها نقطهٔ کار مدار را جابه‌جا کرد، کنترل پاسخ‌پذیری را شکست و بی‌تصمیمی را بیشتر کرد.", "WANG_BACKGROUND_VARIANCE_NATIVE_REVIEW_20261103_v29.json"),
        ("تغییر زمان NMDA / زمان غشا بدون جبران بار", "negative", "کنترل‌های ۲۰ Hz یا تطبیق انتخاب‌های انسان پاس نشدند. تغییر NMDA فقط تغییر زمان نیست؛ بار سیناپسی را هم تغییر می‌دهد.", "WANG_TIME_SCALE_RESULT_20261103_v29.json"),
        ("NMDA برابر ۷۵ ms با جبران مساحت رسانایی", "partial", "پایلوت سه‌کلاسه خطای مشترک را ۵٫۶۴٪ کم کرد؛ تأیید بزرگ‌تر خطای انتخاب را کمتر کرد ولی بایاس اسب را بدتر کرد، پس ارتقا نیافت.", "NMDA_FULL_TRAIN_RESULT_20261103_v29.json"),
        ("پیشنهاد GP/critic با بهبود محدود زمان", "partial", "در پایلوت چهارکلاسه بهبود چند میلی‌ثانیه‌ای زمان با انتخاب‌های عملاً ثابت ثبت شد؛ برازش کامل یا نتیجهٔ کنارگذاشته‌شده نیست.", "NATIVE_CRITIC_WANG_NATIVE_REVIEW_20261103_v29.json"),
    ])
    family("۵. خوانش تصمیم، زمان و اطمینان", [
        ("آستانهٔ ثابت پایین‌تر و bound کاهشی", "negative", "خوانش‌ها روی فعالیت‌های واقعی آزموده شدند؛ قواعد ثبت‌شده مشکل کلی انتخاب/پایداری را حل نکردند.", "COLLAPSING_READOUT_TRAIN_REVIEW_20261102.json"),
        ("gap برنده–نفر دوم، انتگرال gap و خوانش‌های زمانی", "tested", "خانواده‌های خوانش و گزارش جدا مقایسه شدند؛ مسیرهای دارای بی‌تصمیمی با پاسخ ساختگی پر نشدند.", "experiment_register.json"),
        ("نگاشت تجربی DT و RT", "partial", "زمان عصبی با نگاشت TRAIN به گزارش انسان تبدیل می‌شود. نزدیکی میانگین‌ها به‌معنی شناسایی زمان فیزیولوژیک غیرتصمیمی نیست.", "CURRENT_BEST_FIT_DISPLAY_20261103.json"),
        ("Histogram matching در برابر نگاشت پارامتری اطمینان", "tested", "کنترل کالیبراسیون است؛ تطبیق هیستوگرام به‌تنهایی رابطهٔ اطمینان با تصویر/خطا/زمان را ثابت نمی‌کند.", "MEAN_CONFIDENCE_TRANSFER_HUMAN_REVIEW_20261102.json"),
        ("اطمینان از gap همراه زمان عصبی", "partial", "نگاشت TRAIN در خط فعلی سه‌کلاسه به خطای میانگین اطمینان کمک کرد؛ انتخاب‌ها همچنان همهٔ معیارها را پاس نمی‌کنند.", "MEAN_CONFIDENCE_TRANSFER_HUMAN_REVIEW_20261102.json"),
        ("gap با تأخیر پس از تصمیم", "negative", "اطلاعات و ارتباط TRAIN در تأخیرهای ثبت‌شده بررسی شد؛ تأخیر ساده بهبود معتبر کلی ایجاد نکرد.", "POSTDECISION_DIAGNOSTIC_REVIEW_20261102.json"),
    ])
    family("۶. سهم واقعی ونگ و کنترل‌های ساده", [
        ("argmax و سهم شواهد بدون مدار", "tested", "خوانش کسری روی بعضی معیارهای TRAIN از مرجع ونگ بهتر بود؛ این احتمال CPU نه ورودی ونگ است، نه مدل زمانی کامل و نه اثبات بی‌فایدگی ونگ.", "WANG_ADDED_VALUE_REVIEW_20261103.json"),
        ("مسابقهٔ زمانی ساده با همان شواهد", "tested", "فعالیت/خروجی کنترل و برازش‌های موجود بررسی شد؛ کالیبراسیون‌های نامعتبر یا فاقد پوشش هم محفوظ ماندند. هنوز نتیجهٔ قطعی ارزش افزوده نداریم.", "SIMPLE_TEMPORAL_RACE_OBSERVER_REVIEW_20261103_v29.json"),
        ("خاموش‌کردن واقعی بازگشت با حفظ ۲۰۰۰ نورون", "partial", "کنترل‌های عصبی ON/OFF اجرا شدند. نتیجهٔ تحریک اسمی، جای مقایسهٔ منصفانهٔ تصاویر/رفتار با آزادی تنظیم برابر را نمی‌گیرد.", "TRUE_RECURRENCE_NOMINAL_RESULT_20261103_v29.json"),
    ])
    family("۷. پیشنهادهای مشروط؛ هنوز نتیجهٔ نهایی ندارند", [
        ("مقایسهٔ رفتاری منصفانهٔ ON/OFF و کنترل ساده", "pending", "اولویت اصلی پس از بازبینی: ورودی، بودجهٔ تنظیم، گزارش و دادهٔ یکسان؛ سپس قضاوت دربارهٔ سهم واقعی ونگ.", "EVIDENCE_RANKED_EXECUTION_REVIEW_20261104_v29.json"),
        ("چرخهٔ مشترک محدود اتصال و ونگ", "pending", "هر بار یکی ثابت بماند؛ بهبود با خطای واقعی مدار کامل سنجیده شود. طرح/پیشنهاد را نتیجهٔ موفق معرفی نمی‌کنیم.", "HUMAN_FIT_GOAL_20261103_v29.json"),
        ("بازآموزی بینایی / SG چهارکلاسه و لایه‌های پایین", "pending", "فقط اگر ممیزی TRAIN گلوگاه اطلاعات بینایی را نشان دهد؛ SG سه‌کلاسهٔ انجام‌شده با این دامنه یکی نیست.", "GOAL_APPROACH_COVERAGE_20261102_v27.json"),
        ("خروجی کامل ۱۵×۱۵، Conv1 پهن‌تر و مدار بزرگ‌تر", "pending", "بررسی ساختاری مشروط و عقب‌تر از اصلاحات ساده است؛ این‌ها اجراشده یا راه‌حل تضمین‌شده نیستند.", "GOAL_APPROACH_COVERAGE_20261102_v27.json"),
        ("قفل یک هویت نهایی و تأیید R10 هر دو مسئله", "pending", "همهٔ محرک‌ها و همهٔ معیارهای جدا لازم‌اند. R10 مرجع چهارکلاسه، شرط مدل نهایی واحد سه‌کلاسه را تأمین نمی‌کند.", "HUMAN_FIT_GOAL_20261103_v29.json"),
    ])
    registry_path = WORK/'pooled_human_fit_20261103_v29/incumbent_registry_01.json'
    registry = read(registry_path)
    run = WORK/'kaggle_parallel_vision/20261031t201300z-mix-native-search-20261103t202829z'
    review_path = run/'ownTRAIN_choice_review_01.json'
    review = read(review_path)
    if review['status'] != 'verified' or sha(review['producer']['path']) != review['producer']['sha256']:
        raise ValueError('Exact independent latest native review required')
    if any(c['eligible_for_matched_TRAIN_observer_calibration'] for c in review['cases']):
        raise ValueError('Do not mislabel newly qualified points')
    families[3]['cases'].append(dict(label='سه نقطهٔ جدید: گام اختلاط کلاس‌ها × کنتراست',status='negative',
        note='هر سه اجرا و مستقل بررسی شدند. JSD حدود ۰٫۱۵۱ / ۰٫۲۱۷ / ۰٫۱۱۹ در برابر مرجع ۰٫۰۷۱؛ بی‌تصمیمی حدود ۱۲٫۷ / ۲۶٫۸ / ۸٫۸٪. هیچ‌کدام واجد برازش جدید زمان/اطمینان نشدند؛ بهترین ثابت است.',evidence=evidence(review_path)))
    historic_path = RESEARCH/'experiment_register.json'
    historic = read(historic_path)
    future_path = RESEARCH/'GOAL_APPROACH_COVERAGE_20261102_v27.json'
    carryover = read(future_path)
    snapshot = dict(schema='evidence_linked_experiment_family_tree_v1',created_at=datetime.now(timezone.utc).isoformat(),
        goal_status='paused',scope='Scientific families; not every technical retry or every parameter tuple',
        new_fits=0,new_native_paths=0,goal_resumed=False,full_human_fit_accepted=False,
        shared_best_visual='Frozen Conv1/2 plus class-modulated multiwinner K8 R-STDP Conv3; regional3x3 first events and causal RFF',
        protected_best=evidence(registry_path),best=registry['selected'],families=families,
        historic_register=evidence(historic_path),historic_entries=[{k:e.get(k) for k in ('id','stage','method','status')} for e in historic['entries']],
        carried_register=evidence(future_path),carried_approaches=[{k:e.get(k) for k in ('id','status','activation_or_reuse_rule')} for e in carryover['legacy_cases']],
        overview=dict(html='experiment_tree_final.html',spec='experiment_tree_final.workflow.json',
            html_sha256=sha(output/'experiment_tree_final.html'),spec_sha256=sha(output/'experiment_tree_final.workflow.json')))
    (output/'experiment_catalogue.json').write_text(json.dumps(snapshot,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    labels={'tested':'آزموده / کنترل','partial':'بهبود یا شاهد محدود','negative':'رد معیارهای پذیرش','excluded':'نامعتبر / کنارگذاشته','pending':'مشروط / تکمیل‌نشده'}
    flat=[]
    text=['درخت خانواده‌های آزمایش SNN → Wang','وضعیت Goal: PAUSED؛ این تحویل مرور نتایج است، نه آغاز اجرای تازه.',
          'بهترین‌های فعلی: هر دو SNN از شاخه R-STDP چندبرنده K8 هستند.',
          'سه‌کلاسه: ۳×۳ → RFF علّی → اتصال TRAIN انسانی با fallback مرجع → کنتراست منتخب TRAIN → ونگ کامل → نگاشت گزارش.',
          'چهارکلاسه: ۳×۳ → RFF علّی → اتصال TRAIN بینایی → ونگ مرجع با R10 واقعی → نگاشت گزارش.',
          'هیچ مسئله همه معیارهای پذیرش را پاس نکرده؛ مدل سه‌کلاسه مجموعه‌ای از مدل‌های fold است.','']
    for f in families:
        text.append(f['title'])
        for i,c in enumerate(f['cases']):
            text.extend([('└── ' if i==len(f['cases'])-1 else '├── ')+c['label']+' ['+labels[c['status']]+']','    '+c['note']])
            flat.append(dict(family=f['title'],method=c['label'],status=labels[c['status']],interpretation=c['note'],evidence_path=c['evidence']['path'],evidence_sha256=c['evidence']['sha256']))
        text.append('')
    (output/'experiment_tree_detailed_FA.txt').write_text('\n'.join(text)+'\n',encoding='utf-8')
    with (output/'experiment_catalogue.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
    esc=html.escape
    sections=[]
    for f in families:
        leaves=[]
        for c in f['cases']:
            leaves.append(f'<article class="case {c["status"]}"><h3>{esc(c["label"])} <span>{esc(labels[c["status"]])}</span></h3><p>{esc(c["note"])}</p><details class="proof"><summary>شاهد ثبت‌شده</summary><code dir="ltr">{esc(c["evidence"]["path"])}<br>SHA256: {c["evidence"]["sha256"]}</code></details></article>')
        sections.append('<details class="branch" open><summary>'+esc(f['title'])+'</summary><div class="leaves">'+''.join(leaves)+'</div></details>')
    historic_rows=''.join('<tr>'+''.join('<td>'+esc(str(e.get(k) or ''))+'</td>' for k in ('id','stage','method','status'))+'</tr>' for e in snapshot['historic_entries'])
    carried_rows=''.join('<tr>'+''.join('<td>'+esc(str(e.get(k) or ''))+'</td>' for k in ('id','status','activation_or_reuse_rule'))+'</tr>' for e in snapshot['carried_approaches'])
    page='''<!doctype html><html lang="fa" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>درخت تفصیلی تجربه‌ها</title><style>
    *{box-sizing:border-box}body{margin:0;background:#f3f6fb;color:#203148;font:16px/1.85 Tahoma,"Segoe UI",Arial,sans-serif}main{max-width:1280px;margin:auto;padding:32px 24px 64px}h1{font-size:29px;line-height:1.5;margin:8px 0}h2{font-size:20px}p{margin:8px 0}.intro{color:#50627b}.links{display:flex;gap:12px;flex-wrap:wrap;margin:22px 0}a{color:#067c8b}.links a{background:white;border:1px solid #dbe3ee;border-radius:10px;padding:8px 16px;text-decoration:none}.bests{display:grid;grid-template-columns:1fr 1fr;gap:18px;margin:24px 0}.best{background:#f0ebff;border:1px solid #d3c4ff;border-right:6px solid #8051d2;border-radius:14px;padding:20px}.best h2{color:#6533ac;margin:0 0 12px}.chain{line-height:2.2}summary{cursor:pointer}.branch{border:1px solid #dce4f0;background:white;border-radius:14px;margin:18px 0;padding:16px 20px}.branch>summary{font-size:19px;font-weight:bold}.leaves{border-right:2px solid #dce4ed;margin:16px 8px 0 0;padding-right:22px}.case{position:relative;border:1px solid #e0e7ef;border-right:5px solid #3096a4;border-radius:10px;margin:14px 0;padding:14px 18px}.case:before{content:"";position:absolute;right:-28px;top:31px;width:23px;border-top:2px solid #dce4ed}h3{font-size:16px;margin:0}h3 span{display:inline-block;font-size:12px;font-weight:normal;border-radius:30px;background:#edf4fa;color:#53647c;padding:2px 10px;margin:3px 10px}.partial{border-right-color:#ce930e;background:#fffcf4}.negative{border-right-color:#d74762;background:#fff8fa}.pending{border-right-color:#8691a5;background:#f8f9fb}.excluded{border-right-color:#8691a5}.proof{font-size:12px;color:#677991;margin-top:8px}code{display:block;text-align:left;overflow-wrap:anywhere;font:11px/1.65 Consolas,monospace}.notice{background:#fff6e5;border:1px solid #e8d4aa;padding:16px 20px;border-radius:12px}table{width:100%;border-collapse:collapse;font-size:12px;direction:ltr;text-align:left}td,th{border:1px solid #dce4ee;padding:7px;overflow-wrap:anywhere}footer{color:#64738a;font-size:12px;margin-top:24px}@media(max-width:760px){.bests{grid-template-columns:1fr}main{padding:20px 12px}.branch{padding:12px}.leaves{padding-right:12px}.case:before{right:-18px;width:13px}.case{padding:12px}h1{font-size:24px}}
    </style><main><h1>چه حالت‌هایی آزموده شده و بهترین فیت کجاست؟</h1><p class="intro">مرور سوابق موجود در ۴ نوامبر ۲۰۲۶؛ خانواده‌های علمی با تکرارهای فنی ادغام‌شده. Goal همچنان متوقف است.</p><nav class="links"><a href="experiment_tree_final.html">نقشهٔ خلاصه و قابل بزرگ‌نمایی</a><a href="experiment_catalogue.csv">جدول شواهد CSV</a><a href="experiment_tree_detailed_FA.txt">درخت متنی</a></nav>
    <div class="notice">هیچ‌یک هنوز برازش کامل پذیرفته‌شده نیست. نزدیک‌شدن زمان و اطمینان نمی‌تواند خطای انتخاب، بایاس یا بی‌تصمیمی را پنهان کند. آمار انسان–مدل مربوط به اعتبارسنجی داخلی تطبیقی همان ۲۰ نفر است.</div>
    <section class="bests"><article class="best"><h2>★ بهترین فعلی سه‌کلاسه</h2><p class="chain">R-STDP چندبرنده K8 ← اسپایک ناحیه‌ای ۳×۳ و RFF علّی ← اتصال آموزش‌دیده با TRAIN انسانی و fallback مرجع ← کنتراست منتخب TRAIN ← ونگ کامل ← نگاشت تجربی زمان/اطمینان</p><p>دقت: مدل ۶۵٫۴٪ / انسان ۵۸٫۰٪. خطای میانگین DT حدود ۵۹ ms، RT حدود ۸۸ ms و اطمینان ۷٫۷ واحد.</p><p>مجموعه‌ای از مدل‌های fold با یک تکرار عصبی در این مقایسه؛ هویت نهایی واحد R10 نیست. بایاس اسب باقی است.</p></article><article class="best"><h2>★ بهترین فعلی چهارکلاسه</h2><p class="chain">R-STDP چندبرنده K8 ← اسپایک ناحیه‌ای ۳×۳ و RFF علّی ← اتصال TRAIN بینایی ثابت ← ونگ مرجع با ۱۰ تکرار واقعی ← نگاشت تجربی زمان/اطمینان</p><p>دقت: مدل ۹۱٫۸٪ / انسان ۸۳٫۷٪. خطای میانگین DT حدود ۸۰ ms، RT حدود ۱۰۶ ms و اطمینان ۷٫۴ واحد.</p><p>این مرجع متصل فعلی با کنترل تاریخی تمیز ۹۷٫۲۲٪ یکی نیست؛ تطبیق انتخاب‌ها زیر نویز هنوز ناکافی است.</p></article></section>
    '''+''.join(sections)+'''<details class="branch"><summary>ضمیمه: ۵۴ ردیف رجیستر تاریخی؛ عناوین اصلی بدون تغییر</summary><p>این رجیستر قدیمی‌تر است؛ وضعیت آن مجوز ادامهٔ اجرا نیست. شکست‌های فنی و آماده‌سازی با نتیجهٔ علمی یکسان نیستند.</p><table><tr><th>ID</th><th>Stage</th><th>Method</th><th>Recorded status</th></tr>'''+historic_rows+'''</table></details><details class="branch"><summary>ضمیمه: ۲۱ رویکرد منتقل‌شده از Goal قبلی</summary><p>فهرست حمل‌شده، اجراشدن تمام موارد را نشان نمی‌دهد. به‌روزرسانی‌های بعدی در شاخه‌های بالاتر آمده‌اند.</p><table><tr><th>ID</th><th>Earlier status</th><th>Activation rule</th></tr>'''+carried_rows+'''</table></details><footer>خروجی نمایشی با ارجاع و هش منابع؛ برازش تازه، اجرای عصبی تازه یا تغییر معیار پذیرش: صفر.</footer></main></html>'''
    (output/'experiment_catalogue.html').write_text(page,encoding='utf-8')
    snapshot_path=RESEARCH/'EXPERIMENT_TREE_SNAPSHOT_20261104.json'
    if snapshot_path.exists():raise FileExistsError('Preserve previous snapshot')
    snapshot_path.write_text(json.dumps(snapshot,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return dict(families=len(families),approaches=len(flat),historic_entries=len(historic['entries']),new_fits=0)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();print(json.dumps(export(args.output.resolve()),ensure_ascii=False))
