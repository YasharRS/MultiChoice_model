"""Assemble the frozen-R10 candidate review; never writes to the manuscript."""
from common import *
import html, io, shutil, zipfile, csv
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph, Table, TableStyle
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from pypdf import PdfReader, PdfWriter, Transformation

B=read(OUT/'data/behavior_analysis.json')
N=read(OUT/'data/neural_results.json')
I=read(OUT/'data/image_agreement_results.json')
S=read(OUT/'data/statistics_summary.json')
PLAN=read(W/'analysis_plan.json')
for file,key in [('manuscript.pdf','frozen_manuscript_sha256'),('main.tex','frozen_main_sha256'),('appendix.tex','frozen_appendix_sha256')]:
    assert sha(P/file)==PLAN[key], f'Manuscript changed: {file}'

FIGS=[
 dict(name='neural_decision_space',en='Decision trajectories',fa='فضای تصمیم و مسیرهای واقعی مدل',place='main',
  why='برای توضیح مکانیزم مناسب است؛ بهتر است چند مسیر خوانا همراه با پنل حاشیهٔ رقابت در یک شکل اصلی بیاید.',
  finding='مسیرهای پاسخ درست، خطا و بی‌پاسخی از فعالیت واقعی جمعیت‌های عصبی استخراج شدند. این‌ها مثال‌های قاعده‌مند هستند؛ استنباط آماری از خود مثال‌ها انجام نمی‌شود.',
  caption='Native population decision trajectories for deterministically selected correct, error and unresolved examples at 68% and 92% replacement. Rates use a common trailing 50-ms visualization window. Each trajectory stops at its registered commitment, or at the original task deadline if unresolved. Three-category activity is shown in the complete triangular simplex; four-category activity is an orthographic 2D projection of a regular 3D tetrahedron and loses one composition dimension. Open circles mark first nonzero activity, filled dots mark registered commitment, and crosses mark the unresolved deadline. Colours indicate true category. Zero-total activity is undefined and omitted. Projection crossings do not establish equal full states; no energy landscape or attractor basin is inferred.'),
 dict(name='neural_competition_summary',en='Population competition across corruption',fa='رقابت جمعیت‌ها در سطوح تخریب',place='main',
  why='پنل حاشیهٔ درست–رقیب، همراه با مسیرهای تصمیم، یک نتیجهٔ مکانیزمی روشن می‌سازد. باقی پنل‌ها می‌توانند به پیوست بروند.',
  finding='با افزایش تخریب، فاصلهٔ فعالیت دستهٔ درست از قوی‌ترین رقیب، فعالیت کل و غلبهٔ نسبی کاهش می‌یابند.',
  caption='R10 population summaries across replacement levels. Rates and endpoint shares use a common trailing 50-ms window. Left: time-averaged correct-category minus strongest-rival rate; centre: summed selective-pool activity. These two diagnostics use 66.7–566.7 ms for every path, including postcommit activity, and therefore are offline circuit summaries rather than predecision causal measures. Right: maximum activity share at each native commitment, or at the original deadline for unresolved paths. All paths are retained and bars are SEM over the ten actual repeats. Absolute rate magnitudes are not a controlled comparison between tasks with different selected pools/readers.'),
 dict(name='confidence_signatures',en='Confidence signatures',fa='امضاهای رفتاری اطمینان',place='main',
  why='از بهترین افزوده‌ها برای متن اصلی است؛ رابطهٔ اطمینان با صحت پاسخ را مستقیماً آزمایش می‌کند.',
  finding='اطمینان مدل اطلاعاتی دربارهٔ صحت پاسخ دارد؛ در چهارکلاسه دقت در بالاترین پنجک اطمینان مدل افت می‌کند، پس بازتولید کامل اطمینان انسانی تأیید نمی‌شود.',
  caption='Three confidence signatures in humans and the locked R10 model. Columns show confidence by replacement and correctness, accuracy by within-unit confidence quintile, and psychometric performance above versus at/below each unit\'s median confidence. Primary frozen C1 support and the registered fixed-50-ms model confidence are used. Quintiles are rank based, with tied ranks kept together. High/low median splits are exploratory diagnostic cuts and do not replace the earlier gallery/group cutoffs. Curves are means and bars are SEM over 20 participants or ten actual native repeats. Confidence is a rating, so no probability-calibration identity line, Brier score or calibration error is asserted.'),
 dict(name='confidence_discrimination_availability',en='Confidence discrimination and availability',fa='تفکیک پاسخ درست و غلط با اطمینان',place='main',
  why='یک پنل AUROC2 برای تکمیل شکل اطمینان در متن اصلی مناسب است؛ ROC کامل و پنل پوشش در پیوست بمانند.',
  finding='AUROC2 در هر دو تکلیف بالاتر از شانس است، اما فاصلهٔ انسان و مدل در چهارکلاسه بزرگ‌تر است.',
  caption='Type-2 ROC curves, AUROC2 and confidence availability. Curves average 20 participants or ten model repeats equally at all observed false-positive rates, retaining both ends of vertical steps. Ties receive half credit. Each area equals the mean overall AUROC2. Within-cell estimates average cells with both outcomes. Intervals use 4,000 unit-bootstrap draws conditional on stimuli, fits and masks. Availability shows the percentage of retained human trials meeting C1, all model paths with defined confidence, and C1 model paths with defined confidence. Error bars in C and F show SEM.'),
 dict(name='image_agreement_LOPO',en='Image agreement against a human reference',fa='توافق تصویرمحور با مرجع انسانی LOPO',place='appendix',
  why='برای پیوست و یک جمله در بحث ضروری است؛ ادعای توضیح تفاوت‌های تصویرمحور را واقع‌بینانه می‌کند.',
  finding='توافق تصویرمحور مدل از مرجع انسان–انسان پایین‌تر است؛ پس فیت میانگین‌ها با توافق کامل روی تک‌تصویرها برابر نیست.',
  caption='Per-person image-wise Spearman agreement with the R10 model mean versus a leave-one-person-out human reference. Each target participant is excluded from the reference formed by the other 19. Endpoints use separately fixed image supports complete for all 20 people and defined for the model. Accuracy retains unresolved model outcomes as incorrect; departure time and confidence use eligible observations. Within-cell analysis subtracts category-by-replacement means before ranking. Dots represent participants; bars are conditional 95% crossed participant/source-object bootstrap intervals (2,000 draws), preserving views and noise variants and excluding every copy of the target identity. Model image means, fitted selection and masks remain fixed, so these intervals omit native-repeat and model-selection uncertainty. This is the fitted cohort, not independent validation.'),
 dict(name='similarity_input_errors',en='Temporal input similarity and errors',fa='شباهت ورودی زمانی و الگوی خطا',place='appendix',
  why='افزوده‌ای قوی برای پیوست است و می‌تواند یک پنل فشرده در متن اصلی داشته باشد؛ رابطه توصیفی است.',
  finding='پس از حذف میانگین دستهٔ درست × رقیب × تخریب، شواهد نسبی ورودی رقیب با احتمال انتخاب آن همبسته است.',
  caption='Category-prototype temporal input cosine similarity, model response matrices including unresolved outcomes (U), and image-rival input/error associations. Each scatter point is an image-rival pair. The input predictor is time-integrated rival-minus-true normalized input share, and the outcome is rival-choice frequency over all ten native repeats. Both are centred within true-category-by-rival-by-replacement cells. The black line links means of five equal-count bins ordered by residual input share. Correlation intervals resample source objects with all views, noise variants and rival rows together and re-estimate cell means inside each resample. Prototype matrices are descriptive. Human-informed input/selection and the fixed fitted corpus preclude a causal or independent-validation interpretation.'),
 dict(name='timing_distribution',en='Trial-time distributions',fa='توزیع زمان و دقت شرطی',place='appendix',
  why='پیوست مهم و یک اشاره در بحث؛ محدودیت پراکندگی زمان، به‌ویژه در سه‌کلاسه، باید در تفسیر لحاظ شود.',
  finding='مدل توزیع زمانی بسیار فشرده‌تری از انسان دارد؛ این تحلیل مکمل فیت کرونومتریک میانگین‌هاست.',
  caption='Departure-time quantiles for correct and error trials, and conditional accuracy over within-unit/category/replacement departure-time rank quintiles. D is movement-departure time, not final-click reaction time. Model time includes the frozen task offset; unresolved paths have no D and are separately counted, never imputed. Curves are unit means and bars are SEM. There are 20 participants and ten actual model repeats except the first three-category model conditional-accuracy bin, which has nine defined repeats because rank ties leave one bin empty. All defined cells are equally averaged in conditional-accuracy curves; these describe associations and are not a manipulation of human speed–accuracy tradeoff.'),
 dict(name='confidence_mask_sensitivity',en='Confidence eligibility audit',fa='پوشش اطمینان به تفکیک درست و غلط',place='appendix',
  why='برای شفافیت غربال اطمینان در پیوست مناسب است؛ به‌خصوص در تخریب بالا، دامنهٔ شواهد را مشخص می‌کند.',
  finding='پوشش اطمینان با افزایش تخریب کم می‌شود و برای خطاها و پاسخ‌های درست یکسان نیست.',
  caption='Confidence availability by replacement and final correctness. Human curves show primary-C1 eligibility among DT3-retained reports; model curves show raw confidence defined among all registered native paths. The denominators intentionally differ for this diagnostic audit. Means and SEM are over 20 participants or ten actual repeats. Primary masks are unchanged. Pre-C1 human sensitivity refers only to the DT3-retained support, not the complete raw acquisition.'),
 dict(name='readout_sensitivity',en='Frozen-activity readout sensitivity',fa='حساسیت آستانه و فاصلهٔ خوانش',place='appendix',
  why='برای پیوست مناسب است؛ نتیجهٔ چهارکلاسه جالب است ولی الگوی مبادلهٔ سرعت–دقت در هر دو تکلیف یکسان نیست.',
  finding='بالابردن آستانه در چهارکلاسه دقت و زمان را افزایش و پوشش پاسخ را کاهش می‌دهد؛ در سه‌کلاسه تغییر آستانه در این بازه اثری ندارد.',
  caption='Offline re-decoding of the same frozen population activity while multiplying either the native threshold or gap by 0.5, 0.75, 1, 1.25, 1.5 or 2. The other readout parameter and every circuit/input parameter remain fixed. Bars are SEM across the same ten actual native repeats. Accuracy includes unresolved paths as incorrect; mean departure time uses unique decisions only, so the coverage panel must be read alongside it. Baseline decoding exactly reproduces registered choices, crossings and confidence support/values. This is readout sensitivity, not a refit, new neural simulation, independent validation or a human speed–accuracy manipulation.'),
 dict(name='readout_speed_accuracy',en='Alternative speed–accuracy view',fa='نمای جایگزین سرعت–دقت خوانش',place='reserve',
  why='نسخهٔ جایگزین همان تحلیل حساسیت است؛ هر دو شکل را کامل در مقاله تکرار نکنیم.',
  finding='اثر آستانهٔ چهارکلاسه در صفحهٔ زمان–دقت دیده می‌شود؛ پوشش پاسخ هم‌زمان تغییر می‌کند.',
  caption='Alternative speed–accuracy display of the same offline readout sweep. The native reader is marked with an open circle. Error bars are SEM over the same ten repeats; times exclude unresolved paths whereas accuracy counts them as incorrect. Read alongside the full sensitivity/coverage figure. This view is retained for review as an alternative and should not duplicate the complete readout figure in the manuscript.'),
 dict(name='stats_adjusted_noise_effects',en='Exploratory human mixed-model effects',fa='اثرهای آماری تعدیل‌شده در انسان',place='appendix',
  why='آمار اصلی در جدول و متن گزارش شود؛ این نمودار در پیوست اکتشافی مناسب‌تر است.',
  finding='تخریب بیشتر با دقت و اطمینان کمتر و زمان بیشتر همراه است؛ آزمون‌های جفتی انسانی هم جهت این اثرها را تأیید می‌کنند.',
  caption='Adjusted human effects of 92% versus 68% replacement. Accuracy uses a logistic mixed model fitted by mean-field variational Bayes; the display is a conditional odds ratio from an equal-weight category-mean log-odds contrast with an approximate 95% posterior credible interval. Departure time and confidence use Gaussian REML mixed models, on log D and the original confidence scale, with asymptotic 95% Wald confidence intervals. Random terms are independent participant intercept and linear-noise slope, source-view intercept, and source-object intercept. Fixed effects include category-by-replacement and, for D/C, correctness-by-replacement. Time contrasts are percentage changes in geometric time. D/C contrasts standardize correctness to its common observed fraction. Residual heavy tails in log time and skew in four-category confidence limit confirmatory inference; these estimates are exploratory and complement participant-level tests. All models retain the frozen masks; no equivalence claim follows from an inconclusive interaction.')
]

allmeta={}
for obj in [B,N,S,I]:
    vals=obj['figures']; vals=[dict(name=k,**{a:b for a,b in v.items()if a!='name'})for k,v in vals.items()] if isinstance(vals,dict) else vals
    for q in vals: allmeta[q['name']]=q
assert set(x['name'] for x in FIGS)==set(allmeta), (set(allmeta),len(FIGS))
for q in FIGS:
    q['width_mm']=allmeta[q['name']]['width_mm'];q['height_mm']=allmeta[q['name']]['height_mm']

def table_csv(name,rows):
    with (OUT/'data'/name).open('w',encoding='utf-8-sig',newline='')as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)

table_csv('inclusion_recommendations.csv',[{k:q[k]for k in ['name','en','place','why','width_mm','height_mm']}for q in FIGS])
auc_rows=[];width_rows=[];anova=[]
for task,t in B['tasks'].items():
    for who in ['human','model']:
        for kind in ['AUROC2_overall','AUROC2_condition_balanced','AUROC2_before_C1']:
            v=t[who][kind];auc_rows.append(dict(task=task,population=who,analysis=kind,mean=v['mean'],lower95=v['CI95'][0],upper95=v['CI95'][1],n=v['n']))
        for correctness in ['correct','error']:
            v=t[who]['D_p90_minus_p10_'+correctness]
            width_rows.append(dict(task=task,population=who,outcome=correctness,width_ms=v['mean'],lower95=v['CI95'][0],upper95=v['CI95'][1],n=v['n']))
for task,t in S['tasks'].items():
    for endpoint,m in t['secondary_RM_ANOVA'].items():
        for row in m['results']:anova.append(dict(task=task,endpoint=endpoint,**row))
table_csv('confidence_AUROC2_summary.csv',auc_rows)
table_csv('timing_width_summary.csv',width_rows)
table_csv('secondary_RMANOVA.csv',anova)

f=lambda x,d=3:f'{x:.{d}f}'
ci=lambda v,d=3:f'{f(v["mean"],d)} [{f(v["CI95"][0],d)}, {f(v["CI95"][1],d)}]'
findings=[]
for task in ['3class','4class']:
    k=int(task[0]);t=B['tasks'][task];n=N['tasks'][task]
    findings.append(f'{k} categories: overall AUROC2 human {ci(t["human"]["AUROC2_overall"])}; model {ci(t["model"]["AUROC2_overall"])}. Equal means over defined category-by-replacement cells (undefined cells omitted): {f(t["human"]["AUROC2_condition_balanced"]["mean"])} / {f(t["model"]["AUROC2_condition_balanced"]["mean"])}.')
    findings.append(f'{k} categories: mean correct-trial D p90-p10 width = {t["human"]["D_p90_minus_p10_correct"]["mean"]:.1f} ms (human), {t["model"]["D_p90_minus_p10_correct"]["mean"]:.1f} ms (model). Unresolved native paths {t["model_timeouts"]["unresolved"]}/{t["model_timeouts"]["total"]}.')
    im=I['tasks'][task]['Confidence']['estimates']['marginal']
    findings.append(f'{k} categories: image confidence agreement model-person {im["mean_model_person"]:.3f}, LOPO human-person {im["mean_human_LOPO"]:.3f}; {I["tasks"][task]["Confidence"]["n_images"]} common images.')
    sim=n['similarity'];findings.append(f'{k} categories: within-cell input/error Spearman {sim["within_true_rival_noise_residual_Spearman"]:.3f}, source-object bootstrap95%CI [{sim["CI95_source_object_bootstrap"][0]:.3f}, {sim["CI95_source_object_bootstrap"][1]:.3f}].')
    margin=n['margin_noise_contrast'];findings.append(f'{k} categories: the 92-minus-68% replacement difference in the offline, fixed-window true-minus-rival activity margin was {margin["estimate"]:.2f} Hz, source-object bootstrap95%CI [{margin["CI95"][0]:.2f}, {margin["CI95"][1]:.2f}]. This summary includes postcommit activity; magnitudes are task-specific.')
    ends=[x for x in n['readout_sweep']if x['family']=='threshold' and x['multiplier']in [.5,2]]
    ends=sorted(ends,key=lambda x:x['multiplier'])
    lo,hi=[x['means']for x in ends]
    findings.append(f'{k} categories: threshold multiplier 0.5 to2 on frozen activity gave accuracy {lo[0]:.2f} to{hi[0]:.2f}%, mean unique-decision D {lo[1]:.1f} to{hi[1]:.1f} ms, and unique-decision coverage {lo[3]:.2f} to{hi[3]:.2f}%. The three-category threshold sweep is exactly flat in this range; increasing its gap reduces coverage and all-path accuracy. This conditional readout diagnostic does not demonstrate a universal or human speed-accuracy tradeoff.')

# Editable English captions and results text are kept outside the current manuscript.
caption_text='Candidate extensions — frozen final R10, 27 November 2026\n\n'+'\n\n'.join(q['en']+'\nPlacement: '+q['place']+'\n'+q['caption']for q in FIGS)
(OUT/'CAPTIONS-EN.txt').write_text(caption_text+'\n',encoding='utf-8')
results_text=('Exploratory results for author review\n\nThe following analyses use the completed locked R10 and the existing screened human cohort. They do not constitute independent validation. Bracketed AUROC2 intervals are conditional 95% unit-bootstrap CIs (4,000 draws). Image-agreement CIs resample participants and source objects while holding model image means fixed.\n\n'+'\n\n'.join(findings)+
 '\n\nAcross eight limited exploratory participant-level paired contrasts (20 people each), the Holm-adjusted p values were all below 0.001. Greater corruption was associated with slower departure and lower confidence, and error responses were slower and less confident than correct responses. These are within-human effects, not a paired test between 20 people and ten model repeats.\n\nThe model therefore reproduces aspects of aggregate performance and confidence ordering while leaving substantial trial-time variability and image-specific human agreement unexplained. The four-category model also shows a decline in accuracy in its highest confidence quintile. These diagnostics refine the scope of the model rather than changing the frozen fit or its acceptance labels.\n')
(OUT/'RESULTS-DRAFT-EN.txt').write_text(results_text,encoding='utf-8')

placefa={'main':'متن اصلی / پنل اصلی','appendix':'پیوست','reserve':'نسخهٔ جایگزین'}
fa_intro='۱۱ نمودار چندپنلی از تحلیل‌های تازه آماده شد. پیشنهاد من افزودن دو مجموعه‌شکل اصلی است: «فضای تصمیم همراه با رقابت عصبی» و «امضاهای اطمینان همراه با AUROC2». نمودارهای دیگر در پیوست قرار بگیرند؛ نمای سرعت–دقت، جایگزین نمایش کامل حساسیت است و لازم نیست هر دو را تکرار کنیم.'
fa_key=[
 'اطمینان: AUROC2 انسان/مدل در سه‌کلاسه ۰٫۶۷۴/۰٫۶۳۸ و در چهارکلاسه ۰٫۸۳۲/۰٫۶۷۸ است. درون دسته × تخریب، این اعداد ۰٫۶۲۹/۰٫۶۲۱ و ۰٫۷۹۶/۰٫۶۶۸ هستند. این معیار، تفکیک درست/غلط است و معادل کارایی مستقل از دقت یا کالیبراسیون احتمالاتی نیست.',
 'زمان: میانگین فاصلهٔ صدک ۹۰ و ۱۰ پاسخ‌های درست در سه‌کلاسه، انسان ۶۴۳ و مدل ۱۴ میلی‌ثانیه؛ در چهارکلاسه، انسان ۴۰۴ و مدل ۱۴۴ میلی‌ثانیه است. بنابراین برازش میانگین زمان، پراکندگی کامل زمان انسانی را توضیح نمی‌دهد.',
 'توافق تصویرمحور اطمینان: همبستگی مدل–فرد در سه‌کلاسه ۰٫۱۱۵ و مرجع انسان–انسان ۰٫۴۰۶ است؛ در چهارکلاسه ۰٫۱۳۴ و ۰٫۳۷۲. این مقایسه روی ۴۰۵ و ۵۱۶ تصویر مشترک انجام شد.',
 'ورودی و خطا: همبستگی شواهد نسبی ورودی رقیب با انتخاب آن، پس از حذف میانگین شرایط، در سه‌کلاسه ۰٫۵۱۵ با بازهٔ ۹۵٪ [۰٫۴۷۵، ۰٫۵۷۳] و در چهارکلاسه ۰٫۳۱۸ با بازهٔ [۰٫۲۷۱، ۰٫۳۹۵] است. این رابطه توصیفی است.',
 'حساسیت خوانش: در چهارکلاسه با افزایش ضریب آستانه از ۰٫۵ به ۲، دقت از ۷۸٫۴٪ به ۸۴٫۵٪ و زمان از ۵۲۱ به ۵۸۲ میلی‌ثانیه می‌رسد؛ پوشش پاسخ یکتا از ۱۰۰٪ به ۹۳٫۵٪ کم می‌شود. در سه‌کلاسه همین تغییر آستانه اثری ندارد.',
 'آمار: هر ۸ مقایسهٔ جفتی انسانی پس از اصلاح Holm معنادار ماندند. مدل‌های آمیخته و ANOVA با اصلاح Greenhouse–Geisser نیز اجرا شدند. به علت دُم‌های سنگین زمان و چولگی اطمینان چهارکلاسه، استنباط مدل‌های آمیختهٔ گاوسی اکتشافی گزارش شود.'
]
method_fa='همهٔ تحلیل‌ها بر همان مدل قفل‌شده و R10 واقعی انجام شده‌اند؛ شبیه‌سازی عصبی تازه یا برازش تازه‌ای برای پارامترهای مدل عصبی انجام نشد. برای میانگین‌ها SEM بین ۲۰ فرد یا ۱۰ تکرار مدل به‌کار رفته است. AUROC2 و همبستگی‌ها بازهٔ ۹۵٪ با تعریف جداگانه دارند؛ شکل اثرهای آماری نیز بازهٔ باورپذیری یا اطمینان را صریحاً تفکیک می‌کند. یک خانهٔ دقت شرطی سه‌کلاسه فقط ۹ تکرار تعریف‌شده دارد. داده‌ها همان گروهی هستند که در ساخت و فیت مدل نقش داشته‌اند.'
stat_fa='برای مقاله، آزمون‌های جفتی محدود با اندازهٔ اثر و اصلاح Holm را گزارش کنیم؛ ANOVA نقش حساسیت مکمل داشته باشد و جزئیات مدل آمیخته در پیوست بیاید. ماسک زمانی موجود چند زمان شروع حرکت زیر ۱۰۰ میلی‌ثانیه را نگه داشته است (۱۵۹ از ۱۰۷۸۵ و ۲۰۶ از ۱۴۳۲۴ گزارش). این موارد در این مرحله تغییر نکردند؛ پیش از ادعای تأییدی دربارهٔ استنباط زمانی باید منشأ آن‌ها بررسی شود. نبود معنی‌داری هم دلیل برابری انسان و مدل نیست.'
omit_fa='در این بسته سطح انرژی/حوضهٔ جاذب استنباط نشده، تغییر تصمیم انسانی از کلیک نهایی ساخته نشده، و اطمینان با احتمال درستی یکسان فرض نشده است. نمایش چهاردسته‌ای یک تصویر دوبعدی از فضای سه‌بعدی است؛ تقاطع مسیرهای تصویرشده به معنی یکسان‌شدن حالت کامل نیست.'
cards=[]
for i,q in enumerate(FIGS,1):
    nm=q['name'];links=' · '.join(f'<a href="figures/{nm}.{ext}">{ext.upper()}</a>'for ext in ['pdf','svg','png'])
    cards.append(f'''<article class="card" data-place="{q['place']}" id="{nm}"><div class="cardhead"><span class="tag {q['place']}">{placefa[q['place']]}</span><h2>{i}. {q['fa']}</h2></div><p>{q['finding']}</p><p class="why"><b>پیشنهاد:</b> {q['why']}</p><a href="figures/{nm}.pdf"><img loading="lazy" src="figures/{nm}_preview.png" alt="{q['en']}"></a><div class="links" dir="ltr">{links} · {q['width_mm']} × {q['height_mm']} mm · Arial · PNG 500 dpi</div><details><summary>توضیح علمی و تعریف خطاها</summary><p dir="ltr" lang="en">{html.escape(q['caption'])}</p></details></article>''')
page='''<!doctype html><html lang="fa" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>مرور تحلیل‌های تکمیلی مقاله</title><style>
:root{--blue:#397db8;--ink:#1a2733;--muted:#526779}*{box-sizing:border-box}body{margin:0;background:#f2f5f8;color:var(--ink);font:16px/1.95 Arial,Tahoma,sans-serif}main{max-width:1050px;margin:auto;padding:32px 22px 70px}header,.card,.box{background:#fff;border:1px solid #dae3ea;border-radius:12px;padding:24px 28px;margin:18px 0}header{border-top:5px solid var(--blue)}h1{font-size:28px;margin:0 0 12px}h2{font-size:21px;margin:10px 0}p{margin:10px 0}li{margin-bottom:12px}a{color:#22649b;text-underline-offset:3px}.sub{color:var(--muted);font-size:14px}.tag{font-size:13px;background:#e8eef4;color:#354d60;border-radius:5px;padding:3px 9px;white-space:nowrap}.tag.main{background:#e0effb;color:#175a8a}.tag.reserve{background:#f4efdf;color:#725a27}.cardhead{display:flex;gap:14px;align-items:center;flex-wrap:wrap}.card img{display:block;width:100%;height:auto;background:white;margin:20px auto;max-width:850px}.why{border-right:3px solid #bdd6e8;padding-right:12px}.links{font-size:14px;line-height:1.8;text-align:center}details{border-top:1px solid #e0e7ed;margin-top:18px;padding-top:12px}details p{font-size:14px;line-height:1.65;text-align:left}summary{cursor:pointer;color:#34617f}nav{display:flex;gap:10px;flex-wrap:wrap}button{font:inherit;font-size:14px;border:1px solid #b7cad8;background:white;border-radius:6px;padding:4px 14px;cursor:pointer}button.active{background:#397db8;color:white}.key li{margin-bottom:15px}.foot{font-size:13px;color:var(--muted)}@media(max-width:600px){main{padding:14px 10px 40px}header,.card,.box{padding:18px 14px}h1{font-size:23px}h2{font-size:19px}body{font-size:15px}.card img{margin:16px 0}}
</style><main><header><div class="sub">۲۷ نوامبر ۲۰۲۶ · نسخهٔ مرور تحلیل‌ها · R10 نهایی</div><h1>کدام تحلیل‌ها به مقاله اضافه شوند؟</h1><p>INTRO</p><p class="sub">فایل فعلی مقاله، ماسک‌ها و نتایج فیت تغییر نکرده‌اند. نمودارهای این بسته برای انتخاب و مرور آماده‌اند.</p><p><a href="ANALYSIS-REVIEW.pdf">گزارش PDF با نمودارهای برداری</a> · <a href="CAPTIONS-EN.txt">کپشن‌های انگلیسی</a> · <a href="RESULTS-DRAFT-EN.txt">پیش‌نویس نتایج انگلیسی</a> · <a href="data/inclusion_recommendations.csv">جدول جایگذاری</a></p></header><section class="box"><h2>نتایج مهم</h2><ul class="key">KEYS</ul></section><section class="box"><h2>چطور بخوانیم؟</h2><p>METHOD</p><p>STAT</p><p>OMIT</p></section><nav aria-label="فیلتر نمودارها"><button class="active" data-filter="all">همهٔ ۱۱ نمودار</button><button data-filter="main">پنل‌های پیشنهادی متن اصلی</button><button data-filter="appendix">پیوست</button><button data-filter="reserve">جایگزین</button></nav>CARDS<footer class="box foot">تمام PDFهای شکل‌ها برداری‌اند، فونت Arial در آن‌ها تعبیه شده و SVGها متن قابل‌ویرایش دارند. اندازهٔ نهایی هر شکل ثبت شده است؛ اگر عرض قرارگیری در مقاله عوض شود، اندازهٔ فونت و خوانایی باید دوباره بررسی شوند. اطلاعات فردی یا ردیف‌های خام شرکت‌کنندگان در بستهٔ تحویلی قرار نگرفته است.</footer></main><script>document.querySelectorAll('button[data-filter]').forEach(b=>b.onclick=()=>{document.querySelectorAll('button[data-filter]').forEach(x=>x.classList.toggle('active',x===b));document.querySelectorAll('article[data-place]').forEach(c=>c.hidden=b.dataset.filter!=='all'&&c.dataset.place!==b.dataset.filter)});</script></html>'''
page=page.replace('INTRO',fa_intro).replace('KEYS',''.join('<li>'+x+'</li>'for x in fa_key)).replace('METHOD',method_fa).replace('STAT',stat_fa).replace('OMIT',omit_fa).replace('CARDS','\n'.join(cards))
(OUT/'REVIEW-FA.html').write_text(page,encoding='utf-8')
(OUT/'RESULTS-SUMMARY-FA.txt').write_text(fa_intro+'\n\n'+'\n\n'.join(fa_key)+'\n\n'+method_fa+'\n\n'+stat_fa+'\n\n'+omit_fa+'\n',encoding='utf-8')

# Report pages contain real embedded vector figures at their recorded physical size.
pdfmetrics.registerFont(TTFont('Arial',font_path('arial.ttf')))
pdfmetrics.registerFont(TTFont('Arial-Bold',font_path('arialbd.ttf')))
pdfmetrics.registerFontFamily('Arial',normal='Arial',bold='Arial-Bold',italic='Arial',boldItalic='Arial-Bold')
PW,PH=595.27559,841.88976;M=(PW-173.8/25.4*72)/2;CW=PW-2*M
buf=io.BytesIO();c=canvas.Canvas(buf,pagesize=(PW,PH),initialFontName='Arial',initialFontSize=10)
ps=ParagraphStyle('body',fontName='Arial',fontSize=10,leading=14,textColor=colors.HexColor('#243747'),spaceAfter=8)
small=ParagraphStyle('small',parent=ps,fontSize=9,leading=12)
head=ParagraphStyle('head',parent=ps,fontName='Arial-Bold',fontSize=17,leading=22)
overlays=[]
def para(text,y,style=ps):
    a=Paragraph(text,style);w,h=a.wrap(CW,PH);a.drawOn(c,M,y-h);return y-h-9
def title(text,num):
    c.setFillColor(colors.HexColor('#397db8'));c.rect(M,PH-36,CW,3,fill=1,stroke=0)
    y=para(text,PH-52,head)
    c.setFont('Arial',8);c.setFillColor(colors.HexColor('#526779'));c.drawString(M,22,'Frozen R10 | candidate analysis review | 27 November 2026');c.drawRightString(PW-M,22,str(num));return y-7
def table(rows,y,widths=None,fontsize=8.5):
    ss=ParagraphStyle('cell',parent=ps,fontSize=fontsize,leading=fontsize+3)
    cells=[[Paragraph(html.escape(str(x)),ss)for x in row]for row in rows]
    t=Table(cells,colWidths=widths or [CW/len(rows[0])]*len(rows[0]),hAlign='LEFT')
    t.setStyle(TableStyle([('FONTNAME',(0,0),(-1,-1),'Arial')]))
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e5eff7')),('LINEBELOW',(0,0),(-1,0),.6,colors.HexColor('#92b5cf')),('LINEBELOW',(0,1),(-1,-1),.3,colors.HexColor('#dae3ea')),('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),6),('RIGHTPADDING',(0,0),(-1,-1),6),('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6)]))
    _,h=t.wrap(CW,PH);assert y-h>45,(y,h);t.drawOn(c,M,y-h);return y-h-14
def end(overlay=None):overlays.append(overlay);c.showPage()

y=title('Manuscript extensions: results and selection',1)
y=para('A Neurocomputational Model of Multi-Alternative Decision-Making and Confidence in Object Recognition Tasks',y)
y=para('<b>Recommendation:</b> add two focused main-figure families: native decision trajectories with a competition summary, and confidence signatures with AUROC2. Put image agreement, timing distributions, input/error association, readout sensitivity and inferential detail in the appendix. The alternative speed–accuracy view need not duplicate the full readout figure.',y)
rows=[['Measure','Three categories: human / model','Four categories: human / model'],['Overall AUROC2','0.674 / 0.638','0.832 / 0.678'],['Within-cell AUROC2','0.629 / 0.621','0.796 / 0.668'],['Correct D p90−p10 width','643 / 14 ms','404 / 144 ms'],['Image confidence agreement','0.406 / 0.115','0.372 / 0.134']]
y=table(rows,y,[CW*.32,CW*.34,CW*.34],9)
y=para('Image-agreement human values are leave-one-person-out human references, compared with model-person agreement, on 405 / 516 common images. The statistical reference is not perfect performance. AUROC2 is discrimination, not performance-independent metacognitive efficiency or probability calibration.',y,small)
y=para('<b>What the new diagnostics establish.</b> Corruption weakens relative neural evidence. Confidence carries information about correctness. The model nevertheless leaves broad human trial-time variability and much image-specific agreement unexplained; the highest four-category model confidence quintile also contains a decline in accuracy.',y)
y=para('<b>Scope.</b> All analyses reuse the final locked model, ten actual native repeats, and the existing screened cohort (20 participants per task). No new neural simulations, neural-parameter fits or primary-mask changes were made. This is exploratory analysis of the fitted cohort, not independent validation. Original manuscript files are preserved.',y)
end()

y=title('Statistical results and limits of inference',2)
y=para('Eight limited exploratory within-human paired contrasts were tested across 20 participants per task, with Holm correction across all eight. All adjusted p values are below 0.001. This does not pair people with model repeats or test model–human equivalence.',y)
rows=[['Task / paired contrast','Mean difference','t(19)','Holm p','dz']]
for r in B['planned_human_paired_tests']:
    lab=r['contrast'].replace('92% minus68%','92−68%').replace('departure','D').replace('confidence','C')
    rows.append([r['task'][0]+' / '+lab,f'{r["difference"]:.2f} '+('ms'if r['unit']=='ms'else'points'),f'{r["t"]:.2f}',f'{r["p_Holm"]:.2g}',f'{r["Cohen_dz"]:.2f}'])
y=table(rows,y,[CW*.40,CW*.22,CW*.11,CW*.15,CW*.12],8)
y=para('Paired contrasts: noise comparisons equally average category means within each participant; correct/error comparisons pool eligible trials within each outcome.',y,small)
y=para('Additional human models: crossed logistic mixed models for accuracy (mean-field variational Bayes) and Gaussian REML models for log departure time and confidence. Independent participant intercept/noise slope, source-view intercept and source-object intercept account for repeated observations. RMANOVA on complete participant category × replacement means, with Greenhouse–Geisser correction, is a secondary sensitivity analysis. Twelve Gaussian omnibus tests have a separate Holm correction.',y,small)
y=para('<b>Interpretation limits:</b> log-time residuals are heavy-tailed and four-category confidence residuals are skewed. The unchanged timing mask retains 159/10,785 and 206/14,324 departure times below 100 ms. Their provenance warrants audit before confirmatory time-model claims. Gaussian Wald intervals do not include small-cluster df correction; a three-category source-object variance is near the boundary. Use these models as exploratory supplementary estimates. Approximate Bayesian credible intervals and frequentist confidence intervals are labelled separately.',y,small)
y=para('No significance-star fishing over all noise levels is proposed. Effect sizes and clearly defined intervals are more useful than a large collection of pairwise p values. Nonsignificance does not establish equivalence.',y,small)
end()

for i,q in enumerate(FIGS,3):
    y=title(q['en'],i)
    y=para(f'<b>Suggested use:</b> {q["place"]}. Final figure size {q["width_mm"]:.1f} × {q["height_mm"]:.0f} mm; embedded Arial; editable SVG master.',y,small)
    native=PdfReader(OUT/'figures'/f'{q["name"]}.pdf').pages[0]
    height=float(native.mediabox.height);bottom=y-height
    assert bottom>190,(q['name'],bottom)
    y=bottom-13
    y=para('<b>Caption.</b> '+html.escape(q['caption']),y,small)
    assert y>40,(q['name'],y)
    end((q['name'],M,bottom))

y=title('Numerical effects, reproducibility and decisions',len(FIGS)+3)
rows=[['Adjusted 92% versus 68% effect','Three categories','Four categories']]
for ep,label in [('accuracy','Conditional accuracy odds ratio'),('D','Geometric D change (%)'),('C','Confidence difference (points)')]:
    vals=[]
    for task in ['3class','4class']:
        eff=S['tasks'][task]['mixed_models'][ep]['effects'][0]
        vals.append(f'{eff["estimate_display"]:.3f} [{eff["CI95_display"][0]:.3f}, {eff["CI95_display"][1]:.3f}]')
    rows.append([label,*vals])
y=table(rows,y,[CW*.39,CW*.305,CW*.305],8)
y=para('Accuracy: approximate 95% VB posterior credible intervals. D/C: asymptotic 95% Wald confidence intervals. D/C contrasts adjust category and correctness rather than equalling raw participant contrasts. Population-average accuracy changes, integrating all random-effect distributions, are −26.18 and −29.70 percentage points; conditional odds ratios are not probability differences.',y,small)
for line in findings:
    if 'input/error' in line:y=para(line,y,small)
y=para('Offline fixed-window activity-margin differences (92 minus68% replacement) are −16.37Hz [−22.85, −10.05] and −31.52Hz [−35.32, −27.78], with source-object bootstrap95% CIs. These include postcommit activity and are task-specific circuit diagnostics.',y,small)
y=para('<b>Reproduction:</b> builders and the analysis plan are included in scripts/. Derived numerical outputs are in data/; exact source paths/hashes and modelling diagnostics are recorded in the JSON ledgers. The same frozen human masks, native repeats, task offsets and confidence reader are used throughout. Source raw records and native caches are excluded from the review package.',y,small)
y=para('<b>Validated:</b> native baseline replay reproduces all 12,600 registered paths; independent confidence agreement checks reproduce every person correlation; AUROC2 agrees with rank statistics; custom Gaussian calculations match direct dense covariance to numerical precision and RMANOVA F statistics match statsmodels. Figure dimensions, actual embedded Arial fonts, vector content and editable SVG text are checked. At least one empty conditional-accuracy bin is reported rather than hidden.',y,small)
y=para('<b>Selection:</b> retain the findings that support the mechanism and the findings that define its limits. Do not infer a potential-energy landscape, attractor basins or human changes of mind from these outputs. Use one readout sensitivity display rather than redundant alternatives.',y,small)
end();c.save();buf.seek(0)
reader=PdfReader(buf);writer=PdfWriter()
for j,p in enumerate(reader.pages):
    if overlays[j]:
        name,x,y=overlays[j];fp=PdfReader(OUT/'figures'/f'{name}.pdf').pages[0]
        p.merge_transformed_page(fp,Transformation().translate(x,y))
    writer.add_page(p)
writer.add_metadata({'/Title':'Frozen R10 manuscript extension review','/Author':'Yashar Rezazadeh Shahir — analysis review','/Subject':'Exploratory figures, numerical results and placement recommendations'})
with (OUT/'ANALYSIS-REVIEW.pdf').open('wb')as file:writer.write(file)

scripts=OUT/'scripts';scripts.mkdir(exist_ok=True)
for nm in ['portable_paths.py','requirements.lock','check_environment.py','REPLAY.md','verify_roc.py','behavior_report.py','common.py','neural_analysis.py','behavior_analysis.py','image_agreement.py','statistical_analysis.py','behavior_agreement_check.py','build_review.py','analysis_plan.json']:
    shutil.copy2(W/nm,scripts/nm)
readme='''Manuscript extension review, 27 November 2026

Open REVIEW-FA.html for the Persian visual review, or ANALYSIS-REVIEW.pdf for the English vector review. Eleven candidate multi-panel plots are provided, not eleven proposed new main figures. Suggested main additions are two compact figure families; placement recommendations are in data/inclusion_recommendations.csv.

Artwork: each PDF is true vector; Arial is embedded, SVG text remains editable, and PNGs are 500 dpi. Width173.8mm; each height is recorded in the placement CSV. Inspect again if the manuscript scales the figure. Human black, model blue; category colours have fixed meanings. Means have SEM across actual units, with named exceptions; correlation/AUROC2 and inferential intervals have separate definitions in captions.

Scope: same fitted cohort, fixed selected pools/input/readers/masks, final R10 only. No new neural simulation, neural parameter fit, acceptance rule or primary-mask change. Derived confidence groups here are diagnostic and do not replace the earlier gallery cutoffs. No independent-validation claim. The registered manuscript PDF/main/appendix hashes remain unchanged.

See scripts/REPLAY.md for input locations, locked dependencies and replay commands. The original private input data are excluded.

Outputs: data/*.json contain source SHA256 ledgers, exact support, unit values and modelling diagnostics (anonymized participant indices only); CSV files provide compact export tables. CAPTIONS-EN.txt and RESULTS-DRAFT-EN.txt are editable review text and have not been inserted into the manuscript. No raw participant records or native activity caches are included in the ZIP.

Statistical interpretation: paired t tests are within-human comparisons, with Holm over8; Gaussian omnibus tests Holm over12; RMANOVA/GG is secondary sensitivity. Accuracy VB intervals are approximate posterior CrIs, not frequentist CIs. Gaussian REML effects are exploratory because of residual tails/skew, retained very short times and no small-cluster correction. Do not use nonsignificance as equivalence. Bootstrap resampling does not create new people or native repeats.
'''
(OUT/'README.txt').write_text(readme,encoding='utf-8')
dump(OUT/'review_manifest.json',dict(date='2026-11-27',figures=FIGS,original_manuscript_unchanged=True,manuscript_hashes=PLAN,report_pages=len(reader.pages),new_neural_runs=0,new_neural_parameter_fits=0,review_builder_sha256=sha(__file__)))
print('Built review',len(FIGS),'figures,',len(reader.pages),'PDF pages',flush=True)
