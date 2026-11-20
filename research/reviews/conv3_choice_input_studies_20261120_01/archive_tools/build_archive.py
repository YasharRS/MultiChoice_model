"""Archive the complete chat studies without changing scientific source files."""
import csv
from datetime import datetime, timezone
from hashlib import file_digest
import json
from pathlib import Path
import shutil
import subprocess

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
CHECKOUT=Path("C:/Temp/conv3-study-log-20261120")
REL="research/reviews/conv3_choice_input_studies_20261120_01"
OUT=CHECKOUT/REL
STUDIES=[
 ("S01","conv3_noise_specific_test_20261120_01","Noise-specific Conv3 neuron selection","انتخاب نورون سلکتیو جداگانه برای هر نویز","class selectivity / worst-rival AUC"),
 ("S02","conv3_pool_behavior_20261120_01","Direct input choice/DT/RT diagnostics","بررسی جریان و ارتباط با انتخاب، DT و RT","largest isolated AMPA input; timing probes separate from Wang"),
 ("S03","human_choice_conv3_20261120_01","Human-choice weighted readouts","خوانش وزن‌دار و بایاس بر اساس انتخاب انسان","human-target Softmax cross entropy; full-data primary and historical held diagnostics"),
 ("S04","noise_group_competition_20261120_01","All-option/all-group competition and zero-bias refit","رقابت همهٔ گروه‌ها و خوانش وزن‌دار بدون بایاس","shared positive weights, zero bias, Softmax; no noise routing"),
 ("S05","pure_choice_reselection_20261120_01","Direct Pearson pure neuron reselection","بازانتخاب مستقیم بدون Softmax","raw input Pearson with human choice fractions; unit weights and weighted same-support control"),
 ("S06","pure_softmax_choice_20261120_01","Softmax-specific unit-weight reselection","بازانتخاب خالص برای Softmax","minimum cross entropy primary; highest-r alternative kept separately"),
 ("S07","weighted_bias_ablation_20261120_01","Bias addition and joint weight/bias refits","افزودن بایاس و بازبرازش مشترک","fixed-weight bias CE/Pearson; same-support zero-bias and joint controls"),
 ("S08","weighted_input_behavior_20261120_01","Weighted current psychometric and chronometric overlays","نمودار جریان وزن‌دار و همپوشانی رفتاری","analytic external AMPA; Softmax choices; standardized timing shapes, not predicted DT/RT"),
 ("S09","poisson_input_comparison_20261120_01","Poisson-only versus Gaussian-Poisson","مقایسهٔ فقط پواسون و گاوسی–پواسون","4096 repeats/image at mu0=1; 512 at other gains; matched-mean control; M=1 and 360/480"),
]


def digest(path):
    with Path(path).open("rb") as f:return file_digest(f,"sha256").hexdigest()


def read(path):return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2)+"\n",encoding="utf-8")


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    copied=[]
    def copy(source,relative=None):
        source=Path(source)
        relative=relative or source.relative_to(ROOT)
        destination=OUT/relative
        destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(source,destination)
        expected=digest(source)
        assert expected==digest(destination)
        copied.append(dict(path=Path(relative).as_posix(),source=source.relative_to(ROOT).as_posix(),sha256=expected,bytes=source.stat().st_size))
    def tree(folder):
        for path in sorted(folder.rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts and path.suffix not in (".pyc",".lock"):
                copy(path)
    index=[]
    for sid,name,en,fa,objective in STUDIES:
        tree(ROOT/"output"/name)
        scripts=ROOT/"work"/name
        for path in sorted(scripts.glob("*.py")):copy(path)
        index.append(dict(id=sid,title=en,title_fa=fa,objective=objective,status="completed_archived",
            results="output/"+name,code="work/"+name,images={"3class":540,"4class":720},
            readme=next(("output/"+name+"/"+p for p in ("README_FA.txt","report_fa.html","analysis_receipt.json","comparison.csv") if (ROOT/"output"/name/p).is_file()),"output/"+name)))
    tree(ROOT/"output/sidechat_selective_neuron_lists_20261120_01")
    for name in ("conv3_poisson_only_20261120_01","conv3_poisson_readout_diagnosis_20261120_01"):
        tree(ROOT/"saved_results"/name)
    for name in ("poisson_only_decision_20261120_01","poisson_readout_diagnosis_20261120_01"):
        for path in (ROOT/"work"/name).glob("*.py"):copy(path)
    for task in ("3class","4class"):
        copy(ROOT/"work/joint_conv3_wang_20261114_v3"/f"conv3_first_bin_{task}.npz")
    for name in ("VISION_INPUT_CURRENT.json","PROJECT_NOTES_FA.txt","PROJECT_DECISIONS.jsonl","AGENTS.md","FIGURE_STYLE.json"):
        copy(ROOT/name)
    for name in ("inventory_sources.py","source_inventory.json","study_access.py","build_archive.py"):
        copy(HERE/name,Path("archive_tools")/name if name!="study_access.py" else Path(name))
    decision=read(ROOT/"VISION_INPUT_CURRENT.json")
    state=dict(selected_mode="poisson_only",Gaussian_enabled=False,bias=0,
        current_head="weighted shared positive zero-bias Softmax-trained head (S04)",
        all_images=1260,mu0_starting_value=1,mu0_calibrated_for_Wang=False,
        Wang_network_builds_in_this_branch=0,Wang_network_runs_in_this_branch=0,
        direct_Pearson_alternatives_exist=True,direct_Pearson_alternatives_Poisson_tested=False,
        latest_proposed_next_step="Compare S05 direct-Pearson pure and weighted-same-support inputs under the same declared Poisson protocol before native Wang calibration; not yet run.",
        selection_scope="All-image descriptive fitting; no new independent population-generalization claim.",
        saved_decision="saved_results/conv3_poisson_only_20261120_01/decision.json",
        diagnosis="saved_results/conv3_poisson_readout_diagnosis_20261120_01/diagnosis.json",
        direct_history="saved_results/conv3_poisson_readout_diagnosis_20261120_01/direct_readout_history.json")
    write(OUT/"current_state.json",state)
    write(OUT/"study_index.json",dict(schema="conv3_chat_study_archive_v1",date="2026-11-20",studies=index,
        decisions_and_corrections=[state["saved_decision"],state["diagnosis"],state["direct_history"]],
        current_state="current_state.json",access_helper="study_access.py",
        individual_human_trials_included=False,behavioral_data_scope="image-level choice fractions and timing means; aggregate subject summaries only",
        raw_stimulus_pixels_independently_verified_against_historical_human_noise=False))
    definitions={
      "raw_input_r":"Pearson of summed first-event scores vs human image-option choice fractions, with all images/options flattened. No Softmax. Scale/offset agreement is not established by r.",
      "softmax_probability_r":"Pearson of Softmax probabilities vs human image-option fractions. Separate from raw-input and winner-frequency r.",
      "Poisson_leader_frequency_r":"Pearson of repeated largest full-window input-count option frequencies vs human fractions. Ties split uniformly. Not Wang choices.",
      "hard_choice_agreement":"Mean probability that a deterministic input winner agrees with a randomly sampled human response. Not classification accuracy against true labels.",
      "classification_accuracy":"Fraction choosing the true stimulus class, or expected correct probability. Human and readout accuracies use the declared aggregation.",
      "Brier":"Mean image-wise sum of squared option-probability errors against human fractions; lower is better.",
      "class_noise_MAE_pp":"Equal class-by-noise mean absolute accuracy difference, in percentage points. Distinct from five-noise-mean MAE and signed global difference.",
      "timing_overlays":"S08 five-noise curves are separately standardized shapes; DT/RT are observed human values, not native predictions. S02 ridge timing probes are separate diagnostics.",
      "Gaussian_comparison":"Sigma=4 Hz after gain, refreshed each 16.6/16.7-ms visual bin; rate shared within an option, conditional spikes independent. Empty visual bins remain zero. Rectification increases mean; matched-mean Poisson isolates variance.",
      "native_clock":"0.1-ms Bernoulli source clock, aggregate Binomial(M*W,lambda*dt); M=360/480 for the population comparison. No Wang network was built.",
      "physical_rates":"mu0 * weighted events / actual visual-bin seconds, in Hz per selective neuron; apply once, no old connector duration compensation.",
      "current_amplitude":"Isolated normalized external AMPA state, tau=2 ms, jump=.084; not membrane pA or recurrent Wang activity.",
      "selection_optimality":"Best combinations found under declared searches; no proof of a global combinatorial optimum."}
    write(OUT/"metric_definitions.json",definitions)
    rows=[]
    for sid,name,_,_,_ in STUDIES:
        source=ROOT/"output"/name
        for filename in ("comparison.csv","comparison_all_conditions.csv","choice_fit_summary.csv","direct_summary.csv","diagnostic_summary.csv"):
            path=source/filename
            if not path.is_file():continue
            with path.open(encoding="utf-8-sig",newline="") as f:
                for i,row in enumerate(csv.DictReader(f)):
                    variant=row.get("mode",row.get("scope",row.get("arm","summary")))
                    for key,value in row.items():
                        if key in ("task","mode","scope","arm") or not value:continue
                        try:number=float(value)
                        except ValueError:continue
                        if not np_isfinite(number):continue
                        rows.append(dict(study_id=sid,task=row.get("task",""),variant=variant,metric=key,value=value,
                            source_csv=f"output/{name}/{filename}",source_row=i,
                            mu0=row.get("mu0",""),population_size=row.get("population_size","")))
    with (OUT/"metric_catalog.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
    english=["# Conv3 readout studies and Poisson input archive", "",
        "All studies discussed in this chat, archived on 20 November 2026. The two tasks contain 540 and 720 images at five noise levels. This package preserves the original results, neuron IDs/weights, per-image readouts, figures, source code, activity caches, negative results, user decisions and later interpretation corrections.","",
        "Start with [the Persian review](REVIEW_FA.txt), [study_index.json](study_index.json), [current_state.json](current_state.json), [metric_definitions.json](metric_definitions.json) and [the searchable metric catalog](metric_catalog.csv).", "",
        "| Study | Question | Training/readout | Results |", "|---|---|---|---|"]
    english.extend(f"| {s['id']} | {s['title']} | {s['objective']} | [Open]({s['readme']}) |" for s in index)
    english += ["", "## Current decision and corrections", "",
        "Only Poisson sources are selected; Gaussian is disabled. The current head remains the shared positive-weight, zero-bias Softmax-trained head from S04. mu0=1 is a comparison reference, not a calibrated Wang operating point. The S05 direct-Pearson models exist and were not used in S09. Their Poisson comparison is pending.", "",
        "Do not substitute raw-score r, Softmax-probability r, winner-frequency r, human-response agreement or true-label accuracy for one another. High r alone does not establish psychometric calibration. The Poisson leader plot is an input diagnostic, not a Wang choice curve. No native Wang choice, DT or RT was generated for these new readouts.", "",
        "S06 primary models minimize cross entropy; the highest-correlation alternatives are separate saved models. S07 signed biases are final statistical offsets, not biologically specified currents. Original reports saying 'not uploaded to GitHub' describe their historical creation stage; this consolidated archive supersedes only that publication status.", "",
        "## Reuse without the original Windows workspace", "",
        "`study_access.py` uses package-relative files and NumPy only. For example:", "", "```python",
        "from study_access import aggregate_data, readout",
        'human = aggregate_data("3class")',
        'direct = readout("3class", "pure_pearson")',
        'weighted = readout("3class", "weighted_softmax_zero_bias")',
        "# direct['neural_scores']; weighted['softmax_probability']; human['human_choice_fraction']", "```", "",
        "Run `python study_access.py --task 4class --variant pure_softmax_highest_r` or `python verify_archive.py`. The original application scripts and selected human-free physical-rate packets are also included. Analysis targets are image-level aggregates; no individual trial records or authentication files are included.", "",
        "The original 90,000-neuron first-event caches are included for both tasks. Original scientific files are byte-identical copies. Absolute Windows paths in historical provenance are retained as historical source identities; use this package's relative paths for new work. Historical source manifests refer to some external raw human/stimulus assets that are not needed to inspect results or replay the included frozen readouts. Full vision reruns still require the declared source images/checkpoints. Exact pixel identity of reconstructed noise against historical human stimuli was not independently established.", "",
        "Use the original full-data fits descriptively for these images. Historical object/person-held controls are preserved as separate diagnostics; they are not a new requirement for continuing this user's all-image fitting project. Older native fit policies and prior Wang studies remain separate and unchanged.", "",
        "Existing manuscript figures retain their approved fonts, physical sizes, vector masters, raster exports and figure-QA receipts. They were copied without re-authoring. See [the file manifest](archive_manifest.json) and [verification receipt](archive_validation.json)."]
    (OUT/"README.md").write_text("\n".join(english)+"\n",encoding="utf-8")
    fa=["آرشیو همهٔ مطالعات این چت — ۲۰ نوامبر ۲۰۲۶","",
        "تمام نتایج اصلی، کدها، هویت نورون‌ها و وزن‌ها، خروجی هر تصویر، نمودارها، کش کامل فعالیت Conv3، نتایج منفی و تصمیم‌ها در این بسته حفظ شده‌اند. همهٔ اعداد اصلی از فایل‌های نتایج خوانده می‌شوند؛ خلاصه‌های تاریخی و معیارهای متفاوت با هم ادغام نشده‌اند.",""]
    fa += [s["id"]+" — "+s["title_fa"]+"\nنتایج: "+s["results"]+"\nکد: "+s["code"]+"\n" for s in index]
    fa += ["نتایج کلیدی:",
        "• وزن‌دار مشترک، بایاس صفر، آموزش Softmax: r احتمال سه‌کلاسه 0.9253732611 و چهارکلاسه 0.9542858704.",
        "• بدون Softmax، بازانتخاب خالص: r ورودی خام 0.6573685955 و 0.6955702023؛ وزن‌دار روی همان نورون‌ها 0.6731649543 و 0.7016872376.",
        "• خالصِ انتخاب‌شده برای Softmax، کمترین CE: r احتمال 0.8192871304 و 0.9679720514. مدل جداگانهٔ بیشترین r سه‌کلاسه 0.8706858454 است و CE آن بهتر از مدل اصلی نیست.",
        "• افزودن بایاس در وزن‌های ثابت سود بزرگی نداشت؛ کنترل بازبرازش وزن و بایاس جدا محفوظ است. هیچ بایاس مخصوص نویز در مدل فعلی وجود ندارد.",
        "• فقط پواسون در mu0=1: r خوانش Softmax برابر 0.9253478402 و 0.9542001161؛ گاوسی+پواسون 0.9223270712 و 0.9524118909.",
        "• r فراوانی برندهٔ جریان فقط پواسون 0.8271322771 و 0.9430803649؛ گاوسی+پواسون 0.8794489014 و 0.9515103172. این معیار با r Softmax متفاوت است.",
        "• صفرکردن نرخ‌های منفی گاوسی، میانگین را 6.8346 و 7.5839 درصد بالا برد. کنترل پواسونی با میانگین همسان، اثر نوسان را جدا می‌کند.",
        "• علت بالابودن منحنی برندهٔ جریان: آموزش Softmax و انتخاب بیشترین شمارش یک قانون نیستند؛ 360/480 ورودی مستقل نویز میانگین جمعیت را کم کردند. دقت کلی انسان سه‌کلاسه/چهارکلاسه حدود 58.01/83.89 درصد، خوانش Softmax پواسونی 54.16/74.56 و برندهٔ جریان 83.98/96.96 درصد بود. همبستگی بالا، کالیبراسیون سطح دقت را تضمین نمی‌کند.","",
        "تصمیم فعلی کاربر: فقط پواسون؛ گاوسی خاموش؛ نورون‌ها و وزن‌های مثبت ثابت و بایاس صفر. همهٔ گزینه‌ها هم‌زمان و با مدل مشترک بین نویزها خوانده می‌شوند. mu0=1 مرجع شروع است و هنوز برای ونگ کالیبره نشده.",
        "نسخه‌های مستقیمِ بدون Softmax وجود دارند، ولی مقایسهٔ پواسونی اخیر از شاخهٔ وزن‌دارِ آموزش‌دیده با Softmax استفاده کرد. مقایسهٔ مستقیم‌ها با همان پروتکل پواسونی هنوز انجام نشده و قدم پیشنهادی بعدی است؛ پس از آن کالیبراسیون مدار واقعی بررسی می‌شود.",
        "هیچ مدار Wang در این شاخه ساخته یا اجرا نشده است. DT و RT مشاهده‌های انسانی هستند؛ منحنی‌های استانداردشده، زمان پیش‌بینی‌شدهٔ مدار نیستند. قواعد پذیرش و توقف قدیمی پروژه تغییر نکرده‌اند.","",
        "فهرست مطالعات: study_index.json؛ مرجع تصمیم: current_state.json؛ تعریف معیارها: metric_definitions.json؛ جدول عددی قابل جستجو: metric_catalog.csv.",
        "برای تحلیل بعدی از study_access.py استفاده کنید. کش همهٔ 90000 نورون برای هر دو تکلیف موجود است و امکان بازسازی خوانش‌های اصلی بدون اجرای دوبارهٔ شبکهٔ بینایی را می‌دهد. دادهٔ فردی شرکت‌کنندگان، اطلاعات ورود و توکن در بسته قرار ندارند.",
        "فایل‌های علمی اصلی بدون تغییر بایت حفظ شدند. مسیرهای مطلق ویندوز در گزارش‌های قدیمی صرفاً سابقهٔ منبع هستند؛ مسیر نسبی بسته برای استفادهٔ جدید ملاک است. نوشته‌های قدیمیِ «روی گیت‌هاب ارسال نشده» وضعیت همان مرحلهٔ تاریخی را نشان می‌دهند و این ثبتِ تجمیعی وضعیت انتشار را به‌روز می‌کند.",
        "بازسازی پیکسل‌به‌پیکسل نویز تصاویر تاریخی انسان مستقلاً اثبات نشده است؛ این محدودیت از گزارش اولیه حفظ شده است. هیچ ادعای تازهٔ تعمیم جمعیتی یا بهینهٔ سراسری برای همهٔ ترکیب‌های نورون‌ها اضافه نشده است."]
    (OUT/"REVIEW_FA.txt").write_text("\n".join(fa)+"\n",encoding="utf-8")
    (OUT/"requirements-analysis.txt").write_text("numpy\nscipy\nscikit-learn\nmatplotlib\nPillow\npypdf\npdfplumber\n",encoding="utf-8")
    (OUT/".gitattributes").write_text("*.npz binary\n*.zip binary\n*.pdf binary\n*.png binary\n",encoding="utf-8")
    copy(HERE/"verify_archive.py",Path("verify_archive.py"))
    write(OUT/"source_mapping.json",dict(files=copied,transformation="Byte-identical scientific copies; new indexes and portable access helper are separate.",
        raw_human_observations_included=False,raw_human_dataset_references_retained=True))
    files=[dict(path=p.relative_to(OUT).as_posix(),bytes=p.stat().st_size,sha256=digest(p)) for p in sorted(OUT.rglob("*"))
        if p.is_file() and p.name not in ("archive_manifest.json","archive_validation.json")]
    write(OUT/"archive_manifest.json",dict(schema="complete_chat_study_file_manifest_v1",files=files,
        exclusions=["archive_manifest.json is self-excluded", "archive_validation.json is generated after content verification"],
        total_bytes=sum(p["bytes"] for p in files)))
    record=dict(schema="published_conv3_chat_studies_v1",date="2026-11-20",package=REL,
        study_count=9,all_images={"3class":540,"4class":720},current_state=REL+"/current_state.json",
        index=REL+"/study_index.json",readable=REL+"/REVIEW_FA.txt",manifest=REL+"/archive_manifest.json",
        manifest_sha256=digest(OUT/"archive_manifest.json"),validation=REL+"/archive_validation.json",
        includes_all_scientific_outputs_and_code=True,includes_frozen_first_event_caches=True,
        individual_human_trial_records_included=False,new_Wang_runs=0,source_base_commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=CHECKOUT,text=True).strip())
    write(CHECKOUT/"research/CONV3_INPUT_STUDIES_20261120.json",record)
    write(CHECKOUT/"research/CURRENT_CONV3_INPUT_STUDIES.json",record)
    (CHECKOUT/"README.md").open("a",encoding="utf-8").write("\n\n## Conv3 choice readouts and Poisson inputs — 2026-11-20\n\nThe complete [chat study archive]("+REL+"/README.md) includes nine studies, all neuron pools and weights, per-image readouts, figures, frozen Conv3 events, code, negative results and interpretation corrections. [Persian review]("+REL+"/REVIEW_FA.txt); [current index](research/CURRENT_CONV3_INPUT_STUDIES.json). Only Poisson is selected; native Wang calibration for these readouts remains pending.\n")
    for name,message in (("EXPERIMENT_LOG.txt","Archived all nine Conv3 selection, human-choice, direct-Pearson, Softmax, bias, current/behavior and Poisson comparison studies with full data/code and later readout-mismatch corrections. Poisson-only is selected; direct-Pearson Poisson comparison and native Wang calibration remain pending."),
        ("CODE_CHANGELOG.txt","Added the immutable chat study archive, complete byte-identical scientific outputs and source, 90,000-neuron activity caches, relative-path NumPy readout access, portable archive verification and current study index; original runtime/model/policy code unchanged.")):
        with (CHECKOUT/"research"/name).open("a",encoding="utf-8") as f:f.write("\n2026-11-20 | "+message+" See "+REL+"/README.md.\n")
    write(HERE/"build_receipt.json",dict(status="prepared",package=str(OUT),files=len(files),bytes=sum(p["bytes"] for p in files),
        studies=9,source_files=len(copied),metric_rows=len(rows),manifest_sha256=digest(OUT/"archive_manifest.json")))
    print(json.dumps(read(HERE/"build_receipt.json")),flush=True)


def np_isfinite(value):
    import math
    return math.isfinite(value)


if __name__=="__main__":main()
