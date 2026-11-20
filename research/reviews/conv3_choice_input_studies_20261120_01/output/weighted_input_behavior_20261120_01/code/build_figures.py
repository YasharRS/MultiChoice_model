"""Vector scientific figures and a Persian report for direct input diagnostics."""
import csv
from hashlib import file_digest
from html import escape
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT/"output/weighted_input_behavior_20261120_01"
PDF_DIR = ROOT/"output/pdf/weighted_input_behavior_20261120_01"
LEVELS = np.array([68, 74, 80, 86, 92])
NOISE_COLORS = ["#8aafc2", "#649bb5", "#3f86a5", "#286c8b", "#174d68"]
HUMAN, SOFTMAX, LEADER, ENTROPY, LOW_GAP = "#243b4a", "#2d789e", "#819fa6", "#2b8a80", "#7c91ac"
FA = {"input_entropy": "عدم‌قطعیت خوانش ورودی", "low_absolute_AMPA_gap_s": "کم‌بودن فاصلهٔ مطلق جریان برنده و رقیب",
      "low_current_separation": "کم‌بودن فاصلهٔ نسبی جریان", "relative_current_margin": "فاصلهٔ نسبی جریان",
      "absolute_AMPA_gap_s": "فاصلهٔ مطلق جریان", "total_AMPA_area_s": "کل ورودی AMPA",
      "input_centroid_ms": "مرکز زمانی ورودی", "input_t50_ms": "زمان رسیدن به نصف ورودی",
      "true_class_relative_margin": "برتری نسبی گزینهٔ درست"}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def setup():
    fonts = [Path("C:/Windows/Fonts")/name for name in ("arial.ttf", "arialbd.ttf", "ariali.ttf", "arialbi.ttf")]
    for path in fonts:
        font_manager.fontManager.addfont(str(path))
    plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.labelsize": 9,
        "axes.titlesize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.linewidth": .6, "lines.linewidth": 1., "text.color": HUMAN,
        "axes.labelcolor": HUMAN, "xtick.color": "#405b6b", "ytick.color": "#405b6b",
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "savefig.facecolor": "white", "axes.unicode_minus": False})
    return [dict(path=str(path), sha256=digest(path)) for path in fonts]


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#9eb1bd")
    ax.tick_params(width=.6, length=3, labelsize=8)
    ax.grid(axis="y", color="#e1e9ee", linewidth=.45)
    ax.set_axisbelow(True)


def panel(ax, letter):
    ax.text(-.12, 1.06, letter, transform=ax.transAxes, fontsize=10.5, fontweight="bold")


def zscore(values):
    values = np.asarray(values, float)
    return (values-values.mean())/values.std(ddof=0)


def vector(table, key):
    return np.array([float(row[key]) for row in table])


def psychometric(ax, table, task, report, annotate=False):
    human, sem = vector(table, "human_accuracy")*100, vector(table, "human_accuracy_SEM")*100
    ax.errorbar(LEVELS, human, yerr=sem, color=HUMAN, marker="o", markersize=3,
                linewidth=1, elinewidth=.65, capsize=1.7, capthick=.65, zorder=3)
    ax.plot(LEVELS, vector(table, "softmax_p_correct")*100, color=SOFTMAX,
            marker="s", markersize=2.8, linewidth=1)
    ax.plot(LEVELS, vector(table, "input_leader_accuracy")*100, color=LEADER,
            marker="D", markersize=2.7, linewidth=1, linestyle="--")
    ax.axhline(100/len(report["classes"]), color="#c3ced6", linewidth=.65, linestyle=":")
    ax.set_xlim(66, 94)
    ax.set_xticks(LEVELS)
    ax.set_ylim(0, 103)
    ax.set_yticks([0, 50, 100])
    if annotate:
        ax.text(.045, .07, f"Shape r = {report['psychometric_noise_mean_Pearson_r']:.3f}\nMAE = {report['psychometric_noise_mean_MAE_pp']:.1f} pp",
                transform=ax.transAxes, fontsize=7.3, linespacing=1.35)


def input_figure(report):
    fig, axes = plt.subplots(2, 3, figsize=(173.8/25.4, 112/25.4))
    fig.subplots_adjust(left=.11, right=.985, bottom=.195, top=.85, wspace=.52, hspace=.68)
    handles = [Line2D([], [], color=color, linewidth=1, label=f"{noise}%") for color, noise in zip(NOISE_COLORS, LEVELS)]
    fig.legend(handles=handles, title="Image noise", title_fontsize=8.5, fontsize=8,
               loc="upper center", bbox_to_anchor=(.55, .995), ncol=5, frameon=False,
               handlelength=1.8, columnspacing=1.6)
    for row, task in enumerate(("3class", "4class")):
        with np.load(OUT/task/"weighted_inputs.npz", allow_pickle=False) as z:
            time_ms = z["time_ms"]
            inputs = z["mean_target_rival_AMPA"]*1000
        limit = inputs.max()*1.08
        difference = inputs[:, :, 0]-inputs[:, :, 1]
        for c in range(3):
            ax = axes[row, c]
            style(ax)
            values = inputs[:, :, c] if c < 2 else difference
            for li, color in enumerate(NOISE_COLORS):
                ax.plot(time_ms, values[li], color=color, linewidth=1)
            ax.axvspan(500, 550, color="#f3f6f8", linewidth=0, zorder=-1)
            ax.axvline(500, color="#b7c5ce", linestyle=":", linewidth=.6)
            ax.set_xlim(0, 550)
            ax.set_xticks([0, 250, 500])
            if c < 2:
                ax.set_ylim(0, limit)
            else:
                ax.axhline(0, color="#a3b4be", linewidth=.6)
                lo, hi = min(0., difference.min()), max(0., difference.max())
                pad = (hi-lo)*.12
                ax.set_ylim(lo-pad, hi+pad)
            ax.set_title(["Target-option input", "Strongest-rival input", "Target minus rival"][c], pad=8)
            if c == 0:
                ax.set_ylabel(f"{len(report['tasks'][task]['classes'])} classes\nAMPA drive (x 10^-3)")
            if row == 1:
                ax.set_xlabel("Time from input onset (ms)")
            panel(ax, chr(65+row*3+c))
    fig.text(.11, .055, "All images at each noise; the rival pool is fixed per image by its integrated input.", fontsize=7.2)
    fig.text(.11, .019, "Expected isolated AMPA, not pA; tau = 2 ms. Thirty visual bins span 500 ms; gray region is decay.", fontsize=7.2)
    return fig


def overlap_figure(report):
    fig, axes = plt.subplots(2, 3, figsize=(173.8/25.4, 118/25.4))
    fig.subplots_adjust(left=.10, right=.985, bottom=.19, top=.80, wspace=.57, hspace=.67)
    handles = [Line2D([], [], color=HUMAN, marker="o", markersize=3, linewidth=1, label="Human mean +/- SEM"),
               Line2D([], [], color=SOFTMAX, marker="s", markersize=3, linewidth=1, label="Softmax p(correct)"),
               Line2D([], [], color=LEADER, marker="D", markersize=3, linewidth=1, linestyle="--", label="Largest-input accuracy"),
               Line2D([], [], color=ENTROPY, marker="^", markersize=3, linewidth=1, linestyle="--", label="Input entropy"),
               Line2D([], [], color=LOW_GAP, marker="v", markersize=3, linewidth=1, linestyle=":", label="Low absolute current gap")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.55, .995), ncol=3,
               frameon=False, fontsize=7.3, columnspacing=1.3, handlelength=2)
    for row, task in enumerate(("3class", "4class")):
        table = rows(OUT/task/"psychometric_and_chronometric_by_noise.csv")
        info = report["tasks"][task]
        for c in range(3):
            ax = axes[row, c]
            style(ax)
            panel(ax, chr(65+row*3+c))
            ax.set_xlim(66, 94)
            ax.set_xticks(LEVELS)
            if row == 1:
                ax.set_xlabel("Noise (%)")
            if c == 0:
                psychometric(ax, table, task, info, annotate=True)
                ax.set_ylabel(f"{len(info['classes'])} classes\nCorrect (%)")
                ax.set_title("Psychometric", pad=8)
                continue
            endpoint = "DT" if c == 1 else "RT"
            observed = vector(table, f"human_{endpoint}_s")
            sem = vector(table, f"human_{endpoint}_SEM_s")/observed.std(ddof=0)
            human_z = zscore(observed)
            ax.errorbar(LEVELS, human_z, yerr=sem, color=HUMAN, marker="o", markersize=3,
                        linewidth=1, elinewidth=.65, capsize=1.6, capthick=.65)
            plotted = [human_z-sem, human_z+sem]
            for feature, color, marker, line in (("input_entropy", ENTROPY, "^", "--"),
                                                  ("low_absolute_AMPA_gap_s", LOW_GAP, "v", ":")):
                values = zscore(vector(table, feature))
                plotted.append(values)
                ax.plot(LEVELS, values, color=color, marker=marker, markersize=3, linewidth=1, linestyle=line)
            lo, hi = min(float(v.min()) for v in plotted), max(float(v.max()) for v in plotted)
            ax.set_ylim(lo-.35, hi+.35)
            ax.set_ylabel("Standardized shape (z)")
            ax.set_title(f"{endpoint} shape overlap", pad=8)
    fig.text(.10, .052, "Timing panels: each five-noise curve is standardized separately; input proxies are not predicted times.", fontsize=7.1)
    fig.text(.10, .017, "No time fit or Wang run. Psychometric p(correct), largest-input accuracy, and human correctness are distinct.", fontsize=7.1)
    return fig


def class_figure(report):
    fig, axes = plt.subplots(2, 4, figsize=(173.8/25.4, 109/25.4))
    fig.subplots_adjust(left=.09, right=.985, bottom=.19, top=.91, wspace=.40, hspace=.65)
    letter = 0
    for row, task in enumerate(("3class", "4class")):
        info = report["tasks"][task]
        table = rows(OUT/task/"by_class_and_noise.csv")
        for c, name in enumerate(info["classes"]):
            ax = axes[row, c]
            style(ax)
            own = [cell for cell in table if cell["class_name"] == name]
            psychometric(ax, own, task, info)
            ax.set_title(name.capitalize(), pad=8)
            if c == 0:
                ax.set_ylabel(f"{len(info['classes'])} classes\nCorrect (%)")
            if row == 1:
                ax.set_xlabel("Noise (%)")
            panel(ax, chr(65+letter))
            letter += 1
    ax = axes[0, 3]
    ax.set_axis_off()
    handles = [Line2D([], [], color=HUMAN, marker="o", markersize=3, label="Human +/- SEM"),
               Line2D([], [], color=SOFTMAX, marker="s", markersize=3, label="Softmax p(correct)"),
               Line2D([], [], color=LEADER, marker="D", markersize=3, linestyle="--", label="Largest input")]
    ax.legend(handles=handles, loc="upper left", frameon=False, fontsize=7.3, labelspacing=1.)
    ax.text(.02, .42, "36 images / class / noise\n20 participants / task\nWeights fixed; bias = 0", fontsize=7.2,
            transform=ax.transAxes, linespacing=1.5, va="top")
    fig.text(.09, .043, "All 540 and 720 images; human points weight participants equally. Dashed horizontal line: chance.", fontsize=7.1)
    fig.text(.09, .012, "Softmax curves are the frozen statistical readout, not choices from a simulated recurrent circuit.", fontsize=7.1)
    return fig


def timing_figure(report):
    fig, axes = plt.subplots(2, 3, figsize=(173.8/25.4, 118/25.4))
    fig.subplots_adjust(left=.10, right=.985, bottom=.19, top=.86, wspace=.58, hspace=.65)
    handles = [Line2D([], [], marker="o", linestyle="none", color=color, markersize=4, label=f"{noise}%")
               for color, noise in zip(NOISE_COLORS, LEVELS)]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.55, .995), ncol=5,
               frameon=False, fontsize=8, title="Image noise", title_fontsize=8.5)
    for row, task in enumerate(("3class", "4class")):
        info = report["tasks"][task]
        table = rows(OUT/task/"psychometric_and_chronometric_by_noise.csv")
        with np.load(OUT/task/"weighted_inputs.npz", allow_pickle=False) as z:
            entropy, noise = z["input_entropy"], z["noise"]
            dt, rt = z["human_DT_s"], z["human_RT_s"]
        for c in range(3):
            ax = axes[row, c]
            style(ax)
            panel(ax, chr(65+row*3+c))
            if c == 0:
                for endpoint, color, marker, line in (("DT", HUMAN, "o", "-"), ("RT", "#748996", "s", "--")):
                    ax.errorbar(LEVELS, vector(table, f"human_{endpoint}_s"), yerr=vector(table, f"human_{endpoint}_SEM_s"),
                                color=color, marker=marker, markersize=3, linewidth=1, linestyle=line,
                                capsize=1.5, elinewidth=.65, label=endpoint)
                ax.set_xticks(LEVELS)
                ax.set_xlim(66, 94)
                ax.set_ylabel(f"{len(info['classes'])} classes\nHuman time (s)")
                ax.set_title("Observed chronometric", pad=8)
                ax.legend(loc="center left", fontsize=7.2, frameon=False, handlelength=1.8)
                if row == 1:
                    ax.set_xlabel("Noise (%)")
                continue
            endpoint, observed = ("DT", dt) if c == 1 else ("RT", rt)
            for level, color in zip(LEVELS/100, NOISE_COLORS):
                use = noise == level
                ax.scatter(entropy[use], observed[use], color=color, s=7, alpha=.22, linewidths=0, rasterized=False)
                ax.scatter(entropy[use].mean(), observed[use].mean(), color=color, s=24,
                           edgecolors="white", linewidths=.65, zorder=4, rasterized=False)
            association = next(item for item in info["current_time_associations"]
                               if item["feature"] == "input_entropy" and item["endpoint"] == endpoint)
            ax.text(.045, .94, f"r(all) = {association['Pearson_r']:.3f}\nr(within) = {association['within_class_noise_Pearson_r']:.3f}",
                    transform=ax.transAxes, va="top", fontsize=7.3, linespacing=1.4,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=.86, pad=2))
            ax.set_xlabel("Input entropy (normalized)")
            ax.set_ylabel(f"Human {endpoint} (s)")
            ax.set_title(f"{endpoint} vs input uncertainty", pad=8)
            ax.margins(x=.06, y=.10)
    fig.text(.10, .053, "Each small point is one image averaged over available people; large points are noise means.", fontsize=7.2)
    fig.text(.10, .017, "Within = demeaned within true class x noise. All retained observations; no timing prediction or new exclusion.", fontsize=7.1)
    return fig


def html_report(report):
    summary, timing, feature_rows = [], [], []
    for task, info in report["tasks"].items():
        summary.append(f"<tr><td>{'سه‌کلاسه' if task=='3class' else 'چهارکلاسه'}</td><td>{info['images']}</td><td>{info['full_choice_probability_Pearson_r']:.3f}</td><td>{info['psychometric_noise_mean_Pearson_r']:.3f}</td><td>{info['psychometric_noise_mean_MAE_pp']:.2f}</td><td>{100*info['agreement_with_human_choices']:.1f}٪</td></tr>")
        for endpoint in ("DT", "RT"):
            item = next(row for row in info["current_time_associations"] if row["feature"] == "input_entropy" and row["endpoint"] == endpoint)
            timing.append(f"<tr><td>{task}</td><td>{endpoint}</td><td>{item['Pearson_r']:.3f}</td><td>{item['within_class_noise_Pearson_r']:.3f}</td><td>{item['noise_mean_shape_Pearson_r']:.3f}</td></tr>")
        for name in ("input_entropy", "low_absolute_AMPA_gap_s", "low_current_separation", "input_centroid_ms"):
            pair = [next(row for row in info["current_time_associations"] if row["feature"] == name and row["endpoint"] == endpoint) for endpoint in ("DT", "RT")]
            feature_rows.append(f"<tr><td>{task}</td><td>{FA[name]}</td><td>{pair[0]['Pearson_r']:.3f}</td><td>{pair[1]['Pearson_r']:.3f}</td><td>{pair[0]['within_class_noise_Pearson_r']:.3f}</td><td>{pair[1]['within_class_noise_Pearson_r']:.3f}</td></tr>")
    text = """<!doctype html><html lang="fa" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>جریان‌های وزن‌دار و همپوشانی با رفتار</title><style>body{font-family:Arial,sans-serif;background:#f4f7f9;color:#243b4a;line-height:1.95;margin:0}main{max-width:1130px;margin:24px auto;padding:28px;background:white;border:1px solid #dce5eb;border-radius:10px}h1{font-size:24px;margin:0}h2{font-size:19px;margin-top:30px}p{margin:10px 0}.note{background:#edf5f6;border-right:4px solid #2b8a80;padding:12px 16px}.muted{color:#5b7382;font-size:13px}img{width:100%;height:auto}table{width:100%;border-collapse:collapse;font-size:13px;margin:14px 0}th,td{padding:8px;border-bottom:1px solid #dce5eb;text-align:center}th{background:#edf3f6}a{color:#236e90}details{border:1px solid #dce5eb;border-radius:6px;padding:12px;margin:14px 0}summary{cursor:pointer;font-weight:bold}@media(max-width:750px){main{margin:0;padding:15px}table{font-size:10px}th,td{padding:4px}}</style>
<main><h1>جریان‌های وزن‌دار چقدر با رفتار همپوشانی دارند؟</h1><p class="muted">۲۰ نوامبر ۲۰۲۶ | همان نسخهٔ وزن‌دار مشترک بین نویزها و بدون بایاس | تمام ۱۲۶۰ تصویر | ۲۰ نفر در هر تست</p>
<div class="note">طبق درخواست، مقایسه مستقیم از روی ورودی‌هاست. مدار Wang اجرا نشد و هیچ مدل زمانی برازش نشد. همپوشانی زمانی، شباهت شکل و ارتباط شاخص‌های ورودی با زمان مشاهده‌شدهٔ انسان است.</div>
<h2>نتیجهٔ انتخاب و سایکومتریک</h2><table><thead><tr><th>تست</th><th>تصویر</th><th>r احتمال انتخاب؛ همهٔ تصویر×گزینه‌ها</th><th>r شکل سایکومتریک؛ ۵ نویز</th><th>اختلاف سایکومتریک؛ واحد درصد</th><th>توافق بیشترین ورودی با انتخاب انسان</th></tr></thead><tbody>"""+"".join(summary)+"""</tbody></table>
<p>شکل سایکومتریک نزدیک است، اما احتمال پاسخ درستِ Softmax در نویزهای کم پایین‌تر از انسان است. همبستگی بالا به معنی یکسان‌بودن سطح منحنی‌ها نیست. «احتمال پاسخ درست» با «دقت انتخاب قطعیِ بیشترین ورودی» دو کمیت متفاوت‌اند و هر دو در نمودار نشان داده شده‌اند.</p>
<h2>۱. جریان‌های ورودی و جدایی گزینهٔ درست از رقیب</h2><img src="input_currents.png" alt="جریان گزینه درست و رقیب و اختلافشان در پنج نویز">
<p>برای هر تصویر همهٔ گروه‌های گزینه‌ها خوانده شدند؛ برچسب درست فقط برای خلاصه‌سازی و ارزیابی استفاده شد. رقیب هر تصویر، گزینهٔ نادرستی با بیشترین ورودیِ انتگرال‌گرفته‌شده است و در طول زمان عوض نمی‌شود. هر منحنی میانگین همهٔ تصاویر همان نویز است.</p>
<h2>۲. همپوشانی سایکومتریک و شکل کرونومتریک</h2><img src="behavior_overlap.png" alt="همپوشانی منحنی انتخاب و شاخصهای ورودی با زمان انسان">
<p>در پنل‌های زمانی، هر منحنیِ پنج‌نقطه‌ای جداگانه به z-score تبدیل شده تا فقط شکل مقایسه شود. این تبدیل، پیش‌بینی DT یا RT و برازش مقیاس زمانی نیست. آنتروپی، عدم‌قطعیت احتمال‌های Softmax حاصل از ورودی است. شاخص «فاصلهٔ مطلق کم» برابر منفیِ اختلاف انتگرال جریان برنده و رقیب دوم است؛ هیچ تقسیم بر کل جریان در آن انجام نشده است.</p>
<h2>۳. سایکومتریک هر کلاس</h2><img src="class_psychometrics.png" alt="سایکومتریک هفت کلاس">
<p>خط تیرهٔ افقی، شانس است. خطاهای انسانی SEM میان ۲۰ شرکت‌کننده‌اند. در هر کلاس و نویز ۳۶ تصویر وجود دارد. مدل همان مدل ثابتِ برازش‌شده فقط بر انتخاب‌هاست؛ هیچ بازبرازش برای این شکل انجام نشده است.</p>
<h2>۴. زمان‌های واقعی و ارتباط تصویر به تصویر</h2><img src="timing_associations.png" alt="زمانهای مشاهده شده انسان و ارتباط تصویر به تصویر با عدمقطعیت ورودی">
<table><thead><tr><th>تست</th><th>زمان</th><th>r آنتروپی با زمان؛ همهٔ تصاویر</th><th>r درون کلاس×نویز</th><th>r شکل میانگین پنج نویز</th></tr></thead><tbody>"""+"".join(timing)+"""</tbody></table>
<p>شکل میانگین‌ها قوی‌تر از رابطهٔ تصویر به تصویر است. ارتباط آنتروپی با زمان پس از کم‌کردن میانگین هر کلاس×نویز هم باقی می‌ماند. این رابطه توصیفیِ همین مجموعهٔ تصاویر است؛ نورون‌ها و وزن‌ها قبلاً با انتخاب‌های انسانی همین تصاویر برازش شده بودند، اما زمان‌ها در آن آموزش استفاده نشده‌اند.</p>
<details><summary>مقایسهٔ شاخص‌های مختلف جریان</summary><table><thead><tr><th>تست</th><th>شاخص</th><th>r با DT</th><th>r با RT</th><th>r با DT درون کلاس×نویز</th><th>r با RT درون کلاس×نویز</th></tr></thead><tbody>"""+"".join(feature_rows)+"""</tbody></table><p>فاصلهٔ نسبی بر کل جریان تقسیم می‌شود و با فاصلهٔ مطلق یکسان نیست؛ این نرمال‌سازی می‌تواند روند میان نویزها را عوض کند. هر دو شاخص گزارش شده‌اند.</p></details>
<details><summary>ساخت جریان و واحدها</summary><p>اسپایک‌های نخستینِ منتخب با همان وزن‌های مثبت جمع شدند؛ وزن‌ها، نورون‌ها و بایاس صفر ثابت ماندند. هیچ تقسیم بر تعداد نورون گروه اعمال نشد. مجموع وزن‌های فعال هر بازه بر مدت آن بازه تقسیم شد تا نرخ معادل ساخته شود؛ بهرهٔ مشترک ۱ است و از رفتار برازش نشده است.</p><p>۳۰ بازهٔ ترتیبی Conv3 روی پنجرهٔ ۵۰۰ میلی‌ثانیه نگاشت شدند. این یک نگاشت زمانی صریح است و زمان فیزیولوژیک اندازه‌گیری‌شدهٔ Conv3 نیست. امید AMPA با ثابت زمانی ۲ ms و جهش ۰٫۰۸۴ محاسبه شد و تا ۵۰ ms پس از قطع ورودی برای انتگرال بررسی شد. این رسانایی نرمال‌شدهٔ معادل است، نه جریان غشایی برحسب pA و نه نمونهٔ تصادفی گاوسی–پواسون.</p></details>
<details><summary>داده، کد و اندازهٔ شکل‌ها</summary><p>دادهٔ رفتاری همان DT3+C1 تأییدشده است. تمام ۱۰۷۸۵ و ۱۴۳۲۴ ردیف معتبر انتخاب/DT/RT استفاده شدند و هیچ حذف تازه یا تغییر مقدار انجام نشد. همسانی شناسهٔ تصویر، کلاس، نویز و شمارهٔ نمونه بررسی شد. پیکسل‌های تصادفی نویزِ نمایش تاریخی انسان مستقلاً بازسازی نشده‌اند.</p><p>هر چهار شکل عرض نهایی ۱۷۳٫۸ mm دارند. ارتفاع‌ها به‌ترتیب ۱۱۲، ۱۱۸، ۱۰۹ و ۱۱۸ mm هستند. فونت Arial، عنوان محور ۹ pt، اعداد ۸ pt، حروف پنل ۱۰٫۵ pt و خطوط اصلی حدود ۱ pt هستند. فایل‌های SVG با متن قابل‌ویرایش و PNG با ۵۰۰ dpi کنار PDF برداری موجودند.</p><p><a href="weighted_currents_and_behavior.pdf">PDF چهارصفحه‌ای</a> · <a href="current_time_associations.csv">تمام همبستگی‌های زمانی</a> · <a href="3class/psychometric_and_chronometric_by_noise.csv">میانگین‌های سه‌کلاسه</a> · <a href="4class/psychometric_and_chronometric_by_noise.csv">میانگین‌های چهارکلاسه</a> · <a href="report.json">گزارش عددی</a></p></details></main></html>"""
    (OUT/"report_fa.html").write_text(text, encoding="utf-8")


def main():
    report = read(OUT/"report.json")
    fonts = setup()
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    definitions = [("input_currents", input_figure, 112), ("behavior_overlap", overlap_figure, 118),
                   ("class_psychometrics", class_figure, 109), ("timing_associations", timing_figure, 118)]
    pdf_path = PDF_DIR/"weighted_currents_and_behavior.pdf"
    specs = []
    with PdfPages(pdf_path, metadata=dict(Title="Weighted Conv3 inputs and human behavior", Author="Research project")) as pdf:
        for page, (name, builder, height) in enumerate(definitions, 1):
            fig = builder(report)
            pdf.savefig(fig, facecolor="white")
            fig.savefig(OUT/f"{name}.svg", facecolor="white")
            fig.savefig(OUT/f"{name}.png", dpi=500, facecolor="white")
            specs.append(dict(name=name, page=page, width_mm=173.8, height_mm=height))
            plt.close(fig)
    shutil.copy2(pdf_path, OUT/pdf_path.name)
    html_report(report)
    specification = dict(figures=specs, intended_final_width_mm=173.8,
        font_family="Arial", actual_fonts=fonts, axis_title_pt=9, tick_labels_pt=8,
        panel_letters_pt=10.5, main_curves_pt=1, minimum_text_pt=7.1,
        raster_dpi=500, pdf=str(pdf_path), pdf_sha256=digest(pdf_path),
        figure_code_sha256=digest(Path(__file__)),
        caveat="Chronometric overlays compare standardized observed and input-proxy shapes; no predicted DT/RT or Wang output.")
    (OUT/"figure_specification.json").write_text(json.dumps(specification, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(dict(status="figures_created", pdf=str(pdf_path), figures=specs)), flush=True)


if __name__ == "__main__":
    main()
