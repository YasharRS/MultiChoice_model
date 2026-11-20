"""Final-size vector figures and a Persian report for the input-only comparison."""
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
from scipy.special import softmax

from compare_inputs import rectified_moments
from input_generator import SECONDS, TICK_EDGES, WIDTHS

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT/"output/poisson_input_comparison_20261120_01"
PDF_DIR = ROOT/"output/pdf/poisson_input_comparison_20261120_01"
TASKS = ("3class", "4class")
MODES = ("poisson_only", "gaussian_poisson", "mean_matched_poisson")
COLORS = {"poisson_only": "#2d789e", "gaussian_poisson": "#258b7f", "mean_matched_poisson": "#8797a4"}
NAMES = {"poisson_only": "Poisson only", "gaussian_poisson": "Gaussian + Poisson", "mean_matched_poisson": "Mean-matched Poisson"}
FA = {"poisson_only": "فقط پواسون", "gaussian_poisson": "گاوسی + پواسون", "mean_matched_poisson": "کنترل پواسونی با میانگین همسان"}
HUMAN = "#243b4a"
LEVELS = np.array([68, 74, 80, 86, 92])


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2)+"\n", encoding="utf-8")


def rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def csv_write(path, data):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def archive(path):
    with np.load(path, allow_pickle=False) as z:
        return {key: z[key] for key in z.files}


def setup():
    fonts = [Path("C:/Windows/Fonts")/name for name in ("arial.ttf", "arialbd.ttf", "ariali.ttf", "arialbi.ttf")]
    for path in fonts:
        font_manager.fontManager.addfont(str(path))
    plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.labelsize": 9,
        "axes.titlesize": 8.3, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.linewidth": .6, "lines.linewidth": 1., "text.color": HUMAN,
        "axes.labelcolor": HUMAN, "xtick.color": "#405b6b", "ytick.color": "#405b6b",
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "savefig.facecolor": "white", "axes.unicode_minus": False})
    return [dict(path=str(path), sha256=digest(path)) for path in fonts]


def style(ax, letter):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#9eb1bd")
    ax.tick_params(width=.6, length=3, labelsize=8)
    ax.grid(axis="y", color="#e1e9ee", linewidth=.45)
    ax.set_axisbelow(True)
    ax.text(-.22, 1.08, letter, transform=ax.transAxes, fontsize=10.5, fontweight="bold")


def handles(matched=True):
    return [Line2D([], [], color=COLORS[mode], linewidth=1, linestyle="--" if mode == MODES[2] else "-",
                   label=NAMES[mode]) for mode in MODES[:3 if matched else 2]]


def summary(info, mode, gain=1., population=None):
    if population is None:
        population = info["native_population_size"]
    return next(row for row in info["summaries"] if row["mode"] == mode and row["mu0"] == gain and row["population_size"] == population)


def expected_trace(events, gaussian=False):
    rates = events/SECONDS[None, :, None]
    if gaussian:
        rates = np.stack([rectified_moments(rate, event.sum(1) > 0)[0] for rate, event in zip(rates, events)])
    average = rates.mean((0, 2))
    schedule = np.zeros(6000)
    schedule[TICK_EDGES[0]:TICK_EDGES[-1]] = np.repeat(average, WIDTHS)
    trace = np.zeros(6001)
    for tick in range(6000):
        trace[tick+1] = .95*trace[tick]+.084*schedule[tick]*.0001
    return np.arange(6001)*.1, trace*1000


def current_figure(reports):
    fig, axes = plt.subplots(2, 3, figsize=(173.8/25.4, 121/25.4))
    fig.subplots_adjust(left=.105, right=.985, bottom=.19, top=.85, wspace=.64, hspace=.70)
    fig.legend(handles=handles(), loc="upper center", bbox_to_anchor=(.54, .995), ncol=3,
               frameon=False, fontsize=7.7, handlelength=1.8, columnspacing=1.3)
    for row, task in enumerate(TASKS):
        info = reports[task]
        capsule = archive(OUT/"handoff"/task/"input_capsule.npz")
        example = archive(OUT/task/"example_external_inputs.npz")
        events = capsule["weighted_first_event_by_bin"]
        winner = int(events[int(example["image_index"])].sum(0).argmax())
        for col in range(3):
            style(axes[row, col], chr(65+row*3+col))
        ax = axes[row, 0]
        for mode in MODES[:2]:
            t, g = expected_trace(events, mode == MODES[1])
            ax.plot(t, g, color=COLORS[mode], linewidth=1)
        drift = info["audits"]["1.0"]["rectification_expected_mean_increase_fraction"]*100
        ax.text(.97, .87, f"Mean dose +{drift:.1f}%", transform=ax.transAxes, ha="right", fontsize=7.3)
        ax.set_title("All-image mean input", pad=8)
        ax.set_ylabel(f"{len(info['classes'])} classes\nAMPA drive (x 10^-3)")
        ax = axes[row, 1]
        for mode in MODES[:2]:
            ax.fill_between(example["time_ms"], example[mode+"_q05"][:, winner]*1000,
                            example[mode+"_q95"][:, winner]*1000, color=COLORS[mode], alpha=.14, linewidth=0)
            ax.plot(example["time_ms"], example[mode+"_mean"][:, winner]*1000, color=COLORS[mode], linewidth=1)
        ax.set_title(f"Example: {info['classes'][winner]} pool\nM = {info['native_population_size']}; 64 repeats", pad=7)
        ax.set_ylabel("AMPA drive (x 10^-3)")
        for col in (0, 1):
            ax = axes[row, col]
            ax.set_xlim(0, 600)
            ax.set_xticks([0, 300, 600])
            ax.set_ylim(bottom=0)
            ax.axvline(50, color="#b8c6ce", linestyle=":", linewidth=.6)
            ax.axvline(550, color="#b8c6ce", linestyle=":", linewidth=.6)
            if row == 1:
                ax.set_xlabel("Time from trial onset (ms)")
        ax = axes[row, 2]
        gains = [.25, .5, 1., 2., 4.]
        gain_data = {gain: archive(OUT/task/f"mu0_{gain:g}_statistics.npz") for gain in gains}
        for mode in MODES:
            ss = [summary(info, mode, gain) for gain in gains]
            errors = []
            for gain in gains:
                data = gain_data[gain]
                block_r = [np.corrcoef(block.ravel(), data["human_choice_fraction"].ravel())[0, 1]
                           for block in data[f"M{info['native_population_size']}_{mode}_block_softmax"]]
                errors.append(np.std(block_r, ddof=1)/np.sqrt(8))
            ax.errorbar(gains, [s["mean_stochastic_softmax_r"] for s in ss], yerr=errors,
                color=COLORS[mode], marker="o", markersize=2.6, linewidth=1, capsize=1.4, elinewidth=.6,
                linestyle="--" if mode == MODES[2] else "-")
        ax.set_xscale("log", base=2)
        ax.set_xticks(gains, ["0.25", "0.5", "1", "2", "4"])
        ax.axvline(1, color="#b8c6ce", linestyle=":", linewidth=.7)
        ax.set_ylabel("Stochastic Softmax r")
        ax.set_title("Gain sensitivity", pad=8)
        ax.set_ylim((.90, .93) if row == 0 else (.935, .96))
        if row == 1:
            ax.set_xlabel("Shared gain mu0")
    fig.text(.105, .057, "Isolated external AMPA: population mean, not pA. Dashed vertical lines mark the 50-550 ms input window.", fontsize=7.1)
    fig.text(.105, .025, "Example bands: 5th-95th percentiles. Right: mean stochastic Softmax vs human choices; no Wang decisions.", fontsize=7.1)
    return fig


def behavior_figure(reports):
    fig, axes = plt.subplots(2, 3, figsize=(173.8/25.4, 121/25.4))
    fig.subplots_adjust(left=.13, right=.985, bottom=.19, top=.82, wspace=.64, hspace=.74)
    legend = [Line2D([], [], color=HUMAN, marker="o", markersize=3, linewidth=1, label="Human +/- SEM")]+handles()
    fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(.55, .995), ncol=2,
               frameon=False, fontsize=7.7, handlelength=1.9, columnspacing=1.6)
    for row, task in enumerate(TASKS):
        info = reports[task]
        population = info["native_population_size"]
        table = rows(OUT/task/"by_noise.csv")
        human = rows(ROOT/"output/weighted_input_behavior_20261120_01"/task/"psychometric_and_chronometric_by_noise.csv")
        for col in range(3):
            ax = axes[row, col]
            style(ax, chr(65+row*3+col))
            ax.set_xlim(66, 94)
            ax.set_xticks(LEVELS)
            if row == 1:
                ax.set_xlabel("Image noise (%)")
        ax = axes[row, 0]
        ax.errorbar(LEVELS, [float(r["human_accuracy"])*100 for r in human],
            yerr=[float(r["human_accuracy_SEM"])*100 for r in human], color=HUMAN,
            marker="o", markersize=3, linewidth=1, elinewidth=.65, capsize=1.5)
        selected = {}
        for size in (1, population):
            for mode in MODES:
                selected[size, mode] = sorted([r for r in table if float(r["mu0"]) == 1 and int(r["population_size"]) == size and r["mode"] == mode], key=lambda r: int(r["noise_percent"]))
        for mode in MODES:
            ax.plot(LEVELS, [float(r["input_leading_correct_probability"])*100 for r in selected[population, mode]],
                color=COLORS[mode], marker="o", markersize=2.7, linewidth=1, linestyle="--" if mode == MODES[2] else "-")
        ax.axhline(100/len(info["classes"]), color="#c3ced6", linewidth=.65, linestyle=":")
        ax.set_ylim(0, 103)
        ax.set_yticks([0, 50, 100])
        ax.set_ylabel(f"{len(info['classes'])} classes\nCorrect input\nleader (%)")
        ax.set_title("Psychometric input proxy", pad=8)
        ax = axes[row, 1]
        drift = np.array([float(r["theoretical_per_neuron_count_mean"]) for r in selected[population, MODES[1]]])/np.array([float(r["theoretical_per_neuron_count_mean"]) for r in selected[population, MODES[0]]])-1
        ax.plot(LEVELS, drift*100, color=COLORS[MODES[1]], marker="o", markersize=3, linewidth=1)
        ax.set_ylim(bottom=0)
        ax.set_ylabel("Mean input\nincrease (%)")
        ax.set_title("Effect of clipping at zero", pad=8)
        ax = axes[row, 2]
        all_ratios = []
        for size, marker, line in ((1, "s", ":"), (population, "o", "-")):
            ratio = np.array([float(r["theoretical_per_neuron_count_variance"]) for r in selected[size, MODES[1]]])/np.array([float(r["theoretical_per_neuron_count_variance"]) for r in selected[size, MODES[2]]])
            all_ratios.extend(ratio)
            ax.plot(LEVELS, ratio, color=COLORS[MODES[1]] if size > 1 else "#75899a", marker=marker,
                markersize=3, linewidth=1, linestyle=line, label=f"M = {size}")
        ax.set_yscale("log")
        ticks = [v for v in (1, 2, 5, 10, 20, 50) if v <= max(all_ratios)*1.25]
        ax.set_yticks(ticks, [str(v) for v in ticks])
        ax.set_yticks([], minor=True)
        ax.set_ylim(.88, max(all_ratios)*1.3)
        ax.axhline(1, color="#b8c6ce", linewidth=.6)
        ax.set_ylabel("Count variance ratio\nGaussian / matched")
        ax.set_title("Added rate-noise variance", pad=8)
        ax.legend(fontsize=7.2, frameon=False, loc="center left", handlelength=1.5)
    fig.text(.105, .057, "mu0 = 1; sigma = 4 Hz. Shared option-rate fluctuations are renewed each visual bin; afferent spikes are independent.", fontsize=7.1)
    fig.text(.105, .025, "Variance is for the per-neuron population-mean count. Mean-matched Poisson isolates the effect of rate fluctuations.", fontsize=7.1)
    return fig


def raster_figure(reports):
    fig, axes = plt.subplots(2, 2, figsize=(173.8/25.4, 111/25.4))
    fig.subplots_adjust(left=.105, right=.985, bottom=.24, top=.89, wspace=.29, hspace=.65)
    pool_colors = {"cow": "#258b7f", "dog": "#397da0", "horse": "#84909b", "car": "#3e637a", "cup": "#739bb0", "pear": "#829b77"}
    for row, task in enumerate(TASKS):
        data = archive(OUT/task/"example_external_inputs.npz")
        classes = data["classes"].tolist()
        for col, mode in enumerate(MODES[:2]):
            ax = axes[row, col]
            style(ax, chr(65+row*2+col))
            ax.grid(False)
            times, cells = data[mode+"_raster_time_ms"], data[mode+"_raster_afferent"]
            for index, name in enumerate(classes):
                keep = cells//8 == index
                ax.plot(times[keep], cells[keep], linestyle="none", marker="|", markersize=3.1,
                        markeredgewidth=.7, color=pool_colors[name])
                if index:
                    ax.axhline(index*8-.5, color="#dbe3e8", linewidth=.5)
            ax.set_xlim(0, 600)
            ax.set_xticks([0, 150, 300, 450, 600])
            ax.set_ylim(-1, len(classes)*8)
            ax.set_yticks(np.arange(len(classes))*8+3.5, classes)
            ax.set_ylabel(f"{len(classes)} classes\n8 afferents per option")
            ax.set_title(NAMES[mode], pad=8)
            ax.axvline(50, color="#9aaebc", linestyle=":", linewidth=.65)
            ax.axvline(550, color="#9aaebc", linestyle=":", linewidth=.65)
            if row == 1:
                ax.set_xlabel("Time from trial onset (ms)")
    fig.text(.105, .096, "External sensory afferents only; these are not Wang neuron spikes. Same event uniforms couple the two examples.", fontsize=7.1)
    for row, task in enumerate(TASKS):
        info = reports[task]
        fig.text(.105, .059-row*.032,
            f"{len(info['classes'])} classes: {info['example_image']['source_id']}, 92% noise; selected by median input margin, without human choices.", fontsize=7.1)
    return fig


def build_report(reports, numeric):
    primary, secondary, timings, gains, quality = [], [], [], [], []
    for task in TASKS:
        info = reports[task]
        size = info["native_population_size"]
        for mode in MODES:
            row = summary(info, mode)
            primary.append(f"<tr><td>{len(info['classes'])}</td><td>{FA[mode]}</td><td>{row['mean_stochastic_softmax_r']:.6f}</td><td>{row['mean_stochastic_softmax_Brier']:.6f}</td><td>{row['input_leading_frequency_r']:.6f}</td><td>{row['input_leading_frequency_Brier']:.6f}</td><td>{row['deterministic_input_winner_retention']*100:.2f}٪</td></tr>")
            timings.append(f"<tr><td>{len(info['classes'])}</td><td>{FA[mode]}</td><td>{row['entropy_DT_image_r']:.4f}</td><td>{row['entropy_RT_image_r']:.4f}</td><td>{row['entropy_DT_within_class_noise_r']:.4f}</td><td>{row['entropy_RT_within_class_noise_r']:.4f}</td></tr>")
        for gain in sorted(info["mu0_values"]):
            ss = [summary(info, mode, gain) for mode in MODES]
            gains.append(f"<tr><td>{len(info['classes'])}</td><td>{gain:g}</td>"+"".join(f"<td>{s['input_leading_frequency_r']:.5f}</td>" for s in ss)+f"<td>{info['audits'][str(gain)]['rectification_expected_mean_increase_fraction']*100:.2f}٪</td></tr>")
        task_numeric = numeric[task]
        secondary.append(f"<li><b>{len(info['classes'])} کلاس:</b> افزایش میانگین کل ورودی {task_numeric['mean_dose_increase_percent']:.2f}٪؛ واریانس گاوسی نسبت به پواسون با میانگین همسان برای M={size} برابر {task_numeric['population_extra_variance_ratio']:.2f} و برای M=1 برابر {task_numeric['single_extra_variance_ratio']:.3f} است. بیشترین احتمال اسپایک در یک گام در نمونه‌های اصلی {task_numeric['maximum_tick_probability']:.4f} است.</li>")
        quality.append(f"<li>{len(info['classes'])} کلاس: {info['images']} تصویر، ۴۰۹۶ تکرار برای هر تصویر در بهرهٔ اصلی؛ بیشینهٔ اختلاف همبستگی بین دو نیمهٔ تکرارها در سه روش جمعیتی {task_numeric['max_population_half_r_difference']:.6f}؛ نسبت واریانس تجربی به نظری در همهٔ شرایط {task_numeric['min_variance_theory_ratio']:.5f} تا {task_numeric['max_variance_theory_ratio']:.5f}.</li>")
    html = """<!doctype html><html lang="fa" dir="rtl"><meta charset="utf-8"><title>مقایسهٔ ورودی پواسونی</title>
<style>body{font:16px/1.9 Arial,sans-serif;color:#243b4a;background:#eef3f6;margin:0}main{max-width:1120px;margin:24px auto;background:white;padding:30px;border-radius:10px}h1{font-size:25px}h2{font-size:20px;margin-top:32px}p{margin:12px 0}table{border-collapse:collapse;width:100%;font-size:14px}th,td{border:1px solid #dbe4ea;padding:7px;text-align:center}th{background:#edf4f6}img{display:block;width:100%;height:auto;margin:15px auto}.note{background:#edf6f5;border-right:4px solid #258b7f;padding:12px 18px}a{color:#2d789e}code,.eq{direction:ltr;unicode-bidi:embed}small{font-size:13px}</style><main>
<h1>فقط پواسون یا گاوسی + پواسون؟</h1>
<p>همهٔ ۵۴۰ تصویر سه‌کلاسه و ۷۲۰ تصویر چهارکلاسه، همان نورون‌های Conv3 و وزن‌های مثبتِ ثابت و بایاس صفر، بدون آموزش جدید و بدون اجرای ونگ. همهٔ گروه‌های گزینه‌ها هم‌زمان خوانده می‌شوند؛ گروه یا وزن جداگانه بر اساس نویز انتخاب نمی‌شود.</p>
<div class="note"><b>نتیجهٔ عملی:</b> برای حفظ خوانش Softmax قبلی، «فقط پواسون» خط پایهٔ مناسب‌تری است: همبستگی قبلی تقریباً حفظ می‌شود و Brier کمتر است. گاوسی فرکانس برنده‌شدنِ ورودی را به توزیع انتخاب انسان نزدیک‌تر می‌کند، اما این معیار خروجی تصمیم ونگ نیست. بستهٔ هر دو حالت برای آزمون بعدی آماده است؛ از این آزمایش نمی‌توان دربارهٔ برتری رفتاریِ ونگ یا بهرهٔ نهایی آن نتیجه گرفت.</div>
<h2>طراحی مقایسه</h2>
<p>هر تصویر ۳۰ بازهٔ دیداری در پنجرهٔ ۵۰ تا ۵۵۰ میلی‌ثانیه دارد. نرخ پایه در هر بازه برابر مجموع رویدادهای نورون‌های منتخب، با وزن‌های قبلی، تقسیم بر مدت همان بازه و ضرب در بهرهٔ مشترک است. مدت بازه‌ها روی ساعت ۰٫۱ میلی‌ثانیه ۱۶٫۶ یا ۱۶٫۷ میلی‌ثانیه است. بهرهٔ اصلی <code>mu0=1</code> و انحراف معیار گاوسی <code>sigma=4 Hz</code>، پس از اعمال بهره، است؛ برای همهٔ کلاس‌ها و نویزها یکسان.</p>
<p class="eq">A: r = mu0 × weighted_events / bin_seconds<br>B: lambda = max(0, r + 4 Hz × z), z ~ N(0,1)<br>C: lambda = E[max(0, r + 4 Hz × z)]</p>
<p>در B برای هر تصویر، تکرار، گزینه و بازه یک نمونهٔ مستقل گاوسی گرفته می‌شود و نرخ بین تمام نورون‌های جمعیت همان گزینه مشترک است. اسپایک‌های نورون‌ها، مشروط به این نرخ، مستقل‌اند. نمونهٔ گاوسی هر گام ۰٫۱ میلی‌ثانیه تجدید نمی‌شود. بازه‌ای که همهٔ گزینه‌های آن ورودی دیداری صفر دارند، در هر دو روش صفر می‌ماند؛ پیش و پس از پنجرهٔ محرک نیز ورودی حسی صفر است. پس‌زمینهٔ مدار جداگانه است.</p>
<p>نمونه‌گیری اسپایک دقیقاً با ساعت گسستهٔ ورودی بومی بررسی شده است: احتمال هر نورون در هر گام <code>lambda × 0.0001</code> است. جمع روی M نورون و W گام از <code>Binomial(M×W, lambda×dt)</code> نمونه می‌شود، سپس بر M تقسیم می‌شود. این راه، آمار جمعیت را بدون ساخت شبکه تولید می‌کند. برای سه‌کلاسه M=360 و برای چهارکلاسه M=480 است؛ M=1 کنترل تشخیصی است. نویز گاوسی مشترک جمعیتی با افزایش M حذف نمی‌شود.</p>
<h2>همبستگی با انتخاب‌های انسانی: دو تعریف متفاوت</h2>
<p><b>خوانش Softmax:</b> در هر تکرار، Softmax مجموع شمارش اسپایک به‌ازای هر نورون تقسیم بر mu0 گرفته می‌شود و سپس احتمال‌ها روی تکرارها میانگین می‌شوند. همبستگی روی همهٔ جفت‌های تصویر×گزینه با فراوانی انتخاب انسان محاسبه شده است. این تعریف، مقایسه با خوانش آموزش‌دیدهٔ قبلی را ممکن می‌کند؛ همبستگی مرجع بدون نمونه‌گیری ۰٫۹۲۵۳۷۳ و ۰٫۹۵۴۲۸۶ بود.</p>
<p><b>فراوانی برندهٔ جریان:</b> در هر تکرار گزینه‌ای که بیشترین شمارش کل/مساحت ورودی را دارد برنده است؛ تساوی‌ها یکنواخت تقسیم می‌شوند. فراوانی این برنده‌ها با انتخاب انسان مقایسه می‌شود. هیچ رقابت بازگشتی، آستانهٔ تصمیم یا زمان تصمیمِ ونگ در آن وجود ندارد. این دو معیار را نباید با هم جایگزین کرد. Brier مجموع خطای مربعی احتمال گزینه‌ها در هر تصویر است؛ کمتر بهتر است.</p>
<table><tr><th>کلاس</th><th>روش</th><th>r خوانش Softmax</th><th>Brier Softmax</th><th>r فراوانی برندهٔ جریان</th><th>Brier برندهٔ جریان</th><th>حفظ برندهٔ قطعی قبلی</th></tr>"""+"".join(primary)+"""</table>
<h2>گاوسی فقط واریانس اضافه نمی‌کند</h2><p>صفرکردن نرخ‌های منفی میانگین را بالا می‌برد. کنترل C نرخ قطعی را دقیقاً برابر میانگین گاوسیِ صفرشده می‌گذارد و فقط اسپایک پواسونی تولید می‌کند. بنابراین مقایسهٔ B با C اثر نوسان گاوسی را در میانگین یکسان جدا می‌کند؛ مقایسهٔ A و B اثر ترکیبی نوسان و افزایش میانگین است. میانگین و واریانس نظری از گشتاورهای دقیق نرمالِ صفرشده محاسبه و با نمونه‌گیری بررسی شده‌اند.</p><ul>"""+"".join(secondary)+"""</ul>
<img src="input_currents_and_gain.png" alt="جریان‌های ورودی و حساسیت به بهره">
<p><small>شکل ۱. میانگین جریان AMPA خارجی روی همهٔ تصاویر و گزینه‌ها؛ نمونهٔ جمعیتی با ناحیهٔ صدک ۵ تا ۹۵؛ و حساسیت خوانش Softmax به بهره. مرزهای عمودی پنجرهٔ محرک هستند. AMPA با پرش ۰٫۰۸۴ و ثابت زمانی ۲ میلی‌ثانیه ساخته شده است و جریان غشایی بر حسب pA نیست. نمونه‌های تصویری با فاصلهٔ میانهٔ ورودی در کلاس اول و نویز ۹۲٪ انتخاب شده‌اند، بدون استفاده از پاسخ انسان.</small></p>
<img src="behavior_and_variability.png" alt="پوشش سایکومتریک و تغییرات واریانس">
<p><small>شکل ۲. سایکومتریکِ فراوانی برندهٔ ورودی در کنار انسان؛ افزایش میانگین بر اثر صفرکردن؛ و نسبت واریانس گاوسی به پواسون با میانگین همسان. میانگین انسانی و SEM از تجمیع شرکت‌کنندگان همان دادهٔ DT3+C1 است. خط پواسونی کنترل بدون نوسان گاوسی است.</small></p>
<h2>حساسیت به قدرت ورودی</h2><p>چهار بهرهٔ دیگر برای هر تصویر با ۵۱۲ تکرار بررسی شد. sigma در همهٔ آن‌ها ۴ هرتز می‌ماند، بنابراین نسبت نویز به سیگنال و اثر صفرکردن تغییر می‌کند. بیشینهٔ این همبستگی‌ها یک تشخیص ورودی است؛ انتخاب بهرهٔ بهینهٔ ونگ یا برازش مستقل محسوب نمی‌شود.</p>
<table><tr><th>کلاس</th><th>mu0</th><th>r برنده؛ پواسون</th><th>r برنده؛ گاوسی</th><th>r برنده؛ میانگین همسان</th><th>افزایش میانگین گاوسی</th></tr>"""+"".join(gains)+"""</table>
<h2>رابطه با DT و RT</h2><p>صرفاً همبستگی عدم‌قطعیت خوانش Softmax با میانگین زمان انسانی هر تصویر محاسبه شد؛ هیچ زمان واکنش یا تصمیمی از جریان پیش‌بینی یا برازش نشده است. دو ستون آخر پس از کم‌کردن میانگین هر سلول کلاس×نویز هستند و روند مشترک کلاس و نویز را حذف می‌کنند.</p>
<table><tr><th>کلاس</th><th>روش</th><th>r با DT</th><th>r با RT</th><th>r با DT درون کلاس×نویز</th><th>r با RT درون کلاس×نویز</th></tr>"""+"".join(timings)+"""</table>
<img src="external_afferent_rasters.png" alt="رستر ورودی‌های حسی خارجی">
<p><small>شکل ۳. اسپایک ۸ ورودی خارجی در هر گزینه، برای همان نمونه‌ها و با اعداد تصادفی رخداد مشترک بین دو روش. این نقاط فعالیت نورون‌های ونگ نیستند.</small></p>
<h2>آمادگی بستهٔ ورودی ونگ</h2><p>آرایه‌های هر دو روش برای تک‌تک تصاویر با کلاس‌های واقعی پیکربندی و RateSchedule پروژه، در ۱۲۶ بستهٔ فیزیکی ۲۰تایی، بررسی شدند؛ هیچ شبکه‌ای ساخته یا اجرا نشد. شکل، ترتیب گزینه‌ها، واحد Hz، گام زمانی، شروع و پایان محرک، صفرماندن ورودی جمعیت غیرانتخابی و جای خالی، بازتولیدپذیری با جابه‌جایی بسته و تکرار، و یک‌بار اعمال‌شدن بهره/تبدیل زمانی درست است. دادهٔ انسانی در کپسول ورودی وجود ندارد.</p>
<p><b>نرخ‌های تحویلی از قبل Hz هستند:</b> مستقیم از مسیر <code>stimulus_rates_hz</code> استفاده شود؛ بهره، تقسیم بر مدت بازه یا جبران زمانی قدیمی دوباره اعمال نشود. نویز گاوسی دوباره در مدار اضافه نشود. هر نورون قطار پواسونی مستقل خود را دریافت کند. فایل نمونهٔ بستهٔ اول برای هر حالت و هر تکلیف، مولد همهٔ تصاویر و راهنما تحویل شده است.</p>
<p class="note">آمادگی تأییدشده مربوط به آمار، واحد، زمان‌بندی و قالب اتصال ورودی است. بهرهٔ mu0 برای دینامیک واقعی ونگ کالیبره نشده و کیفیت DT/RT خروجی مدار هنوز بررسی نشده است. نتایج همبستگی روی همان تصاویرِ برازش قبلی گزارش شده‌اند. تطبیق فرادادهٔ تصویر و پاسخ برقرار است؛ یکسان‌بودن پیکسل‌به‌پیکسل نویز تصادفی تاریخی انسان با تصاویر بازسازی‌شده مستقلاً اثبات نشده است.</p>
<h2>کنترل کیفیت و فایل‌ها</h2><ul>"""+"".join(quality)+"""</ul>
<p>فونت واقعی Arial در PDF برداری جاسازی شده و متن نسخهٔ SVG قابل ویرایش است. عرض نهایی هر شکل ۱۷۳٫۸ میلی‌متر، مطابق عرض قابل استفادهٔ مقاله است؛ ارتفاع‌ها ۱۲۱، ۱۲۱ و ۱۱۱ میلی‌مترند. PNGها در همین اندازه با ۵۰۰ dpi صادر شده‌اند.</p>
<p><a href="poisson_vs_gaussian_inputs.pdf">PDF برداری</a> · <a href="comparison_all_conditions.csv">تمام مقایسه‌ها</a> · <a href="by_noise_all_conditions.csv">جزئیات هر نویز</a> · <a href="handoff/README_FA.txt">راهنمای ارسال ورودی</a> · <a href="handoff/dry_run_compatibility.json">رسید سازگاری ورودی</a> · <a href="analysis_receipt.json">رسید عددی و منابع</a></p>
</main></html>"""
    (OUT/"report_fa.html").write_text(html, encoding="utf-8")


def main():
    reports = {task: read(OUT/task/"report.json") for task in TASKS}
    compatibility = read(OUT/"handoff/dry_run_compatibility.json")
    assert compatibility["status"] == "input_interface_ready"
    numeric, all_summary, all_noise = {}, [], []
    for task, info in reports.items():
        population = info["native_population_size"]
        ss = [summary(info, mode) for mode in MODES]
        singles = [summary(info, mode, population=1) for mode in MODES]
        numeric[task] = dict(mean_dose_increase_percent=info["audits"]["1.0"]["rectification_expected_mean_increase_fraction"]*100,
            population_extra_variance_ratio=ss[1]["expected_integrated_count_variance"]/ss[2]["expected_integrated_count_variance"],
            single_extra_variance_ratio=singles[1]["expected_integrated_count_variance"]/singles[2]["expected_integrated_count_variance"],
            maximum_tick_probability=info["audits"]["1.0"]["maximum_native_tick_probability"],
            max_population_half_r_difference=max(abs(s["MC_half_r_difference"]) for s in ss),
            min_variance_theory_ratio=min(s["pooled_variance_observed_over_theory"] for s in info["summaries"]),
            max_variance_theory_ratio=max(s["pooled_variance_observed_over_theory"] for s in info["summaries"]),
            largest_absolute_mean_theory_z=max(abs(s["mean_count_theory_z"]) for s in info["summaries"]))
        all_summary.extend(info["summaries"])
        all_noise.extend(rows(OUT/task/"by_noise.csv"))
    csv_write(OUT/"comparison_all_conditions.csv", all_summary)
    csv_write(OUT/"by_noise_all_conditions.csv", all_noise)
    write(OUT/"numeric_review.json", numeric)
    fonts = setup()
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    pdf = PDF_DIR/"poisson_vs_gaussian_inputs.pdf"
    specs = []
    with PdfPages(pdf, metadata={"Title": "Poisson and Gaussian-Poisson sensory inputs", "Author": "Input-only all-image comparison"}) as document:
        for name, height, maker in (("input_currents_and_gain", 121, current_figure),
                                     ("behavior_and_variability", 121, behavior_figure),
                                     ("external_afferent_rasters", 111, raster_figure)):
            fig = maker(reports)
            document.savefig(fig)
            fig.savefig(OUT/f"{name}.svg")
            fig.savefig(OUT/f"{name}.png", dpi=500)
            specs.append(dict(name=name, width_mm=173.8, height_mm=height, png_dpi=500))
            plt.close(fig)
    shutil.copy2(pdf, OUT/pdf.name)
    write(OUT/"figure_specification.json", dict(figures=specs, fonts=fonts, editable_vector_text=True,
        pdf=str(pdf), pdf_sha256=digest(pdf), figure_code_sha256=digest(Path(__file__)),
        axis_title_pt=9, tick_label_pt=8, panel_letter_pt=10.5, main_curve_width_pt=1, minimum_general_text_pt=7.1))
    build_report(reports, numeric)
    receipt = dict(status="numerical_and_interface_checks_passed", all_images=1260,
        primary_repeats_per_image=4096, sensitivity_repeats_per_image=512,
        Gaussian_sigma_hz=4, primary_mu0=1, exact_native_clock_ms=.1,
        paired_modes=True, empty_visual_bins_zero=True, new_model_fits=0,
        new_Wang_builds=0, new_Wang_runs=0, native_dynamics_tested=False,
        mu0_calibrated_for_Wang=False, numerical_review=numeric,
        source_reports={task: {"path": str(OUT/task/"report.json"), "sha256": digest(OUT/task/"report.json")} for task in TASKS},
        input_compatibility_sha256=digest(OUT/"handoff/dry_run_compatibility.json"),
        figure_specification_sha256=digest(OUT/"figure_specification.json"),
        interpretation="Softmax and largest-input frequency are separate input readouts; neither is a Wang decision or DT/RT prediction.")
    write(OUT/"analysis_receipt.json", receipt)
    print(json.dumps(dict(pdf=str(pdf), numeric=numeric, figures=specs)), flush=True)


if __name__ == "__main__":
    main()
