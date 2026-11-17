"""Display six independently defined saved preprocessing methods for each task.

Reads aggregate saved results only. Does not create masks, fit, or simulate.
"""
from argparse import ArgumentParser
import hashlib
import importlib.util
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
import numpy as np


HELPER_SHA256 = 'ee076afd96df29bad6207ddda190657ea2788b0780ce38761c27bd5bcd3fe333'
DEFAULT_HELPER = Path('C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project/output/human_preprocessing_threeway_20261117_01/numbered_display/plot_numbered.py')
METHODS = [
    ('1', 'Roshan_C_only', 'غربال اطمینان به روش روشن'),
    ('2', 'invalid_C_endpoint_only', 'حذف فقط اطمینان نامعتبر'),
    ('3', 'DT_trigger_whole_trial', 'حذف کل ترایال با زمان تصمیم'),
    ('4', 'RT_trigger_whole_trial', 'حذف کل ترایال با زمان واکنش'),
    ('5', 'invalid_choice_whole_trial', 'حذف کل ترایال با انتخاب نامعتبر'),
    ('6', 'invalid_C_whole_trial', 'حذف کل ترایال با اطمینان نامعتبر'),
]
FIELDS = [
    ('accuracy', 'accuracy_percent', 100, 'دقت انتخاب', '%', (0, 100)),
    ('DT', 'DT_ms', 1000, 'زمان تصمیم', 'ms', None),
    ('C', 'C', 1, 'اطمینان', '0–100', (0, 100)),
]
COLORS = dict(raw='#9aa2ad', processed='#146dad', model='#193e3a')
NOISE = np.array([68, 74, 80, 86, 92])


def require(condition, message):
    if not condition:
        raise ValueError(message)


def pin(path):
    path = Path(path)
    payload = path.read_bytes()
    return dict(path=str(path.resolve()), sha256=hashlib.sha256(payload).hexdigest(), bytes=len(payload))


def values(data, k, name):
    result = np.asarray(data, dtype=float)
    require(result.shape == (k, 5) and np.isfinite(result).all(), f'Invalid saved curve: {name}')
    return result.mean(axis=0)


def render(task, data, output, fa, font):
    info = data['tasks'][task]
    k, raw = len(info['classes']), info['raw']
    require(set(info['methods']) == {str(i) for i in range(1, 7)}, 'Expected six distinct methods')
    require(info['repeat_ids'] == [0, 1, 2] and info['confidence_map']['unchanged'] is True,
            'Expected frozen native R3 with unchanged confidence map')
    fig = plt.figure(figsize=(24, 13))
    outer = fig.add_gridspec(2, 3, left=.035, right=.985, top=.825, bottom=.145,
                            hspace=.18, wspace=.09)
    points = {}
    # The DT scale is identical in all six cards within a task.
    dt_values = [values(raw['human']['DT'], k, 'raw DT') * 1000]
    for method in info['methods'].values():
        dt_values.extend([values(method['human']['DT'], k, 'processed DT') * 1000,
                          values(method['model']['candidate']['DT_ms'], k, 'model DT')])
    dt_min, dt_max = np.min(dt_values), np.max(dt_values)
    dt_limits = (np.floor((dt_min - 35) / 25) * 25, np.ceil((dt_max + 35) / 25) * 25)
    for pos, (number, name, title) in enumerate(METHODS):
        method = info['methods'][number]
        require(method['method_number'] == int(number) and method['method_name'] == name,
                'Saved numbered method identity differs')
        row, column = divmod(pos, 3)
        cell = outer[row, column]
        box = cell.get_position(fig)
        fig.add_artist(FancyBboxPatch((box.x0 - .007, box.y0 - .003), box.width + .014, box.height + .006,
                       transform=fig.transFigure, boxstyle='round,pad=.004',
                       facecolor='#f7fafc', edgecolor='#d1dbe4', linewidth=1.1, zorder=-1))
        inner = cell.subgridspec(3, 3, height_ratios=(.75, 3.6, 1.0), hspace=.24, wspace=.30)
        header = fig.add_subplot(inner[0, :]); header.set_axis_off()
        header.text(.035, .56, number, ha='center', va='center', fontsize=15, color='white',
                    bbox=dict(boxstyle='circle,pad=.35', facecolor=COLORS['processed'], edgecolor='none'))
        header.text(.55, .55, fa(title), fontproperties=font, fontsize=15,
                    ha='center', va='center', color='#213243')
        points[number] = dict(method_name=name, removed_whole_trials=method['removed_whole_trials'],
                              identical_to_raw=method['identical_to_raw'], curves={})
        for j, (human_field, model_field, scale, metric_title, unit, limits) in enumerate(FIELDS):
            ax = fig.add_subplot(inner[1, j])
            raw_y = values(raw['human'][human_field], k, 'raw ' + human_field) * scale
            human_y = values(method['human'][human_field], k, 'processed ' + human_field) * scale
            model_y = values(method['model']['candidate'][model_field], k, 'native ' + model_field)
            if number in ('2', '5', '6'):
                require(method['removed_whole_trials'] == 0 and method['identical_to_raw'] is True
                        and np.array_equal(raw_y, human_y), 'Zero-exclusion method differs from raw')
            ax.plot(NOISE, raw_y, color=COLORS['raw'], linestyle='--', marker='o',
                    markerfacecolor='white', markersize=5.5, linewidth=2.3, zorder=3)
            ax.plot(NOISE, human_y, color=COLORS['processed'], linestyle='-', marker='o',
                    markersize=3.2, linewidth=1.8, zorder=4)
            ax.plot(NOISE, model_y, color=COLORS['model'], linestyle=':', marker='D',
                    markersize=3.6, linewidth=2.0, zorder=2)
            ax.set_title(fa(metric_title), fontproperties=font, fontsize=12, pad=8)
            ax.set(xlim=(66, 94), xticks=NOISE, ylim=limits or dt_limits)
            ax.set_xlabel('Noise (%)', fontsize=8.5, labelpad=3)
            ax.set_ylabel(unit, fontsize=9, labelpad=3)
            ax.tick_params(labelsize=8.5, color='#a9b5c0')
            ax.grid(axis='y', alpha=.22, linewidth=.65)
            ax.spines[['top', 'right']].set_visible(False)
            ax.spines[['left', 'bottom']].set_color('#a9b5c0')
            points[number]['curves'][human_field] = dict(raw_human=raw_y.tolist(),
                processed_human=human_y.tolist(), fixed_native_candidate=model_y.tolist())
        footer = fig.add_subplot(inner[2, :]); footer.set_axis_off()
        if number == '1':
            original_images = raw['images_by_endpoint']['C']
            removed_images = original_images - method['images_by_endpoint']['C']
            detail = f'C images excluded: {removed_images}/{original_images}  |  Whole trials removed: 0'
            note = 'فقط اطمینان غربال شده و مدل همان تصاویر باقی مانده را دارد'
            points[number]['C_images_excluded'] = removed_images
        else:
            detail = f"Whole trials removed: {method['removed_whole_trials']}/{raw['retained_rows']:,}"
            if number == '2':
                detail = 'Invalid C values excluded: 0  |  Whole trials removed: 0'
            note = ('حذف صفر و نتایج کاملا یکسان با داده خام' if number in ('2', '5', '6')
                    else 'حذف کل ترایال تنها بر اساس محرک همین روش')
        footer.text(.5, .70, detail, fontsize=10.2, ha='center', va='center', color='#435464')
        footer.text(.5, .16, fa(note), fontproperties=font, fontsize=10.3,
                    ha='center', va='center', color=COLORS['processed'])
    fig.text(.985, .974, fa('شش روش متفاوت پاکسازی داده های انسان'), fontproperties=font,
             fontsize=25, ha='right', va='center', color='#213243')
    fig.text(.035, .974, f"{info['name']}  |  {k} choices", fontsize=24, weight='bold',
             ha='left', va='center', color='#213243')
    fig.text(.51, .932, fa('هر کارت یک روش مستقل است و همه روش ها روی همان شرکت کنندگان مقایسه شده اند'),
             fontproperties=font, fontsize=13, ha='center', color='#536577')
    handles = [
        Line2D([], [], color=COLORS['raw'], linestyle='--', marker='o', markerfacecolor='white',
               linewidth=2.3, label=fa('داده خام انسان')),
        Line2D([], [], color=COLORS['processed'], linestyle='-', marker='o', linewidth=1.8,
               label=fa('انسان پس از اجرای همین روش')),
        Line2D([], [], color=COLORS['model'], linestyle=':', marker='D', linewidth=2.0,
               label=fa('مدل ونگ ثابت')),
    ]
    fig.legend(handles=handles, prop=font, loc='upper center', bbox_to_anchor=(.51, .903),
               ncol=3, frameon=False, handlelength=3.6, columnspacing=5)
    fig.text(.5, .080, fa('مدل دوباره برازش نشده است و فقط میانگین کلاس ها نمایش داده می شود'),
             fontproperties=font, fontsize=12, ha='center', color='#435464')
    fig.text(.5, .045, fa('حذف ترکیبی با چند محرک در این شش روش قرار ندارد و برای زمان واکنش مدل پیش بینی ساخته نشده است'),
             fontproperties=font, fontsize=11, ha='center', color='#536577')
    fig.savefig(output, dpi=150, facecolor='white')
    plt.close(fig)
    return points


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--report', type=Path, required=True)
    cli.add_argument('--output-dir', type=Path, required=True)
    cli.add_argument('--text-helper', type=Path, default=DEFAULT_HELPER)
    args = cli.parse_args()
    require(pin(args.text_helper)['sha256'] == HELPER_SHA256, 'Persian text helper hash changed')
    spec = importlib.util.spec_from_file_location('frozen_Persian_text_helper', args.text_helper)
    helper = importlib.util.module_from_spec(spec); spec.loader.exec_module(helper)
    report_pin = pin(args.report)
    data = json.loads(args.report.read_bytes())
    require(data['schema'] == 'six_independent_preprocessing_methods_comparison_v1', 'Unexpected saved report')
    require(all(data[key] == 0 for key in ('new_model_fits', 'new_native_paths', 'new_observer_fits')),
            'Expected frozen native comparison')
    output_paths = {task: args.output_dir / f"{data['tasks'][task]['name']}_six_methods.png"
                    for task in ('3class', '4class')}
    receipt = args.output_dir / 'display_receipt.json'
    require(not receipt.exists() and all(not p.exists() for p in output_paths.values()),
            'Use fresh display output paths; existing artifacts are preserved')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10})
    font = FontProperties(fname='C:/Windows/Fonts/tahoma.ttf')
    figures = {}
    for task, output in output_paths.items():
        points = render(task, data, output, helper.fa, font)
        figures[task] = dict(figure=pin(output), plotted_methods=points)
        print(str(output.resolve()))
    require(pin(args.report) == report_pin, 'Report changed while plotting')
    result = dict(schema='six_different_preprocessing_methods_two_task_figures_v1',
                  report=report_pin, code=pin(Path(__file__)), text_helper=pin(args.text_helper),
                  figures=figures, plotted_policy_numbers=[1, 2, 3, 4, 5, 6],
                  separate_OR_union_control_plotted=False, new_masks=0, new_fits=0,
                  point_estimates_only=True, class_pooling='Equal weight to each class',
                  native_RT_invented=False)
    with receipt.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False); stream.write('\n')
    print(str(receipt.resolve()))


if __name__ == '__main__':
    main()
