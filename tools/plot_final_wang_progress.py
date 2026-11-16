"""Plot measured R1 optimization costs and independent R10 reference stopping margins."""

from argparse import ArgumentParser
import csv
from datetime import datetime, timezone
import math
from pathlib import Path

from tools.propose_final_wang_fit import bind, checked, measurement_circuit, read, require, save


TASKS = {'3class': ('t11', 540, 10800), '4class': ('W0', 720, 14400)}
ENDPOINTS = (
    ('Choice distribution', 'choice_jsd', 'choice_jsd'),
    ('Accuracy', 'accuracy_mae', 'accuracy'),
    ('Decision time', 'DT_mean_mae_s', 'DT'),
    ('Confidence', 'C_mean_mae', 'C'),
)


def collect(study):
    archive_ref = bind(study/'additive_DT_C_archive_scores_01'/'search_inputs.json')
    archive = checked(archive_ref)
    objective = archive['objective_registration']
    checked(objective)
    result = dict(objective=objective, archive=archive_ref, tasks={})
    for task, (label, images, observations) in TASKS.items():
        initial, live, rejected = [], {}, {}
        reference = None
        for row in archive['tasks'][task]['measurements']:
            receipt = row['score']
            score = checked(receipt)
            require(score['task'] == task and score['repeats'] == 1 and score['registration'] == objective
                    and score['actual_native_objective'] is True and math.isfinite(score['J']),
                    'A rescored archive row does not match the objective')
            is_reference = 'candidate' not in score['arms']
            point = dict(J=score['J'], score=receipt, reference=is_reference,
                         promotion_eligible=score['eligible_for_promotion'])
            initial.append(point)
            if is_reference:
                require(reference is None, 'The archive reference must be unique')
                reference = point
        require(reference is not None, 'Expected the archived R1 reference')

        for path in sorted(study.glob('*/feedback_*/feedback.json')):
            feedback = read(path)
            if (feedback['task'] != task or feedback['archive_replay'] is not False
                    or feedback['objective'] != objective):
                continue
            for receipt in feedback['newly_received_real_costs']:
                score = checked(receipt)
                bank = checked(score['bank'])
                require(score['repeats'] == 1 and score['task'] == task and score['registration'] == objective
                        and score['actual_native_objective'] is True and score['complete_coverage'] is True
                        and bank['native_controls_eligible'] is True and bank['native_data_paths'] == images,
                        'A live value must be a verified full-corpus R1 result')
                terminal = checked(bank['terminal'])
                state = terminal['jobs'][bank['job']]
                observed = state.get('checked_at', '') or bind(path)['path']
                point = dict(J=score['J'], score=receipt, ref=bank['ref'], reference=False,
                             observed=observed, promotion_eligible=score['eligible_for_promotion'])
                key = tuple(sorted(measurement_circuit(score).items()))
                previous = live.setdefault(key, point)
                require(previous['J'] == point['J'] and previous['ref'] == point['ref'],
                        'Conflicting measurements for the same native circuit')
            for unavailable in feedback['unusable_results']:
                if 'bank' in unavailable:
                    bank = checked(unavailable['bank'])
                    if bank['status'] == 'verified' and bank['native_controls_eligible'] is False:
                        rejected[bank['ref']] = unavailable['bank']

        baseline = bind(study/f'additive_DT_C_{label}_R10_baseline_01.json')
        r10 = checked(baseline)
        require(r10['task'] == task and r10['repeats'] == 10 and r10['registration'] == objective
                and r10['original_observations'] == observations, 'The R10 reference belongs to another study')
        metrics = r10['arms']['reference']['metrics']
        ratios = {title: metrics[metric]/r10['margins'][margin] for title, metric, margin in ENDPOINTS}
        result['tasks'][task] = dict(label=label, images=images, observations=observations,
            archive=initial, reference_R1=reference, confirmed_live_R1=sorted(live.values(), key=lambda p: p['observed']),
            excluded_by_native_controls=rejected, reference_R10=baseline, reference_R10_margin_ratios=ratios,
            reference_R10_J=r10['arms']['reference']['objective']['J'])
    return result


def render(data, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    navy, muted, blue, gold = '#142B45', '#66788B', '#237A80', '#B95023'
    light, grid = '#F2F7FA', '#DCE6EC'
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'text.color': navy,
                         'axes.labelcolor': navy, 'xtick.color': muted, 'ytick.color': muted})
    fig = plt.figure(figsize=(12.6, 7.45), facecolor='white')
    axes = fig.subplots(2, 2, gridspec_kw={'width_ratios': [1.48, 1]})
    fig.subplots_adjust(left=.074, right=.96, top=.79, bottom=.185, wspace=.44, hspace=.82)
    fig.text(.073, .93, 'Wang optimization progress', fontsize=26, fontweight='bold')
    fig.text(.075, .879, 'Measured GPU costs  /  additive decision time and frozen confidence',
             fontsize=12, color=muted)

    all_j = [point['J'] for task in data['tasks'].values()
             for point in (*task['archive'], *task['confirmed_live_R1'])]
    ymin, ymax = min(all_j)-.035, max(all_j)+.055
    max_live = max(1, max(len(task['confirmed_live_R1']) for task in data['tasks'].values()))
    max_archive = max(len(task['archive']) for task in data['tasks'].values())
    max_ratio = max(max(task['reference_R10_margin_ratios'].values()) for task in data['tasks'].values())
    for (left, right), task in zip(axes, data['tasks'].values(), strict=True):
        archive, live = task['archive'], task['confirmed_live_R1']
        count = len(archive)
        ref = task['reference_R1']['J']
        left.set_title(f"{task['label']}  /  {task['images']} images", loc='left', fontsize=14, fontweight='bold', pad=15)
        left.set(xlim=(.45, max_archive+max_live+1.0), ylim=(ymin, ymax), ylabel='Objective J  ↓',
                 xlabel='Archive index, then live R1 score order')
        left.axvspan(count+.5, max_archive+max_live+1.0, color=light, zorder=0)
        left.grid(axis='y', color=grid, linewidth=.7)
        left.axhline(ref, color=navy, linewidth=1.25, linestyle=(0,(4,3)), zorder=2)
        left.scatter(range(1,count+1), [p['J'] for p in archive], s=30, color='#AAB9C5', zorder=3)
        where = next(i for i, p in enumerate(archive,1) if p['reference'])
        left.scatter([where], [ref], marker='D', color=navy, s=53, zorder=4)
        for i, point in enumerate(live,count+1):
            left.scatter([i], [point['J']], marker='o', s=80,
                         color=blue if point['promotion_eligible'] else gold,
                         edgecolors='white', linewidths=1, zorder=5)
            if i == count+len(live):
                left.annotate(f"{point['J']:.3f}", (i, point['J']), xytext=(2,-17), textcoords='offset points',
                              fontsize=9, ha='center', color=navy, zorder=6)
        left.text(.99, .95, f'{len(live)} live R1 scored', transform=left.transAxes,
                  va='top', ha='right', color=muted, fontsize=9)
        left.set_xticks(sorted({1, 3, 5, 7, 9, count, *range(count+1,count+len(live)+1)}))
        left.yaxis.set_major_locator(MaxNLocator(5))

        right.set_title('R10 reference errors vs. human margins', loc='left', fontsize=12, fontweight='bold', pad=16)
        ratios = task['reference_R10_margin_ratios']
        labels, values = list(ratios), list(ratios.values())
        right.axvspan(0, 1, color=light, zorder=0)
        right.axvline(1, color=navy, linestyle=(0,(4,3)), linewidth=1.25, zorder=2)
        right.barh(labels, values, color=[blue if value<=1 else gold for value in values], height=.54, zorder=3)
        right.invert_yaxis()
        right.set(xlim=(0, max(4.65,max_ratio+.48)), xlabel='Error ÷ registered human margin  (target ≤ 1)')
        right.tick_params(axis='y', length=0, labelsize=9)
        for y, value in enumerate(values):
            inside = .52 <= value <= 1
            right.text(value-.07 if inside else value+.10, y, f'{value:.2f}×',
                       color='white' if inside else navy, ha='right' if inside else 'left', va='center', fontsize=9)
        for ax in (left, right):
            for side in ('top','right','left'):
                ax.spines[side].set_visible(False)
            ax.spines['bottom'].set_color(grid)

    fig.legend(handles=[
        Line2D([0],[0], marker='D', color=navy, linestyle='none', label='Matched R1 reference', markersize=6),
        Line2D([0],[0], marker='o', color='#AAB9C5', linestyle='none', label='Rescored archive', markersize=6),
        Line2D([0],[0], marker='o', color=gold, linestyle='none', label='Live R1 fails selection safeguards', markersize=7),
        Line2D([0],[0], marker='o', color=blue, linestyle='none', label='Live R1 improves under safeguards', markersize=7),
    ], loc='lower center', bbox_to_anchor=(.5,.076), ncol=4, frameon=False, fontsize=9, handletextpad=.35)
    fig.text(.075,.047,'Queued or failed-control runs have no J point. R1 costs and R10 reference ratios are separate.',
             fontsize=9, color=muted)
    fig.savefig(output/'optimize_progress.png', dpi=180)
    fig.savefig(output/'optimize_progress.pdf')
    plt.close(fig)


def run(study, output):
    data = collect(study.resolve())
    output.mkdir(exist_ok=False)
    render(data, output)
    table = output/'measured_R1_costs.csv'
    with table.open('x', encoding='utf-8', newline='') as handle:
        rows = csv.writer(handle)
        rows.writerow(['task', 'index', 'stage', 'J', 'reference', 'promotion_eligible', 'score_sha256'])
        for task, details in data['tasks'].items():
            index = 0
            for stage, points in (('archive', details['archive']),('live_R1', details['confirmed_live_R1'])):
                for point in points:
                    index += 1
                    rows.writerow([task,index,stage,point['J'],point['reference'],
                                   point['promotion_eligible'],point['score']['sha256']])
    return save(output/'report.json', dict(data, created=datetime.now(timezone.utc).isoformat(),
                png=bind(output/'optimize_progress.png'), pdf=bind(output/'optimize_progress.pdf'), csv=bind(table)))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(run(args.study, args.output))
