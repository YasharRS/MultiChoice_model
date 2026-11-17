"""Compare the full-corpus, independently reviewed v3 Wang R3 fits and reference."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from tools import plot_final_wang_error_bars as plots
from tools.audit_continuous_wang_resume_lineage import inventory
from tools.audit_t11_saved_r3_choices import TIER, read_candidate
from tools.control_final_wang_feedback import read_t11_certificate
from tools.propose_final_wang_fit import bind, checked, require, save
from tools.review_final_wang_hosted import digest


MODELS = {'3class': 't11', '4class': 'W0'}


def condition_points(score, arm, n):
    rows = score['arms'][arm]['conditions']
    np.testing.assert_array_equal([(row['noise_level'], row['label']) for row in rows],
                                  [(noise, label) for noise in plots.NOISES for label in range(n)])
    key = 'human' if arm == 'human' else 'model'
    point = [[100 * row[f'{key}_accuracy'], row[key]['DT'], row[key]['C']] for row in rows]
    return np.asarray(point).reshape(len(plots.NOISES), n, 3).transpose(1, 0, 2)


def series(point, draws):
    return dict(by_class=plots.intervals(point, draws),
                pooled=plots.intervals(point.mean(axis=0), draws.mean(axis=1)))


def compute(task, state, humans, objective, lock, previous, pooled):
    selected = state['tasks'][task]
    reviewed = checked(selected['independent'])
    lineage = checked(selected['continuation'])
    require(selected['status'] == 'independently_verified' and reviewed['kaggle_version'] == 3
            and reviewed['task'] == task and reviewed['whole_version_preserved'] is True
            and reviewed['local_objective_registration'] == objective
            and lineage['child_review'] == selected['independent']
            and lineage['status'] == 'verified_append_only_optimizer_and_native_evidence',
            'Use an independently verified, complete exact v3 snapshot')
    eligible = [row for row in reviewed['measured_reports'] if tuple(row['repeat_ids']) == TIER
                and row['actual_native_objective'] and row['complete_coverage'] and row['native_controls_eligible']]
    require(eligible, 'A complete scored three-repeat candidate is required')
    score = min(eligible, key=lambda row: row['J'])
    identity = digest(score['parameters'])
    spec, image_keys, target, _ = plots.additive.fixed.pooled_spec(pooled, task, humans)
    native = plots.additive.fixed.old
    reference_ref = spec['archived_baseline']
    if task == '3class':
        certificate_ref = state['inputs']['t11_reference']
        witness, certificate = read_t11_certificate(Path(certificate_ref['path']))
        require(witness == certificate_ref and certificate['repeats_per_image'] == 10,
                'The t11 reference certificate changed')
        reference_ref = certificate['endpoints']
    reference = native.reference_rows(spec, image_keys, task, len(TIER), reference_ref)
    store = inventory(reviewed['inventory'], task, reviewed['kaggle_ref'], 3)
    candidate, candidate_files = read_candidate(store, identity, reference)

    grid = plots.make_grid(humans[task], target.k)
    point, draws = plots.human_curves(grid, plots.DRAWS, plots.SEED)
    human_score = {'arms': {'human': score['arms']['reference']}}
    np.testing.assert_allclose(point, condition_points(human_score, 'human', target.k), rtol=0, atol=1e-9)
    curves = {'human': series(point, draws)}
    for name, endpoints in (('reference', reference), ('candidate', candidate)):
        values, states = plots.native_values(endpoints, grid, previous['tasks'][task]['calibration'],
                                            lock['tasks'][task]['DT']['offset_s'])
        point, draws, _, _ = plots.neural_curves(values, states, target.k, plots.DRAWS, plots.SEED + 1)
        np.testing.assert_allclose(point, condition_points(score, name, target.k), rtol=0, atol=1e-9)
        responses = np.eye(target.k + 2)[states].mean(axis=(0, 2)).transpose(1, 0, 2)
        expected = np.asarray([row['model_response'] for row in score['arms'][name]['conditions']])
        np.testing.assert_allclose(responses.reshape(expected.shape), expected, rtol=0, atol=1e-9)
        curves[name] = series(point, draws)
    return dict(classes=spec['classes'], curves=curves, images=len(image_keys), humans=len(grid['subjects']),
                observations=len(humans[task]), candidate=identity, candidate_J=score['J'], reference_J=score['reference_J'],
                reference_endpoints=reference_ref, candidate_repeat_files=candidate_files,
                review=selected['independent'], save_lineage=selected['continuation'],
                repeat_seed_count=len({record['native_seed'] for record in reference.values()}))


def plot(output, rows, title, stem, dt_limit):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(len(rows), 3, squeeze=False, figsize=(12.1, 1.55 + 2.27 * len(rows)), sharex=True)
    captions = {'human': 'Human', 'reference': 'Wang reference · 3 repeats', 'candidate': 'Best v3 candidate · 3 repeats'}
    for i, ((label, task, data), axes_row) in enumerate(zip(rows, axes, strict=True)):
        for m, ax in enumerate(axes_row):
            plots.row_plot(ax, data, captions, m)
            ax.lines[1].set_linestyle('--')
            ax.set_ylabel(plots.METRIC_LABELS[m], size=9)
            ax.set_xlabel('Gray-pixel noise (%)' if i == len(rows)-1 else '', size=9)
            ax.set_ylim(dt_limit if m == 1 else (0, 103))
            ax.tick_params(labelsize=9)
            if m == 0:
                ax.axhline(100 / int(task[0]), linestyle=':', color='#a0aab7', linewidth=1)
                ax.text(-.32, .5, label, fontsize=10, weight='bold', ha='center', va='center', rotation=90,
                        transform=ax.transAxes, color='#163349')
            if i == 0:
                ax.set_title(plots.PANEL_TITLES[m], size=12, weight='bold', pad=9)
    handles, names = axes[0, 0].get_legend_handles_labels()
    handles.append(Line2D([0], [0], color='#a0aab7', linestyle=':', linewidth=1))
    names.append('Chance, accuracy only')
    fig.suptitle(title, fontsize=17, weight='bold', y=.985)
    fig.legend(handles, names, loc='upper center', bbox_to_anchor=(.52, .945), frameon=False, ncols=4, fontsize=9)
    fig.text(.105, .018, '95% bootstrap intervals · Human: people and source images · Wang: three matched native repeat blocks\n'
                        'DT and confidence use the locked mappings. Wang means use unique decisions.',
             fontsize=8, color='#475569')
    fig.tight_layout(rect=(.047, .072, .997, .895), pad=.95, w_pad=1.5, h_pad=.65)
    result = plots.export(fig, output, stem)
    plt.close(fig)
    return result


def generate(finalizer, output):
    status_ref = bind(finalizer)
    state = checked(status_ref)
    handoff = checked(state['inputs']['handoff'])
    objective, lock, previous, pooled = plots.additive.open_lock(Path(handoff['objective']['path']))
    require(objective == handoff['objective'], 'Frozen objective changed')
    humans = plots.additive.fixed.old.trials(pooled['trials'])
    results = {task: compute(task, state, humans, objective, lock, previous, pooled) for task in MODELS}
    since = [np.asarray(arm['by_class'][field])[..., 1] for result in results.values()
             for arm in result['curves'].values() for field in ('lower95', 'upper95')]
    dt_limit = (max(0., float(np.floor(min(x.min() for x in since) * 10) / 10)),
                float(np.ceil(max(x.max() for x in since) * 10) / 10))
    output.mkdir(exist_ok=False)

    pooled_rows = [(f'{label}  |  {task[0]} choices', task,
                    {arm: values['pooled'] for arm, values in results[task]['curves'].items()})
                   for task, label in MODELS.items()]
    visuals = {'pooled': plot(output, pooled_rows, 'Version 3 · Pooled behavior', 'v3_pooled_t11_W0', dt_limit)}
    for task, label in MODELS.items():
        r = results[task]
        rows = [(cls.capitalize(), task, {arm: {key: values[i] for key, values in grouped['by_class'].items()}
                                         for arm, grouped in r['curves'].items()}) for i, cls in enumerate(r['classes'])]
        visuals[task] = plot(output, rows, f'Version 3 · {label} · Behavior by stimulus class', f'v3_{label}_by_class', dt_limit)
        csv = output / f'v3_{label}_curves.csv'
        plots.write_csv(csv, r['curves'], r['classes'])
        r['csv'] = bind(csv)
    return save(output/'report.json', dict(schema='hosted_wang_v3_plots_v1', source=bind(__file__),
        finalizer=status_ref, objective=objective, selection='Lowest observed J among complete eligible R3 in exact v3',
        statistical_scope='95% bootstrap intervals from separate human participant/source and actual native repeat draws',
        fixed_stimulus_corpus=True, same_cohort=True, repeats=list(TIER), draws=plots.DRAWS, seed=plots.SEED,
        native_paths_generated=0, observer_refits=0, visuals=visuals, tasks=results))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--finalizer', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(generate(args.finalizer, args.output))
