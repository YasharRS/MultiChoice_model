"""Seal and plot accepted same-cohort Wang fits from the continuous-search ledger."""

from argparse import ArgumentParser
import csv
import json
from pathlib import Path

import numpy as np

from tools import continuous_wang_confirmation as confirmation
from tools import plot_final_wang_error_bars as plots
from tools.propose_final_wang_fit import bind, checked, require, save
from tools.run_continuous_wang import RESOLVED, STATE, TASKS


SCHEMA = 'final_wang_continuous_delivery_v1'


def accepted_task(task, status, history):
    """Recheck the exact acceptance rather than using the dashboard flag alone."""
    if status.get('scientific_acceptance') is not True:
        return None
    state = history['tasks'][task]
    objective = history['objective_registration']
    score_ref = status['score']
    score = checked(score_ref)
    evidence = [row for row in state.get('confirmation_evidence', [])
                if row['tier'] == 10 and row['receipt'] == score_ref]
    require(len(evidence) == 1, 'Acceptance must be recorded once in the sealed confirmation evidence')
    verdict, = evidence
    report = checked(verdict['confirmation'])
    require(confirmation.review_evidence(verdict['confirmation'], report, 10, verdict['parameters']) == verdict
            and verdict['status'] == 'R10_pooled_fit_accepted' and score['registration'] == objective
            and score['complete_coverage'] is True and score['observer_refits'] == 0 and score['RT_scored'] is False,
            'Only verified paired R10 acceptance under the locked objective can produce final figures')
    identity = checked(score['identity'])
    bank = checked(score['bank'])
    expected_images = {'3class': 540, '4class': 720}[task]
    require(identity['task'] == task and identity['objective'] == objective
            and identity['identity_kind'] == 'paired_R3_candidate'
            and identity['parameters'] == verdict['parameters'] == bank['physical_parameters']
            and score['identity'] == report['identity'] and score['bank'] == report['bank']
            and bank['task'] == task and bank['status'] == 'verified' and bank['repeat_ids'] == list(range(10))
            and bank['complete_presented_coverage'] is True and bank['paired_same_seed_slot'] is True
            and bank['native_technical_anchors_excluded'] is True and bank['native_controls_eligible'] is True
            and bank['native_data_paths'] == 10 * expected_images
            and score['original_observations'] == expected_images * 20,
            'The accepted bank must preserve the single locked identity and complete paired R10 coverage')
    return dict(score=score_ref, bank=score['bank'], identity=score['identity'], confirmation=verdict['confirmation'],
                scientific_acceptance=True)


def block_sem(values):
    """Descriptive SEM across people or across actual complete simulation repeats."""
    samples = np.isfinite(values).sum(axis=0)
    center = plots.available_mean(values, axis=0)
    squared = np.nansum((values - center) ** 2, axis=0)
    variance = np.divide(squared, samples - 1, where=samples >= 2, out=np.full(samples.shape, np.nan))
    return np.sqrt(variance / np.maximum(samples, 1)), samples


def sem_curves(objective, task, native_bank, plot_report):
    reg, lock, previous, pooled = plots.additive.open_lock(Path(objective['path']))
    require(reg == objective, 'Plot objective changed')
    trials = plots.additive.fixed.old.trials(pooled['trials'])
    spec, ids, target, _ = plots.additive.fixed.pooled_spec(pooled, task, trials)
    grid = plots.make_grid(trials[task], target.k)
    human = []
    for label, cube in enumerate(grid['arrays']):
        response = cube[..., 0]
        correct = np.where(np.isfinite(response), 100. * (response == label), np.nan)
        human.append(plots.available_mean(np.stack((correct, cube[..., 1], cube[..., 3]), axis=-1), axis=1))
    blocks = {'human': np.stack(human, axis=1)}
    arms, _ = plots.paired_banks(Path(native_bank['path']), None, spec, ids, task, 10)
    for arm, endpoints in arms.items():
        values, _ = plots.native_values(endpoints, grid, previous['tasks'][task]['calibration'],
                                        lock['tasks'][task]['DT']['offset_s'])
        blocks[arm] = plots.available_mean(values, axis=2)
    result = {}
    for arm, values in blocks.items():
        result[arm] = {}
        for scope, data in (('by_class', values), ('pooled', plots.available_mean(values, axis=1))):
            sem, count = block_sem(data)
            means = np.asarray(plot_report['curves'][arm][scope]['mean'])
            result[arm][scope] = dict(mean=means.tolist(), sem=np.where(np.isfinite(sem), sem, None).tolist(),
                                      n_blocks=count.tolist())
    return result


def draw_sem(task, curves, classes, output):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    figures = {}
    for scope, names in (('pooled', ['Pooled classes']), ('by_class', classes)):
        fig, axes = plt.subplots(len(names), 3, squeeze=False, figsize=(11.3, 2.4*len(names)+1.25))
        for index, (name, row) in enumerate(zip(names, axes, strict=True)):
            series = {}
            for arm, scopes in curves.items():
                mean, sem = (np.asarray(scopes[scope][key], dtype=float) for key in ('mean', 'sem'))
                if scope == 'by_class':
                    mean, sem = mean[index], sem[index]
                series[arm] = dict(mean=mean, lower95=mean - sem, upper95=mean + sem)
            for metric, ax in enumerate(row):
                plots.row_plot(ax, series, plots.styles(10), metric)
                ax.set(title=f'{name.capitalize()} · {plots.PANEL_TITLES[metric]}', ylabel=plots.METRIC_LABELS[metric])
                if metric in (0, 2):
                    ax.set_ylim(0, 103)
                if metric == 0:
                    ax.axhline(100. / len(classes), color='.7', linewidth=.9, linestyle=':')
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, .94), ncols=len(labels), frameon=False)
        fig.suptitle(f'{task[0]} choices · Human and Wang behavior', fontsize=16, fontweight='bold')
        fig.text(.02, .006, 'Bars show ±1 descriptive SEM. Humans: participant means. '
                 'Wang: ten actual repeat-block means on the same stimuli.', size=8)
        fig.tight_layout(rect=(0, .10 if scope == 'pooled' else .05, 1, .88))
        figures[scope] = plots.export(fig, output, f'{scope}_SEM')
        plt.close(fig)
    return figures


def collect_costs(ledger, history):
    """Preserve exact compute evidence and distinguish it from unavailable billing."""
    result = {}

    def record(prep_ref, bank_ref, fallback_task, source):
        if not prep_ref:
            return
        prep = checked(prep_ref)
        manifest = checked(prep['jobs_manifest'])
        job, = manifest['jobs']
        require(job['task'] == fallback_task, 'A recorded GPU preparation belongs to another task')
        owner = job['account']
        version = job['expected_version_number']
        ref = job['kernel_slug']
        key = (ref, version)
        if key in result:
            require(result[key]['preparation'] == prep_ref and result[key]['bank'] == bank_ref,
                    'Two cost records disagree on the exact run')
            return
        bank = checked(bank_ref) if bank_ref else {}
        require(not bank or bank['ref'] == ref, 'Compute evidence belongs to another run')
        billing = bank.get('official_billing')
        charged = None
        if billing:
            proof = checked(billing)
            require(proof['source'] == 'official_kaggle_per_run_billing' and proof['ref'] == ref
                    and proof['version'] == version and np.isfinite(proof['charged_gpu_seconds'])
                    and proof['charged_gpu_seconds'] >= 0, 'Per-run charge must be tied to exact official billing')
            charged = proof['charged_gpu_seconds']
        controller = checked(bank['controller']) if bank.get('controller') else {}
        result[key] = dict(ref=ref, version=version, task=fallback_task, account=owner, source=source,
                          preparation=prep_ref, bank=bank_ref, terminal=bank.get('terminal'),
                          inventory=bank.get('inventory'), controller=bank.get('controller'),
                          worker_wall_seconds=bank.get('worker_wall_seconds'),
                          local_collection_process_seconds=bank.get('actual_process_seconds'),
                          preflight_gpu_hours_remaining=controller.get('gpu_hours_remaining'),
                          official_charged_gpu_seconds=charged, charge_receipt=billing)

    for job in ledger['jobs']:
        record(job.get('preparation'), job.get('bank'), job['task'], 'continuous_R1')
    for task, task_state in history['tasks'].items():
        for event in task_state.get('confirmation_evidence', []):
            report = checked(event['confirmation'])
            for shard in report['shards']:
                record(shard['preparation'], shard.get('bank'), task, f'continuous_R{event["tier"]}')
    return list(result.values())


def measured_losses(history, output):
    path = output/'measured_R1_losses.csv'
    with path.open('x', encoding='utf-8', newline='') as stream:
        table = csv.writer(stream)
        table.writerow(('task', 'index', 'J', *sorted(confirmation.FINAL_ENDPOINTS),
                        'eligibility_for_promotion', 'score_sha256', 'score_path'))
        for task, state in history['tasks'].items():
            for index, entry in enumerate(state['measurements'], start=1):
                score_ref = entry['score']
                score = checked(score_ref)
                require(score['task'] == task and score['repeats'] == 1
                        and score['registration'] == history['objective_registration']
                        and score['actual_native_objective'] is True, 'Measured optimization loss changed')
                arms = score['arms']
                arm = arms.get('candidate', arms['reference'])
                table.writerow((task, index, score['J'], *(arm['metrics'][name] for name in
                                                           sorted(confirmation.FINAL_ENDPOINTS)),
                                score['eligible_for_promotion'], score_ref['sha256'], score_ref['path']))
    return bind(path)


def finalize(state_path, output=None):
    state_path = Path(state_path).resolve(strict=True)
    snapshot = state_path.read_bytes()
    ledger = json.loads(snapshot.decode('utf-8-sig'))
    require(ledger['schema'] == STATE, 'Use the v50 continuous search state.json')
    history = checked(ledger['history'])
    objective = history['objective_registration']
    checked(objective)
    bootstrap = checked(ledger['bootstrap'])
    require(bootstrap['objective_registration'] == objective, 'The controller changed its objective')
    accepted = {task: proof for task in TASKS
                if (proof := accepted_task(task, ledger['confirmation'].get(task, {}), history)) is not None}
    pending = [task for task in TASKS if task not in accepted]
    overall = not pending and ledger['status'] == 'accepted' and all(job['status'] in RESOLVED for job in ledger['jobs'])
    status = ('both_tasks_accepted' if overall else 'accepted_tasks_ready' if accepted else 'awaiting_accepted_R10')
    report = dict(schema=SCHEMA, status=status, scientific_acceptance=overall, awaiting_tasks=pending,
                  controller_status=ledger['status'],
                  controller_state_source=str(state_path), objective=objective, bootstrap=ledger['bootstrap'],
                  history=ledger['history'], accepted_tasks=accepted, source=bind(__file__))
    if output is None or not accepted:
        return report

    output = Path(output).resolve()
    require(output.is_relative_to(confirmation.paired.r3.repeats.WORK.resolve()) and not output.exists(),
            'Use a fresh report directory inside research work')
    costs = collect_costs(ledger, history)
    output.mkdir(parents=True, exist_ok=False)
    copy = output/'controller_state_snapshot.json'
    copy.write_bytes(snapshot)
    report['controller_state_snapshot'] = bind(copy)
    for task, evidence in accepted.items():
        target = output/task
        target.mkdir()
        plot_ref = plots.run(Path(objective['path']), task, 10, target/'intervals', bank=Path(evidence['bank']['path']))
        plot_report = checked(plot_ref)
        curves = sem_curves(objective, task, evidence['bank'], plot_report)
        sem = save(target/'SEM.json', dict(method='sample SD / sqrt(number of finite block means)',
                                          human_block='participant', neural_block='actual fixed-corpus repeat',
                                          undefined='fewer than two finite block means. No bar is plotted.',
                                          curves=curves,
                                          figures=draw_sem(task, curves, plot_report['classes'], target)))
        evidence.update(plots=plot_ref, descriptive_SEM=sem)
    report['measured_R1_losses_csv'] = measured_losses(history, output)
    report['native_run_cost_provenance'] = save(output/'native_run_costs.json', dict(
        jobs=costs, archive_provenance=ledger['bootstrap'],
        missing_official_per_run_billing=sum(row['official_charged_gpu_seconds'] is None for row in costs),
        scope='This continuous controller. Account-wide preflight quota and worker wall time are not per-run charges.'))
    return save(output/'final_result.json', report)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--state', type=Path, required=True, help='Existing continuous controller state.json')
    parser.add_argument('--output', type=Path, help='New output directory. Omit for a read-only readiness audit.')
    args = parser.parse_args()
    print(json.dumps(finalize(args.state, args.output), ensure_ascii=False))
