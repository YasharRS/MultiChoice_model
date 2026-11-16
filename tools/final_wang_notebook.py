"""Local entry point for the two operator-started Wang optimization notebooks."""

from argparse import ArgumentParser
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
from time import sleep

from tools.kaggle_parallel_vision import state_lock, write_json
from tools.propose_final_wang_fit import ACCOUNTS, bind, checked, read, require


SCHEMA = 'final_wang_operator_notebook_v1'
ROOT = Path(__file__).resolve().parents[1]
WORK = (ROOT.parent/'work').resolve()
TASKS = {'3class': ('t11', 540, 10800), '4class': ('W0', 720, 14400)}
ENDPOINTS = (
    ('توزیع انتخاب (JSD)', 'choice_jsd', 'choice_jsd', 1),
    ('خطای دقت (واحد درصد)', 'accuracy_mae', 'accuracy', 100),
    ('خطای میانگین DT (میلی‌ثانیه)', 'DT_mean_mae_s', 'DT', 1000),
    ('خطای میانگین اطمینان (امتیاز)', 'C_mean_mae', 'C', 1),
)


def validate(config_path):
    receipt = bind(config_path)
    config = checked(receipt)
    task = config['task']
    require(config['schema'] == SCHEMA and task in TASKS and Path(config['repo']).resolve() == ROOT,
            'Use the matching local project and sealed notebook configuration')
    output = Path(config['output']).resolve()
    require(output.is_relative_to(WORK) and output != WORK, 'The notebook output must be inside local research work')
    for name in ('api', 'numerical', 'optimizer'):
        require(Path(config['interpreters'][name]).is_file(), f'Local {name} interpreter unavailable')
    objective = checked(config['objective'])
    history = checked(config['history'])
    variability = checked(config['variability'])
    reference = checked(config['reference_score'])
    require(history['objective_registration'] == variability['registration'] == reference['registration']
            == config['objective'] and task in history['tasks'] and task in variability['tasks']
            and reference['task'] == task and reference['repeats'] == 10 and reference['complete_coverage'] is True
            and reference['original_observations'] == TASKS[task][2],
            'The full cohort, reference repeats or frozen objective differ')
    require(bind(objective['source']['path']) == objective['source'], 'The frozen objective source has changed')
    require(config['accounts'] and len(set(config['accounts'])) == len(config['accounts'])
            and all(account in ACCOUNTS for account in config['accounts']), 'Use the registered account allocation')
    if config.get('feedback'):
        feedback = checked(config['feedback'])
        require(feedback['task'] == task and feedback['objective'] == config['objective']
                and feedback['archive_replay'] is False and feedback['history_after'] == config['history'],
                'The latest measured feedback must bind the starting history')
    if task == '3class':
        cert = checked(config['t11_reference'])
        require(cert['repeats_per_image'] == 10 and cert['images'] == 540
                and cert['identical_frozen_input_schedules'] is True, 'Expected the actual paired t11 reference')
    else:
        require(config.get('t11_reference') is None, 'W0 uses its own frozen R10 reference')
    runs = set()
    for candidate in config['active_r1']:
        prep = checked(candidate['preparation'])
        job, = checked(prep['jobs_manifest'])['jobs']
        saved = read(Path(prep['state']['path']))['jobs'][job['job']]
        require(job['task'] == task and job['native_plan']['coverage']['repeat_ids'] == [0]
                and job['raw_human_records_included'] is False and saved['version_number'] == 1
                and saved['ref'] == job['kernel_slug'] and saved['ref'] not in runs,
                'Reuse only registered exact R1 versions from this task')
        runs.add(saved['ref'])
    for index in config['existing_r3_indices']:
        plan = checked(index)
        require(plan['task'] == task and plan['candidate']['objective'] == config['objective'],
                'Pre-existing paired repeat plan belongs to another objective')
    from tools.final_wang_notebook_R1 import inspect_config
    inspect_config(config)
    return receipt, config, output


def display_status(path, state, phase, **details):
    old = state.get('stage_view')
    view = dict(phase=phase, **details)
    if old != view:
        state['stage_view'] = view
        state['updated_at'] = datetime.now(timezone.utc).isoformat()
        write_json(path, state)
        print(json.dumps(view, ensure_ascii=False), flush=True)


def collect_plots(config, output, confirmation):
    attempts = output/'plots'
    attempts.mkdir(exist_ok=True)
    for attempt in sorted(attempts.glob('attempt_*')):
        report_path = attempt/'report.json'
        if not report_path.is_file():
            continue
        report = read(report_path)
        if (report.get('status') == 'verified_plots_generated' and report['task'] == config['task']
                and report['registration'] == config['objective'] and report['repeats'] == 10
                and report['candidate_bank'] == confirmation['bank']):
            for group in report['figures'].values():
                for figure in group.values():
                    require(bind(figure['path']) == figure, 'Stored plot has changed')
            return bind(report_path)
    index = len(list(attempts.glob('attempt_*')))
    attempt = attempts/f'attempt_{index:03d}'
    while attempt.exists() or attempt.with_suffix('.log').exists():
        index += 1
        attempt = attempts/f'attempt_{index:03d}'
    options = []
    if confirmation['bank']:
        options += ['--bank', confirmation['bank']['path']]
    elif config.get('t11_reference'):
        options += ['--reference-bank', config['t11_reference']['path']]
    args = [config['interpreters']['numerical'], '-m', 'tools.plot_final_wang_error_bars',
            '--registration', config['objective']['path'], '--task', config['task'],
            '--repeats', '10', '--output', str(attempt), *options]
    log_path = attempt.with_suffix('.log')
    with log_path.open('xb') as log:
        result = subprocess.run(args, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False)
    require(result.returncode == 0 and (attempt/'report.json').is_file(), f'R10 plot generation needs review: {log_path}')
    return bind(attempt/'report.json')


def summary_text(config, confirmation, diagnosis, diagnosis_error):
    task = config['task']
    label, images, observations = TASKS[task]
    score = checked(confirmation['score'])
    arm = 'candidate' if confirmation['bank'] else 'reference'
    require(score['task'] == task and score['registration'] == config['objective']
            and score['complete_coverage'] is True and score['repeats'] == 10
            and score['original_observations'] == observations and arm in score['arms'],
            'Report requires the complete frozen R10 evaluation')
    limits = score['endpoints_within_pooled_human_margins']
    candidate = score['arms'][arm]
    delta = score.get('matched_reference_choice_guards', {})
    guard = ('برقرار' if all(delta.values()) else 'نقض شده') if delta else 'خود مرجع'
    blind = score['arms']['no_image']
    claim = ('معیارهای پذیرش برآورده شد.' if confirmation['scientific_acceptance']
             else 'ارزیابی کامل شد و بعضی معیارهای پذیرش هنوز برآورده نشده‌اند.')
    lines = [f'# نتیجهٔ ارزیابی {label}', '', claim, '',
             f'ارزیابی روی {images:,} تصویر و {observations:,} مشاهدهٔ همان ۲۰ نفر انجام شد.',
             'ورودی‌های حسی و نگاشت زمان و اطمینان ثابت بودند.', '',
             f'نسخهٔ منتخب **{"تنظیم جدید ونگ" if confirmation["bank"] else "مرجع ثابت"}** با ۱۰ تکرار واقعی بررسی شد.', '',
             '| معیار | خطای نسخهٔ منتخب | سقف انسان–انسان | وضعیت |',
             '|---|---:|---:|---|']
    for label, metric, margin, scale in ENDPOINTS:
        value = candidate['metrics'][metric]
        measured = f'{value*scale:.5g}' if value is not None else 'در دسترس نیست'
        decision = 'در دامنه' if limits[metric] else 'خارج از دامنه'
        lines.append(f'| {label} | {measured} | {score["margins"][margin]*scale:.5g} | {decision} |')
    lines += ['', f'هزینهٔ نسخهٔ منتخب **{candidate["objective"]["J"]:.4f}**، مرجع همتا '
              f'**{score["arms"]["reference"]["objective"]["J"]:.4f}** و کنترل بدون تصویر **{blind["objective"]["J"]:.4f}** است.',
              f'پاسخ‌های نامشخص در امتیاز توزیع انتخاب حفظ شده‌اند. وضعیت قیود انتخاب **{guard}**.', '',
              'نمودارها بازهٔ عدم‌قطعیت انسانی و عدم‌قطعیت تکرارهای مدار را جدا نشان می‌دهند.']
    if diagnosis:
        lines += ['', f'گزارش توصیفی ورودی رقیب و پاسخ مدار در `{diagnosis["path"]}` ذخیره شده است.']
    if diagnosis_error:
        lines += ['', 'گزارش جداگانهٔ ورودی رقیب و پاسخ مدار به بررسی محلی نیاز دارد.']
    return '\n'.join(lines)+'\n'


def finalize(config, output, confirmation, *, diagnose):
    final = output/'final_result.json'
    if final.is_file():
        previous = read(final)
        require(previous['score'] == confirmation['score'] and previous['identity'] == confirmation['identity'],
                'A different physical identity already has a final report')
        for field in ('report', 'plots'):
            original = previous[field]
            require(bind(original['path']) == original, f'Final {field} artifact changed')
        return previous
    figures = collect_plots(config, output, confirmation)
    diagnosis = None
    diagnosis_error = None
    if diagnose:
        try:
            from tools import final_wang_notebook_diagnosis as diagnostic
            diagnostic_path = output/'rival_diagnosis'
            if diagnostic_path.is_dir():
                proof = diagnostic_path/'report.json'
                require(proof.is_file(), 'The earlier diagnostic attempt needs local review')
                diagnosis = bind(proof)
            else:
                diagnosis = diagnostic.run(config, diagnostic_path, score=confirmation['score'], bank=confirmation['bank'])
        except (FileNotFoundError, ImportError, OSError, ValueError) as exc:
            diagnosis_error = str(exc)
    report = output/'final_summary.md'
    report.write_text(summary_text(config, confirmation, diagnosis, diagnosis_error), encoding='utf-8')
    result = dict(status='r10_evaluated', task=config['task'], identity=confirmation['identity'],
                  score=confirmation['score'], bank=confirmation['bank'], plots=figures, report=bind(report),
                  diagnostic=diagnosis, diagnostic_error=diagnosis_error,
                  scientific_acceptance=confirmation['scientific_acceptance'])
    write_json(final, result)
    return result


def run(config_path, *, poll_seconds=30):
    from tools import final_wang_notebook_R1 as search
    from tools import final_wang_notebook_confirm as confirmation

    receipt, config, output = validate(config_path)
    api_python = Path(config['interpreters']['api'])
    numerical = Path(config['interpreters']['numerical'])
    with state_lock(output):
        output.mkdir(exist_ok=True)
        status_path = output/'status.json'
        if status_path.is_file():
            state = read(status_path)
            require(state['config'] == receipt, 'Resume requires the original notebook configuration')
        else:
            state = dict(config=receipt, task=config['task'])
        search_dir = output/'search'
        confirm_dir = output/'confirmation'
        while True:
            if state.get('confirmation') is not None:
                display_status(status_path, state, 'finalizing_r10')
                result = finalize(config, output, state['confirmation'],
                                  diagnose=not state['confirmation']['scientific_acceptance'])
                display_status(status_path, state, 'r10_evaluated',
                               result=str(output/'final_result.json'), accepted=result['scientific_acceptance'])
                return result
            expansion = state.get('expanded_review')
            sample = state.get('expanded_R1') if expansion else state.get('initial_R1')
            if sample is None:
                observed = search.step(config, search_dir, api_python=api_python, numerical=numerical,
                                       launch=True, expanded_review=expansion)
                inherited = None
                if not expansion and config['existing_r3_indices'] and observed['status'] == 'awaiting_R1_results':
                    older = confirmation.step(config, confirm_dir, r1_feedback=[], api_python=api_python,
                                              numerical=numerical, launch=True, r1_complete=False)
                    inherited = older['status']
                display_status(status_path, state, 'r1_expanded' if expansion else 'r1',
                               detail=observed['status'], waiting=observed.get('waiting', []),
                               blocked=observed.get('blocked', []), inherited_R3=inherited)
                if observed['status'] == 'needs_local_review':
                    raise RuntimeError(f'Local R1 reconciliation required. See {search_dir}')
                if observed['status'] == 'ready_for_confirmation':
                    state['expanded_R1' if expansion else 'initial_R1'] = observed
                    write_json(status_path, state)
                    continue
                sleep(poll_seconds)
                continue
            feedback = {phase['feedback']['path']: phase['feedback']
                        for phase in (state.get('initial_R1'), state.get('expanded_R1'))
                        if phase and phase.get('feedback')}
            result = confirmation.step(config, confirm_dir, r1_feedback=list(feedback.values()),
                                       api_python=api_python, numerical=numerical, launch=True, r1_complete=True,
                                       expanded_finished=state.get('expanded_R1') is not None)
            display_status(status_path, state, 'confirming', detail=result['status'])
            if result['status'] == 'needs_local_review':
                raise RuntimeError(f'Local repeat reconciliation required. See {confirm_dir}')
            if result['status'] == 'expanded_R1_requested':
                require(state.get('expanded_review') is None, 'Only one evidence-gated expansion is registered')
                state['expanded_review'] = result['expanded_review']
                write_json(status_path, state)
                continue
            if result['status'] == 'confirmation_complete':
                state['confirmation'] = result
                write_json(status_path, state)
                continue
            sleep(poll_seconds)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check-only', action='store_true')
    mode.add_argument('--run', action='store_true')
    args = parser.parse_args()
    if args.check_only:
        receipt, config, output = validate(args.config)
        print(json.dumps(dict(status='offline_configuration_verified', task=config['task'], config=receipt,
                              output=str(output), remote_actions=0)))
    else:
        report = run(args.config)
        print(json.dumps(dict(status=report['status'], report=report['report']['path']), ensure_ascii=False))
