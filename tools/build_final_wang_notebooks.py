"""Export the two local, operator-started optimization notebooks and sealed configurations."""

from argparse import ArgumentParser
import json
from pathlib import Path
from textwrap import dedent

import nbformat

from tools.final_wang_notebook import ROOT, SCHEMA, TASKS, WORK, validate
from tools.propose_final_wang_fit import bind, checked, require, save


STUDY = WORK/'final_wang_full_corpus_20261116'
RUNS = WORK/'kaggle_parallel_vision'


def preparation(run_id, external_status=None):
    entry = dict(preparation=bind(RUNS/run_id/'preparation.json'), external_collection=bool(external_status))
    if external_status:
        entry['external_status'] = str((STUDY/external_status/'status.json').resolve(strict=True))
    return entry


def task_config(task, output):
    name, _, _ = TASKS[task]
    config = dict(
        schema=SCHEMA, task=task, repo=str(ROOT), output=str(output/'results'/name),
        objective=bind(STUDY/'additive_DT_C_registration_02.json'),
        variability=bind(STUDY/'additive_DT_R1_variability_02.json'),
        reference_score=bind(STUDY/f'additive_DT_C_{name}_R10_baseline_01.json'),
        interpreters=dict(
            api=str(Path.home()/'AppData/Local/Programs/Python/Python313/python.exe'),
            numerical=str(WORK/'vision_runtime/Scripts/python.exe'),
            optimizer=str(WORK/'goal33_ax_runtime/Scripts/python.exe'),
        ),
        existing_r3_indices=[], existing_r3_results=[], t11_reference=None,
    )
    if task == '3class':
        config.update(
            history=bind(STUDY/'K3_yasharrs_distinct_feedback_01/pending_history.json'),
            active_r1=[
                preparation('final-wang-20261116t131646z', 'K3_barekati_feedback_01'),
                preparation('final-wang-20261116t134328z', 'K3_hmohammadi_feedback_01'),
                preparation('final-wang-20261116t135240z', 'K3_yasharrs_distinct_feedback_01'),
            ],
            initial_followup_already_started=False,
            t11_reference=bind(STUDY/'t11_reference_R10_exact_01/verification.json'),
            accounts=['yasharrs', 'yshahir', 'barekati77', 'hmohammadi03'],
        )
    else:
        feedback = bind(STUDY/'W0_wave_02_early_feedback_02/feedback_01/feedback.json')
        config.update(
            history=checked(feedback)['history_after'], feedback=feedback,
            active_r1=[preparation('final-wang-20261116t131808z')],
            initial_followup_already_started=True,
            existing_r3_indices=[bind(STUDY/'W0_first_R3_ibrainbytes_01/preparation_index.json')],
            existing_r3_results=[str(STUDY/'W0_first_R3_ibrainbytes_result_01/confirmation.json')],
            accounts=['aahm18766', 'ibrainbytes', 'yasharrshahir'],
        )
    return config


def execution_cell(config, receipt):
    return dedent(f'''\
        import json
        import os
        import subprocess
        from hashlib import sha256
        from pathlib import Path

        from IPython.display import Image, Markdown, display

        config_path = Path({receipt['path']!r})
        config_bytes = config_path.read_bytes()
        if sha256(config_bytes).hexdigest() != {receipt['sha256']!r}:
            raise RuntimeError("تنظیمات ثبت‌شده تغییر کرده‌اند.")
        config = json.loads(config_bytes)
        output = Path(config["output"])
        offline = os.environ.get("WANG_NOTEBOOK_CHECK_ONLY") == "1"
        mode = "--check-only" if offline else "--run"
        command = [config["interpreters"]["optimizer"], "-X", "utf8",
                   "-m", "tools.final_wang_notebook", "--config", str(config_path), mode]
        labels = {{
            "r1": "بررسی و برازش تنظیم‌ها روی همهٔ تصاویر",
            "r1_expanded": "دور تکمیلی با شاهد بهبود تکرارپذیر",
            "confirming": "تکرارهای همتا و انتخاب نسخه",
            "finalizing_r10": "ساخت جدول و نمودارهای ارزیابی نهایی",
            "r10_evaluated": "ارزیابی ده‌تکراری کامل شد",
            "offline_configuration_verified": "آماده برای اجرا | بررسی محلی پاس شد",
        }}
        details = {{
            "awaiting_R1_results": "در انتظار نتایج اجراهای ثبت‌شده",
            "awaiting_available_R1_account": "در انتظار حساب GPU آزاد",
            "ready_for_confirmation": "آمادهٔ تکرارهای همتا",
            "waiting_for_R3": "در انتظار تأیید سه‌تکراری",
            "waiting_for_R10": "در انتظار تکرارهای نهایی",
            "waiting_for_R10_capacity": "در انتظار ظرفیت برای تکرارهای نهایی",
            "expanded_R1_requested": "بهبود تکرارپذیر با خطای باقی‌مانده ثبت شد",
            "needs_local_review": "نیاز به بررسی وضعیت محلی",
        }}
        print("پوشهٔ وضعیت و نتایج", output, flush=True)
        process = subprocess.Popen(command, cwd=config["repo"], stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                   errors="replace", bufsize=1)
        try:
            for line in process.stdout:
                try:
                    value = json.loads(line)
                except json.JSONDecodeError:
                    print(line, end="", flush=True)
                    continue
                phase = value.get("phase") or value.get("status")
                detail = value.get("detail")
                print(labels.get(phase, phase), details.get(detail, detail or ""), flush=True)
                for job in value.get("waiting", []):
                    print("  ", job["ref"], flush=True)
            exit_code = process.wait()
        except KeyboardInterrupt:
            process.terminate()
            print("کنترلر محلی متوقف شد. برای ادامه، Run All را دوباره بزن.")
            raise
        finally:
            process.stdout.close()
        if exit_code:
            raise RuntimeError(f"وضعیت این مرحله به بررسی نیاز دارد. پوشهٔ پیگیری: {{output}}")
        if not offline:
            final = json.loads((output / "final_result.json").read_text(encoding="utf-8"))
            report = Path(final["report"]["path"])
            display(Markdown(report.read_text(encoding="utf-8")))
            figures = json.loads(Path(final["plots"]["path"]).read_text(encoding="utf-8"))["figures"]
            for figure in ("pooled_curves", "class_noise_curves", "response_matrix", "missing_choices"):
                display(Image(filename=figures[figure]["png"]["path"]))
        ''')


def export(output):
    output = output.resolve()
    require(output.is_relative_to(WORK) and not output.exists(), 'Use a fresh notebook handoff under local work')
    output.mkdir()
    (output/'results').mkdir()
    exports = {}
    for task, (name, images, observations) in TASKS.items():
        config = task_config(task, output)
        config_path = output/f'{name}_config.json'
        receipt = save(config_path, config)
        validate(config_path)
        title = 'سه‌کلاسه' if task == '3class' else 'چهارکلاسه'
        intro = f"""# بهینه‌سازی ونگ {title} | {name}

در **VS Code Insiders** باز کن، هستهٔ محلی **Python 3.13** را انتخاب کن و **Run All** را بزن.

برازش روی {images:,} تصویر و {observations:,} مشاهدهٔ همان ۲۰ نفر است. شبیه‌سازی روی حساب خصوصی GPU کگل اجرا می‌شود و دادهٔ انسانی و امتیازدهی روی همین رایانه می‌مانند.

اجرا از تاریخچه و نسخه‌های ثبت‌شده ادامه می‌یابد. گزارش نهایی شامل نتیجهٔ ده تکرار همتا، جدول پذیرش، نمودارهای تجمیعی و هر کلاس، ماتریس پاسخ و نمودار بی‌تصمیمی است. اگر معیارها کامل برآورده نشوند، گزارش فاصلهٔ باقی‌مانده را نشان می‌دهد.

اگر پنجره بسته شد، همین فایل را دوباره باز کن و **Run All** بزن. وضعیت و فایل‌های PDF، PNG و CSV در پوشهٔ نتایج محلی ذخیره می‌شوند.
"""
        notebook = nbformat.v4.new_notebook(
            cells=[nbformat.v4.new_markdown_cell(intro), nbformat.v4.new_code_cell(execution_cell(config, receipt))],
            metadata={'kernelspec': {'display_name': 'Python 3 (ipykernel)', 'language': 'python', 'name': 'python3'},
                      'language_info': {'name': 'python', 'version': '3.13', 'file_extension': '.py'},
                      'wang_configuration': receipt, 'sensitive_data_embedded': False},
        )
        nbformat.validate(notebook)
        compile(notebook.cells[1].source, f'{name}.ipynb', 'exec')
        path = output/f'{name}_Wang_optimization.ipynb'
        nbformat.write(notebook, path)
        exports[task] = dict(notebook=bind(path), config=receipt, output=config['output'])
    return save(output/'handoff.json', dict(status='local_notebooks_ready', tasks=exports,
                                           remote_submissions=0, human_data_embedded=False))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(export(args.output)))
