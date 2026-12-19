# Frozen R10 supplementary analysis replay

Use a dedicated Windows x64 CPython 3.12.14 environment. Install with
`python -m pip install -r requirements.lock`. Run from this scripts folder.
For offline use supply your own wheel directory with --no-index --find-links.
Arial regular and bold must be available in the Windows fonts folder or
MADM_FONT_DIR (arial.ttf, arialbd.ttf). Use a new empty output directory.
Private inputs are intentionally excluded.

PowerShell example using the two local project directories and a separate destination

    $env:MADM_ROOT = (Resolve-Path './model-project').Path
    $env:MADM_PAPER = (Resolve-Path './manuscript/paper').Path
    $env:MADM_OUT = Join-Path (Get-Location) 'new-replay'
    $env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OMP_NUM_THREADS = '1'
    python check_environment.py
    python behavior_analysis.py
    python verify_roc.py
    python behavior_report.py
    python image_agreement.py
    python behavior_agreement_check.py
    python neural_analysis.py
    python statistical_analysis.py
    python build_review.py

Stop on any error. Keep input paths relative to the configured roots as in the
original output tree and the frozen paper/data/success-results-20261122.json.
Use the original paper snapshot corresponding to analysis_plan.json.
The scripts run on CPU. The neural --data-only option skips artwork.
The optional --cached mode requires a matching new replay and verifies its hashes.
For HTML and PDF checks use Node 26.13.1 with playwright 1.62.1 and Microsoft
Edge, plus Poppler pdftoppm on PATH. Install Playwright outside MADM_OUT.
Run node qa_review.cjs then python final_qa.py. Only include review material
in MADM_OUT. The verification package excludes qa and raw NPZ caches.
