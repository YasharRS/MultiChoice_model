"""Generate the thin notebook and a source-only Kaggle distribution ZIP."""
from pathlib import Path
import hashlib
import json
import zipfile

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]


def build():
    notebook = nbf.v4.new_notebook()
    notebook.metadata.update(kernelspec=dict(display_name="Python 3", language="python", name="python3"),
                             language_info=dict(name="python"))
    notebook.metadata["kaggle"] = dict(
        accelerator="gpu", isGpuEnabled=True, isInternetEnabled=True,
        language="python", sourceType="notebook", dockerImageVersionId=31193,
        dataSources=[{"sourceType": "datasetVersion", "sourceId": 18624252},
                     {"sourceType": "datasetVersion", "sourceId": 18653442}],
    )
    notebook.cells = [
        nbf.v4.new_markdown_cell("""# Vision: three and four alternatives

Frozen v31-compatible SNN, clean/noisy linear diagnostics and temporal Conv3 export.
No SNN training, Wang simulation or subject fitting runs here.

Attach `yasharrs/eth-animal`, `yasharrs/multi-choice` (including the complete robust
three-class checkpoint), and the supplied vision code bundle as Kaggle inputs.
Enable Internet for the one-time dependency installation. All outputs are local
to `/kaggle/working/vision_outputs`; inputs are never modified.

Three-class weights were trained with noise; four-class W4V1 is a different
historical checkpoint. Their score difference does not isolate number of choices.
"""),
        nbf.v4.new_code_cell('''from pathlib import Path
import sys, hashlib, zipfile

CODE_ROOT = None  # Optional: directory containing the vision/ package.
if CODE_ROOT is None:
    candidates = [Path.cwd()] if (Path.cwd() / "vision/__init__.py").is_file() else []
    if not candidates and Path("/kaggle/input").is_dir():
        candidates = sorted({p.parent.parent for p in Path("/kaggle/input").rglob("vision/__init__.py")})
    if not candidates and Path("/kaggle/input").is_dir():
        bundles = list(Path("/kaggle/input").rglob("vision_kaggle_bundle.zip"))
        if len(bundles) == 1:
            digest = hashlib.sha256(bundles[0].read_bytes()).hexdigest()[:16]
            destination = Path("/kaggle/working/vision_code") / digest
            with zipfile.ZipFile(bundles[0]) as archive:
                for name in archive.namelist():
                    if not (destination / name).resolve().is_relative_to(destination.resolve()):
                        raise ValueError("Unsafe bundle path")
                archive.extractall(destination)
            candidates = [destination]
    if len(candidates) != 1:
        raise RuntimeError("Set CODE_ROOT explicitly to the single directory containing vision/.")
    CODE_ROOT = candidates[0]
CODE_ROOT = Path(CODE_ROOT).resolve()
if not (CODE_ROOT / "vision/__init__.py").is_file():
    raise FileNotFoundError(CODE_ROOT / "vision/__init__.py")
sys.path.insert(0, str(CODE_ROOT))
print("Vision code:", CODE_ROOT)'''),
        nbf.v4.new_code_cell('''# Preserve Kaggle's matching Torch/CUDA pair; do not reinstall either.
INSTALL_DEPENDENCIES = True
if INSTALL_DEPENDENCIES:
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-deps",
        "git+https://github.com/miladmozafari/SpykeTorch.git@aa302c77cb61de6ec64e40927313137a9855ec6a",
        "scikit-learn==1.7.2"])

from vision.workflow import run_experiments, environment
print(environment())'''),
        nbf.v4.new_markdown_cell("""## Experiment settings

The two preprocessing conditions are descriptive comparisons. The gray-padding
condition never automatically replaces the reference. SVM/LogReg only diagnose
visual information; their probabilities are not fed to a decision model.
`SMOKE_SOURCES > 0` runs only a development subset and never establishes accuracy.
"""),
        nbf.v4.new_code_cell('''TASKS = ["3class", "4class"]
PROFILES = ["v31_reference", "gray_background"]
DATA_ROOT = None     # Auto: namespaced or short eth-animal mount; ambiguous mounts fail.
WEIGHTS_ROOT = None  # Auto: multi-choice mount; each task uses its own checkpoint.
OUTPUT_ROOT = Path("/kaggle/working/vision_outputs") if Path("/kaggle/working").is_dir() else Path("vision_outputs")
DEVICE = "auto"
SMOKE_SOURCES = 0    # Full datasets. For a quick development run use at least 5.
FULL_SPATIAL = False # Default compact (N,30,400) summaries; full spatial data is very large.
EVALUATION_OPTIONS = dict(
    seed=0, cv_folds=5, svm_c_grid=(0.03, 0.1, 0.3, 1, 2.4, 10),
    svm_iterations=(20000, 100000), prefixes=(5, 10, 15, 20, 25, 30),
    run_temporal=True,
)'''),
        nbf.v4.new_code_cell('''results = run_experiments(
    tasks=TASKS, profiles=PROFILES, data_root=DATA_ROOT, weights_root=WEIGHTS_ROOT,
    output_root=OUTPUT_ROOT, device=DEVICE, full_spatial=FULL_SPATIAL,
    smoke_sources=SMOKE_SOURCES, evaluation_options=EVALUATION_OPTIONS,
)
from IPython.display import display, HTML
import html
columns = ["task", "profile", "representation", "probe", "status", "run_kind", "test_clean", "test_noisy"]
table = "<table><tr>" + "".join("<th>"+c+"</th>" for c in columns) + "</tr>"
for row in results:
    table += "<tr>" + "".join("<td>"+html.escape(str(row.get(c, "")))+"</td>" for c in columns) + "</tr>"
display(HTML(table+"</table>"))
if any(r["status"] == "failed" for r in results):
    print("A task/probe failed. Inspect its failure/report; failed fits are not valid results.")'''),
        nbf.v4.new_code_cell('''# Inspect noise and latency diagnostics. Every condition has its own reports.
from IPython.display import Image as DisplayImage
seen = set()
for row in results:
    report = Path(row.get("report", ""))
    if report.name != "report.json" or str(report) in seen:
        continue
    seen.add(str(report))
    print(row["task"], row["profile"], row["representation"])
    for relative in ("legacy_lr/accuracy_by_noise.png", "linear_svm/accuracy_by_noise.png", "latency_bin_decoding.png"):
        image_path = report.parent / relative
        if image_path.is_file():
            display(DisplayImage(filename=str(image_path), width=760))'''),
        nbf.v4.new_markdown_cell("""## Read the outputs

- `summary.csv` and `summary.json`: task, condition, representation and probe status.
- Each run has checkpoint hash, preprocessing, exact sample manifests and package versions.
- `cache/`: compact temporal potentials and first-crossing event counts plus integrity hashes.
- `reports/`: converged linear probes, confusion matrices, noise/latency curves and paired changes.
- `gray_control.json`: distinguishes frame artifacts from true object activity.

The historical 97.22% control applies only to four-class W4V1 raw-potential LR
with matching data and environment. Never tune on TEST to recover that score.
Three-class robust weights need a new baseline. Latency bins are not milliseconds;
event counts are not automatically rates in Hz. Full behavioral fitting comes later.
"""),
        nbf.v4.new_code_cell('''# Optional: download reports/models; omit large feature caches by default.
EXPORT_REPORT_ZIP = True
if EXPORT_REPORT_ZIP:
    archive_path = OUTPUT_ROOT.parent / "vision_reports.zip"
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in OUTPUT_ROOT.rglob("*"):
            if path.is_file() and "cache" not in path.relative_to(OUTPUT_ROOT).parts:
                archive.write(path, path.relative_to(OUTPUT_ROOT))
    print("Reports:", archive_path)'''),
    ]
    for index, cell in enumerate(notebook.cells):
        cell["id"] = f"vision-{index:02d}"
    nbf.validate(notebook)
    nbf.write(notebook, ROOT / "vision.ipynb")
    files = [ROOT / "vision.ipynb", ROOT / "requirements-vision.txt", ROOT / "VISION_README.md",
             ROOT / "pytest.ini"]
    files += (sorted((ROOT / "tools").glob("*.py")) + sorted((ROOT / "vision").glob("*.py"))
              + sorted((ROOT / "tests").glob("test_*.py")))
    if (ROOT / "VISION_VALIDATION.json").is_file():
        files.append(ROOT / "VISION_VALIDATION.json")
    checksums = {str(p.relative_to(ROOT)).replace("\\", "/"): hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in files}
    manifest = dict(format="vision_source_bundle_v1", files=checksums,
                    contains_weights=False, contains_subject_data=False)
    destination = ROOT / "dist/vision_kaggle_bundle.zip"
    destination.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, path.relative_to(ROOT))
        archive.writestr("bundle_manifest.json", json.dumps(manifest, indent=2))
    print(f"Created {ROOT / 'vision.ipynb'} and {destination} ({destination.stat().st_size} bytes)")


if __name__ == "__main__":
    build()
