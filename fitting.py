
# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# # Fit to The Behavioral Data

# %% [code] {"jupyter":{"outputs_hidden":false}}
import os
import shutil
import subprocess
import pandas as pd
from pathlib import Path

LOCAL_BEHAVIOR_SOURCE_PATHS = {
    "4-class": r"F:\Yashar\Projects\MATLAB\Projects\Multi-Choice project\Task_Design\data\4-class\series1",
    "3-class": r"F:\Yashar\Projects\MATLAB\Projects\Multi-Choice project\Task_Design\data\final series 1",
}

KAGGLE_WORKING_REPO = Path("/kaggle/working/MultiChoice_selected_data")
GITHUB_USER = "YasharRS"
GITHUB_REPO = "MultiChoice_project"
GITHUB_BRANCH = "analysis"
FORCE_RECLONE_BEHAVIOR_DATA = True

def find_kaggle_behavior_dir(relative_parts):
    """
    Locate behavior folders either from an attached Kaggle dataset or from
    /kaggle/working after sparse checkout.
    """
    candidates = []
    input_root = Path("/kaggle/input")
    if input_root.exists():
        for base in input_root.iterdir():
            candidates.append(base.joinpath(*relative_parts))
            try:
                candidates.extend(base.rglob(str(Path(*relative_parts))))
            except Exception:
                pass

    candidates.append(KAGGLE_WORKING_REPO.joinpath("data", *relative_parts))
    candidates.append(Path.cwd().joinpath("data", *relative_parts))

    for c in candidates:
        if c.exists() and c.is_dir():
            return c
    return None

def sparse_checkout_behavior_data_if_needed():
    """
    Kaggle cannot see the Windows F: drive, so clone only the corrected behavior
    folders from GitHub using sparse checkout.

    Expected paths after clone:
      /kaggle/working/MultiChoice_selected_data/data/4-class/series1
      /kaggle/working/MultiChoice_selected_data/data/final series 1
    """
    path_4 = KAGGLE_WORKING_REPO / "data" / "4-class" / "series1"
    path_3 = KAGGLE_WORKING_REPO / "data" / "final series 1"

    if (not FORCE_RECLONE_BEHAVIOR_DATA) and path_4.exists() and path_3.exists():
        return path_4, path_3

    try:
        from kaggle_secrets import UserSecretsClient
        from urllib.parse import quote
        token = quote(UserSecretsClient().get_secret("GITHUB_TOKEN"), safe="")
        repo_url = f"https://{GITHUB_USER}:{token}@github.com/{GITHUB_USER}/{GITHUB_REPO}.git"
    except Exception as e:
        print("GitHub token is unavailable:", e)
        print("Add GITHUB_TOKEN as a Kaggle secret, or attach the behavior folders as a Kaggle dataset.")
        fallback_4 = find_kaggle_behavior_dir(["4-class", "series1"])
        fallback_3 = find_kaggle_behavior_dir(["final series 1"])
        return fallback_4, fallback_3

    if KAGGLE_WORKING_REPO.exists():
        shutil.rmtree(KAGGLE_WORKING_REPO, ignore_errors=True)

    subprocess.run([
        "git", "clone", "--depth", "1", "--filter=blob:none", "--sparse",
        "--branch", GITHUB_BRANCH, repo_url, str(KAGGLE_WORKING_REPO)
    ], check=True)

    subprocess.run([
        "git", "-C", str(KAGGLE_WORKING_REPO), "sparse-checkout", "set",
        "data/4-class/series1",
        "data/final series 1",
    ], check=True)

    return path_4, path_3

path_4_class, path_3_class = sparse_checkout_behavior_data_if_needed()

print("Original local behavior sources:")
for key, value in LOCAL_BEHAVIOR_SOURCE_PATHS.items():
    print(f"  {key}: {value}")
print("Kaggle behavior paths:")
print("  4-class:", path_4_class)
print("  3-class:", path_3_class)

def count_loaded_subjects(path):
    if path is None:
        return 0, []
    path = Path(path)
    
    if not path.exists():
        return 0, []
    
    items = [p for p in path.iterdir() if not p.name.startswith(".")]
    
    # If subjects are stored as folders
    subject_dirs = [p.name for p in items if p.is_dir()]
    
    if subject_dirs:
        return len(subject_dirs), sorted(subject_dirs)
    
    # If subjects are stored as files
    subject_files = [p.stem for p in items if p.is_file()]
    return len(subject_files), sorted(subject_files)

count_4, subjects_4 = count_loaded_subjects(path_4_class)
count_3, subjects_3 = count_loaded_subjects(path_3_class)

df = pd.DataFrame({
    "Class Type": ["3-class", "4-class"],
    "Directory": [str(path_3_class), str(path_4_class)],
    "Number of Loaded Subjects": [count_3, count_4]
})

display(df)

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# # Fit Model Outputs to Subject Behavior

# %% [code] {"jupyter":{"outputs_hidden":false}}
import numpy as np
import pandas as pd
from pathlib import Path

def mat_file_to_frame(path):
    """
    Best-effort loader for simple MATLAB behavior files.
    It supports vector-like arrays with matching lengths and skips complex
    MATLAB structs/cells that need project-specific parsing.
    """
    try:
        from scipy.io import loadmat
    except Exception as e:
        print("scipy is unavailable; cannot read .mat file:", path, e)
        return pd.DataFrame()

    try:
        mat = loadmat(path, squeeze_me=True, struct_as_record=False)
    except Exception as e:
        print("Skipping unreadable .mat file:", path, e)
        return pd.DataFrame()

    columns = {}
    target_len = None
    for key, value in mat.items():
        if key.startswith("__"):
            continue
        arr = np.asarray(value)
        if arr.dtype == object or arr.ndim == 0:
            continue
        if arr.ndim == 1:
            vec = arr
        elif arr.ndim == 2 and 1 in arr.shape:
            vec = arr.reshape(-1)
        else:
            continue

        if target_len is None:
            target_len = len(vec)
        if len(vec) == target_len:
            columns[key] = vec

    if not columns:
        print("No simple vector columns found in .mat file:", path)
        return pd.DataFrame()
    return pd.DataFrame(columns)

def load_behavior_tables(root):
    """
    Recursively load subject behavior files from csv/tsv/xlsx.
    Returns one DataFrame with a source_file and subject_id column.
    """
    if root is None:
        return pd.DataFrame()
    root = Path(root)
    if not root.exists():
        return pd.DataFrame()

    files = []
    for pattern in ("*.csv", "*.tsv", "*.xlsx", "*.xls", "*.mat"):
        files.extend(root.rglob(pattern))

    tables = []
    for f in sorted(files):
        if f.name.startswith("."):
            continue
        try:
            if f.suffix.lower() == ".csv":
                d = pd.read_csv(f)
            elif f.suffix.lower() == ".tsv":
                d = pd.read_csv(f, sep="\t")
            elif f.suffix.lower() == ".mat":
                d = mat_file_to_frame(f)
            else:
                d = pd.read_excel(f)
            if d.empty:
                continue
        except Exception as e:
            print("Skipping unreadable behavior file:", f, e)
            continue

        d["source_file"] = str(f)
        d["subject_id"] = f.parent.name if f.parent != root else f.stem
        tables.append(d)

    if not tables:
        return pd.DataFrame()
    return pd.concat(tables, ignore_index=True, sort=False)

def _find_col(columns, candidates):
    lut = {c.lower().strip(): c for c in columns}
    for cand in candidates:
        if cand in lut:
            return lut[cand]
    for c in columns:
        low = c.lower().strip()
        if any(cand in low for cand in candidates):
            return c
    return None

def standardize_behavior_table(df):
    """
    Convert common subject-data schemas to:
    subject_id, correct, rt_ms, confidence
    """
    out = pd.DataFrame()
    out["subject_id"] = df["subject_id"] if "subject_id" in df else "unknown"

    correct_col = _find_col(df.columns, ["correct", "accuracy", "is_correct", "iscorrect"])
    rt_col = _find_col(df.columns, ["rt_ms", "reaction_time_ms", "response_time_ms", "rt", "reaction_time", "response_time"])
    conf_col = _find_col(df.columns, ["confidence", "conf", "conf_rating", "rating"])

    if correct_col is not None:
        out["correct"] = pd.to_numeric(df[correct_col], errors="coerce")
        if out["correct"].dropna().max() > 1:
            out["correct"] = out["correct"] / 100.0
    else:
        out["correct"] = np.nan

    if rt_col is not None:
        out["rt_ms"] = pd.to_numeric(df[rt_col], errors="coerce")
        if out["rt_ms"].dropna().median() < 20:
            out["rt_ms"] = out["rt_ms"] * 1000.0
    else:
        out["rt_ms"] = np.nan

    if conf_col is not None:
        conf = pd.to_numeric(df[conf_col], errors="coerce")
        finite = conf[np.isfinite(conf)]
        if len(finite) and (finite.max() > 1 or finite.min() < 0):
            conf = (conf - finite.min()) / (finite.max() - finite.min() + 1e-9)
        out["confidence"] = conf
    else:
        out["confidence"] = np.nan

    return out

def summarize_behavior(std_behavior):
    rows = []
    for sid, g in std_behavior.groupby("subject_id"):
        rows.append({
            "subject_id": sid,
            "n_trials": int(len(g)),
            "accuracy": float(g["correct"].mean()) if g["correct"].notna().any() else np.nan,
            "median_rt_ms": float(g["rt_ms"].median()) if g["rt_ms"].notna().any() else np.nan,
            "mean_confidence": float(g["confidence"].mean()) if g["confidence"].notna().any() else np.nan,
        })
    return pd.DataFrame(rows)

def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60, 60)))

def model_summary_for_params(params, spike_counts, true_labels, rt_ms, confidence):
    """
    Cheap readout fit on top of one Brian run.
    params = beta, lapse, rt_scale, rt_shift, conf_scale, conf_shift
    """
    beta, lapse, rt_scale, rt_shift, conf_scale, conf_shift = params
    C = spike_counts.shape[1]

    true_counts = spike_counts[np.arange(len(true_labels)), true_labels]
    masked = spike_counts.copy()
    masked[np.arange(len(true_labels)), true_labels] = -10**9
    other_counts = masked.max(axis=1)
    margin = true_counts - other_counts

    p_correct = lapse * (1.0 / C) + (1.0 - lapse) * _sigmoid(beta * margin)
    finite_rt = rt_ms[np.isfinite(rt_ms)]
    base_rt = np.nanmedian(finite_rt) if len(finite_rt) else np.nan
    base_conf = np.nanmean(confidence)

    return {
        "accuracy": float(np.nanmean(p_correct)),
        "median_rt_ms": float(rt_scale * base_rt + rt_shift) if np.isfinite(base_rt) else np.nan,
        "mean_confidence": float(np.clip(conf_scale * base_conf + conf_shift, 0.0, 1.0)),
    }

def fit_model_to_behavior_summary(subject_summary, spike_counts, true_labels, rt_ms, confidence):
    from scipy.optimize import minimize

    target = {
        "accuracy": float(subject_summary["accuracy"]),
        "median_rt_ms": float(subject_summary["median_rt_ms"]),
        "mean_confidence": float(subject_summary["mean_confidence"]),
    }

    def objective(params):
        pred = model_summary_for_params(params, spike_counts, true_labels, rt_ms, confidence)
        loss = 0.0
        if np.isfinite(target["accuracy"]):
            loss += ((pred["accuracy"] - target["accuracy"]) / 0.10) ** 2
        if np.isfinite(target["median_rt_ms"]) and np.isfinite(pred["median_rt_ms"]):
            loss += ((pred["median_rt_ms"] - target["median_rt_ms"]) / 150.0) ** 2
        if np.isfinite(target["mean_confidence"]):
            loss += ((pred["mean_confidence"] - target["mean_confidence"]) / 0.10) ** 2
        return loss

    x0 = np.array([0.20, 0.05, 1.0, 0.0, 1.0, 0.0], dtype=float)
    bounds = [
        (0.001, 5.0),  # beta
        (0.0, 0.5),    # lapse
        (0.2, 5.0),    # rt_scale
        (-500.0, 1000.0),
        (0.1, 5.0),    # conf_scale
        (-1.0, 1.0),   # conf_shift
    ]
    res = minimize(objective, x0, method="L-BFGS-B", bounds=bounds)
    pred = model_summary_for_params(res.x, spike_counts, true_labels, rt_ms, confidence)
    return res, pred

def run_behavior_fit(behavior_root):
    behavior_raw = load_behavior_tables(behavior_root)
    if behavior_raw.empty:
        print("No behavior files found under", behavior_root)
        return None, None, None

    behavior_std = standardize_behavior_table(behavior_raw)
    behavior_summary = summarize_behavior(behavior_std)
    behavior_raw.to_csv("behavior_raw_loaded.csv", index=False)
    behavior_std.to_csv("behavior_standardized_trials.csv", index=False)
    behavior_summary.to_csv("behavior_subject_summary.csv", index=False)
    display(behavior_summary)
    print("Saved behavior_raw_loaded.csv, behavior_standardized_trials.csv, behavior_subject_summary.csv")

    try:
        spike_counts = spike_counts_all
        true = y
        rts = rt_ms
        conf = confidence
    except NameError:
        spike_counts = np.load("spike_counts_all.npy")
        true = np.load("y_test_labels.npy").astype(int)
        rts = np.load("rt_ms.npy")
        conf = np.load("confidence.npy")

    fit_rows = []
    for _, row in behavior_summary.iterrows():
        res, pred = fit_model_to_behavior_summary(row, spike_counts, true, rts, conf)
        fit_rows.append({
            "subject_id": row["subject_id"],
            "loss": float(res.fun),
            "beta": res.x[0],
            "lapse": res.x[1],
            "rt_scale": res.x[2],
            "rt_shift": res.x[3],
            "conf_scale": res.x[4],
            "conf_shift": res.x[5],
            "subject_accuracy": row["accuracy"],
            "model_accuracy": pred["accuracy"],
            "subject_median_rt_ms": row["median_rt_ms"],
            "model_median_rt_ms": pred["median_rt_ms"],
            "subject_mean_confidence": row["mean_confidence"],
            "model_mean_confidence": pred["mean_confidence"],
        })

    fit_df = pd.DataFrame(fit_rows)
    fit_df.to_csv("behavior_fit_summary.csv", index=False)
    display(fit_df)
    print("Saved behavior_fit_summary.csv")
    return behavior_raw, behavior_summary, fit_df

behavior_root = path_4_class if NUM_CLASSES == 4 else path_3_class
behavior_raw, behavior_summary, behavior_fit = run_behavior_fit(behavior_root)

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# # Export Behavioral-Fit Package
# #
# This zip contains the decision outputs, metadata, behavioral data, and visualization files
# needed to inspect or re-fit the model outside this notebook.

# %% [code] {"jupyter":{"outputs_hidden":false}}
import os
import zipfile
from pathlib import Path

FIT_PACKAGE_ZIP = Path("/kaggle/working/decision_behavior_fit_package.zip") if Path("/kaggle/working").exists() else Path("decision_behavior_fit_package.zip")
INCLUDE_CLONED_BEHAVIOR_DATA_IN_ZIP = True
INCLUDE_DECISION_VIDEOS_IN_ZIP = True

def _zip_add_file(zf, path, arcname=None):
    path = Path(path)
    if path.exists() and path.is_file():
        zf.write(path, arcname or path.name)

def _zip_add_dir(zf, root, arc_prefix):
    root = Path(root)
    if not root.exists() or not root.is_dir():
        return
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        if ".git" in p.parts:
            continue
        zf.write(p, str(Path(arc_prefix) / p.relative_to(root)))

package_files = [
    "Decision.py",
    "stim_all_CALIBRATED.npy",
    "decision_input_metadata.npy",
    "decision_run_metadata.npy",
    "wang_departures_vs_original.csv",
    "class_names.npy",
    "y_test_labels.npy",
    "test_image_paths.npy",
    "decisions_all.npy",
    "spike_counts_all.npy",
    "rt_ms.npy",
    "confidence.npy",
    "evidence_sums_all.npy",
    "decision_spike_times_by_class.npy",
    "model_trial_metrics.csv",
    "behavior_raw_loaded.csv",
    "behavior_standardized_trials.csv",
    "behavior_subject_summary.csv",
    "behavior_fit_summary.csv",
]

with zipfile.ZipFile(FIT_PACKAGE_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for fname in package_files:
        _zip_add_file(zf, fname)

    if INCLUDE_DECISION_VIDEOS_IN_ZIP:
        _zip_add_dir(zf, "decision_dynamics_videos", "decision_dynamics_videos")

    if INCLUDE_CLONED_BEHAVIOR_DATA_IN_ZIP:
        if "path_4_class" in globals() and path_4_class is not None:
            _zip_add_dir(zf, path_4_class, "behavior_data/4-class/series1")
        if "path_3_class" in globals() and path_3_class is not None:
            _zip_add_dir(zf, path_3_class, "behavior_data/final series 1")

print("Saved fit package:", FIT_PACKAGE_ZIP)
print("Package size MB:", round(FIT_PACKAGE_ZIP.stat().st_size / 1024 / 1024, 2))

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# # The End