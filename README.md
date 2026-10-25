# Multichoice model

This repository has one active notebook and preserves both original projects
in Git history.

## Combined notebook

[`multichoice_model_merged.ipynb`](multichoice_model_merged.ipynb) contains all
83 cells from the original priority v34 notebook and all 75 cells from the
MC-project notebook. It offers two exclusive execution modes in its first code
cell:

- `MERGED_PIPELINE = "priority_v34"` runs the v34 vision-to-Wang behavioral-fit pipeline.
- `MERGED_PIPELINE = "legacy_mc"` runs the older vision, Brian2 decision, and behavioral-fit pipeline.

The default is `None`, so Run All stops before either pipeline makes changes.
Choose a mode and restart the kernel before running it or switching modes.
Original cells are tagged with their source commit and cell index. Notebook
outputs are cleared so results from different runs are not mistaken for results
of the combined notebook. The two modes preserve distinct scientific methods;
they do not silently mix their decision parameters.

The combined copy updates the legacy behavior-data paths to the current
`MultiChoice_project` analysis branch and uses separate legacy working folders.
The two modes preserve distinct scientific methods; the notebook does not
silently mix their decision parameters.

## Original sources

The original files were removed from the current tree after the combined
notebook was verified. Their exact contents and full commit histories remain
reachable through this repository:

| Original project | Commit | Historical file |
| --- | --- | --- |
| `Multichoice_model` | `2bcde052565d9baf3e32c6169f3c02c18fe36855` | [`multichoice-model.py`](https://github.com/YasharRS/Multichoice_model/blob/2bcde052565d9baf3e32c6169f3c02c18fe36855/multichoice-model.py) |
| `MC-project` | `bfb2d23b4f96fcf6e3f101fed035d9ef1d7a6064` | [`multichoice_model.py`](https://github.com/YasharRS/Multichoice_model/blob/bfb2d23b4f96fcf6e3f101fed035d9ef1d7a6064/multichoice_model.py) |

The original `MC-project` `.gitignore` is also in its historical commit. Both
original commits are ancestors of this repository's main branch. The v34 file
is notebook JSON despite its `.py` suffix; the MC-project file is a Jupytext
Python export.

Later Kaggle versions 35 and 36 are not part of either original GitHub commit.
