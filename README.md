# Multichoice model

This repository preserves both original GitHub projects in one Git history.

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
The original source files below remain unchanged.

| Original project | Original main commit | Preserved file |
| --- | --- | --- |
| `Multichoice_model` | `2bcde052565d9baf3e32c6169f3c02c18fe36855` | [`multichoice-model.py`](multichoice-model.py) |
| `MC-project` | `bfb2d23b4f96fcf6e3f101fed035d9ef1d7a6064` | [`legacy/MC-project/multichoice_model.py`](legacy/MC-project/multichoice_model.py) |

The original `MC-project` `.gitignore` is preserved at
[`legacy/MC-project/.gitignore`](legacy/MC-project/.gitignore). Both original
commits are parents or ancestors of the merge commit, so their full Git
histories remain available.

`multichoice-model.py` is a Kaggle notebook export of
`Multi_Alternative_DM` version 34. Despite its `.py` suffix, its contents are
notebook JSON. The older `MC-project` file is a Jupytext-style Python export.
They contain overlapping vision code and different decision and behavioral-fit
implementations. Keeping both files preserves those alternatives; it does not
select or combine their scientific methods into one runnable pipeline.

Later Kaggle versions 35 and 36 are not part of either original GitHub commit.
