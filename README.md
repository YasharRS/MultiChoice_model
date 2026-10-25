# Multichoice model

This repository preserves both original GitHub projects in one Git history.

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
