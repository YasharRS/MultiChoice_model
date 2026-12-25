"""Paired human and Wang contrasts for images shared by two R10 tasks."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
A40 = HERE.parent / "A40_fit"
sys.path.insert(0, str(A40))
import images as ref


def load(data, k):
    task = f"{k}class"
    cats, cell, _, mask, _, df, model, _ = ref.load(data, task)
    n = len(cell)
    with np.load(ref.RELEASE / "reference/aggregate_reference.npz") as z:
        views = z[task + "__source_id"]
    rows = json.loads((ref.RELEASE / task / "extraction.json").read_bytes())["rows"]
    assert len(rows) == n
    for i, r in enumerate(rows):
        assert (i, cell[i] // 5, ref.LEVELS[cell[i] % 5]) == (r["index"], r["label"], r["noise"])
    idx = pd.Index([r["image_sha256"] for r in rows], name="digest")
    assert idx.is_unique and idx.str.fullmatch("[a-f0-9]{64}").all()
    tab = pd.DataFrame(dict(view=views, obj=[s.split("-")[0] for s in views],
                            category=cats[cell // 5], level=np.array(ref.LEVELS)[cell % 5],
                            c1=mask.astype(bool)), index=idx)
    _, _, h = ref.human(df, n, k)
    clean = df.loc[~df.metadata_source_conflict]
    assert clean.subject_id.nunique() == (19 if k == 3 else 20)
    alt = clean.groupby("vision_sample_index")[["correct", "decision_time_s", "confidence_0_100"]]
    h_alt = alt.mean().reindex(range(n)).to_numpy() * [100., 1000., 1.]
    assert np.isfinite(h_alt).all()
    count = np.isfinite(model).sum(axis=1)
    m = np.divide(np.nansum(model, axis=1), count, out=np.full_like(h, np.nan), where=count > 0)
    # Reconstruct the original separate task supports before pairing.
    checks = pd.read_csv(A40 / "files/images_cells.csv")
    for j, e in enumerate(ref.ENDPOINTS):
        tab["full_" + e] = count[:, j] == 10
        tab["h_" + e], tab["alt_" + e], tab["m_" + e] = h[:, j], h_alt[:, j], m[:, j]
        for level in ref.LEVELS:
            use = (tab.category == "cow") & (tab.level == level) & np.isfinite(m[:, j])
            if e == "confidence":
                use &= tab.c1
            r = checks[(checks.task == task) & (checks.category == "cow") &
                       (checks.endpoint == e) & (checks.replacement_pct == level)].iloc[0]
            assert use.sum() == r.matched_images
            ref.check([h[use, j].mean(), m[use, j].mean()], [r.human_mean, r.wang_mean])
    return tab


def summarize(values, obj):
    h3, m3, h4, m4 = values.T
    g3, g4 = m3 - h3, m4 - h4
    change = g4 - g3
    ae = np.abs(g4) - np.abs(g3)
    objects = np.unique(obj)
    x = np.column_stack((change, ae))
    means = np.array([x[obj == o].mean(axis=0) for o in objects])
    result = dict(images=len(x), objects=len(objects), human3=h3.mean(), wang3=m3.mean(),
                  human4=h4.mean(), wang4=m4.mean(), human4_minus_3=(h4-h3).mean(),
                  wang4_minus_3=(m4-m3).mean(), gap3=g3.mean(), gap4=g4.mean(),
                  image_mae3=np.abs(g3).mean(), image_mae4=np.abs(g4).mean())
    ref.check(result["wang4_minus_3"]-result["human4_minus_3"], change.mean())
    for i, key in enumerate(("gap_change", "mae_change")):
        result[key] = x[:, i].mean()
        result[key + "_equal_object"] = means[:, i].mean()
        result[key + "_objects_positive"] = int((means[:, i] > 1e-9).sum())
        result[key + "_objects_negative"] = int((means[:, i] < -1e-9).sum())
        if len(objects) > 1:
            leave = [x[obj != o, i].mean() for o in objects]
            result[key + "_loo_min"] = min(leave)
            result[key + "_loo_max"] = max(leave)
    return result


def run(data, out):
    a, b = load(data, 3), load(data, 4)
    shared = a.index.intersection(b.index)
    a, b = a.loc[shared], b.loc[shared]
    assert len(shared) == 180 and a.category.eq("cow").all()
    pd.testing.assert_frame_equal(a[["view","obj","level","category"]], b[["view","obj","level","category"]])
    assert a.obj.nunique() == 9 and a.view.nunique() == 36
    assert (pd.crosstab(a.view, a.level).to_numpy() == 1).all()
    paired, coverage = [], []
    for endpoint in ref.ENDPOINTS:
        for scenario in ("primary", "exclude_schedule_conflict", "without_c1", "complete_departure"):
            if scenario == "complete_departure" and endpoint != "departure_ms":
                continue
            if scenario == "without_c1" and endpoint != "confidence":
                continue
            human = ("alt_" if scenario == "exclude_schedule_conflict" else "h_") + endpoint
            model = "m_" + endpoint
            x = np.column_stack([a[human], a[model], b[human], b[model]])
            ok3, ok4 = np.isfinite(x[:, 1]), np.isfinite(x[:, 3])
            if scenario == "complete_departure":
                ok3 &= a["full_" + endpoint].to_numpy()
                ok4 &= b["full_" + endpoint].to_numpy()
            if endpoint == "confidence" and scenario != "without_c1":
                ok3 &= a.c1.to_numpy()
                ok4 &= b.c1.to_numpy()
            for level in ("all", *ref.LEVELS):
                at = np.ones(len(a), bool) if level == "all" else a.level.to_numpy() == level
                both = at & ok3 & ok4
                desc = dict(scenario=scenario, endpoint=endpoint, replacement_pct=level)
                if scenario != "exclude_schedule_conflict":
                    coverage.append(dict(**desc, registered=at.sum(), available3=(at & ok3).sum(),
                                         available4=(at & ok4).sum(), shared=both.sum(),
                                         objects=a.obj[both].nunique()))
                if both.any():
                    paired.append(dict(**desc, **summarize(x[both], a.obj.to_numpy()[both])))
    out.mkdir(exist_ok=True, parents=True)
    for name, rows in (("paired", paired), ("coverage", coverage)):
        pd.DataFrame(rows).to_csv(out / f"{name}.csv", index=False, float_format="%.10g", lineterminator="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    run(args.data, args.out)
