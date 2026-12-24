"""Compare support for confidence predictions with the manuscript's paired-image sample."""
import numpy as np
import pandas as pd
from predict import OUT, A40, Locations, data, fit, BLOCKS


def main():
    rows = []
    for k in (3, 4):
        task = f"{k}class"
        _, cell, group, mask, y, _, blocks, _ = data(k)
        model = A40.load(Locations(), task)[6]
        matched = mask & np.isfinite(model[:, :, 2]).any(axis=1)
        assert matched.sum() == {3: 415, 4: 556}[k]
        screens = {"C1": mask, "matched": matched, "all_DT3": np.ones_like(mask, dtype=bool)}
        for screen, ok in screens.items():
            pred = fit([x[ok] for x in blocks], y[ok, 2], cell[ok], group[ok], .1, "object")
            mse = np.square(pred - y[ok, 2, None]).mean(axis=0)
            row = dict(task=task, screen=screen, images=int(ok.sum()),
                       full_gain=100 * (1 - mse[1] / mse[0]))
            for j, block in enumerate(BLOCKS):
                row[block] = 100 * (mse[j + 2] - mse[1]) / mse[0]
            rows.append(row)
    result = pd.DataFrame(rows)
    primary = pd.read_csv(OUT / "summary.csv").query("endpoint == 'confidence'")
    for row in result.query("screen == 'C1'").to_dict("records"):
        ref = primary[primary.task == row["task"]].set_index("block").loc[BLOCKS]
        np.testing.assert_allclose(row["full_gain"], ref.full_gain)
        np.testing.assert_allclose([row[b] for b in BLOCKS], ref.unique_gain)
    result.to_csv(OUT / "confidence_support.csv", index=False, float_format="%.9g")
    print(result.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
