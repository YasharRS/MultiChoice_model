"""Public consistency checks on A49 aggregate results."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd


def verify(folder):
    tab = pd.read_csv(folder / "paired.csv")
    coverage = pd.read_csv(folder / "coverage.csv")
    keys = ["scenario", "endpoint", "replacement_pct"]
    assert len(tab) == 48 and len(coverage) == 30
    assert not tab.duplicated(keys).any() and not coverage.duplicated(keys).any()
    assert (coverage.shared <= coverage[["available3", "available4"]].min(axis=1)).all()
    assert (coverage.shared >= coverage.available3 + coverage.available4 - coverage.registered).all()
    for col, diff in {
        "human4_minus_3": tab.human4 - tab.human3,
        "wang4_minus_3": tab.wang4 - tab.wang3,
        "gap3": tab.wang3 - tab.human3,
        "gap4": tab.wang4 - tab.human4,
        "gap_change": tab.gap4 - tab.gap3,
        "mae_change": tab.image_mae4 - tab.image_mae3,
    }.items():
        np.testing.assert_allclose(tab[col], diff, atol=1e-6, rtol=0)
    for _, group in tab.groupby(keys[:2]):
        total = group[group.replacement_pct == "all"].iloc[0]
        levels = group[group.replacement_pct != "all"]
        assert len(levels) == 5 and levels.images.sum() == total.images
        for col in ["human3", "human4", "wang3", "wang4", "image_mae3", "image_mae4"]:
            np.testing.assert_allclose(total[col], np.average(levels[col], weights=levels.images),
                                       atol=1e-6, rtol=0)
    tab.loc[tab.scenario == "exclude_schedule_conflict", "scenario"] = "primary"
    link = tab.merge(coverage, on=keys, validate="many_to_one")
    assert len(link) == len(tab)
    assert (link.images == link.shared).all() and (link.objects_x == link.objects_y).all()
    acc = tab[(tab.endpoint == "accuracy_pct") & (tab.scenario == "primary")]
    assert (acc.wang4_minus_3 > 0).all() and (acc.human4_minus_3 > 0).all()
    assert (acc.mae_change < 0).all()
    assert (acc[acc.replacement_pct == "all"].mae_change_objects_negative == 9).all()
    print("Verified paired estimates, coverage and aggregation across replacement levels.")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path(__file__).resolve().parent / "files")
    verify(parser.parse_args().folder)
