"""Freeze balanced Goal47 source groups without reading human responses."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

from behavioral.research.goal32_native_objective import bind, bound
from tools.kaggle_parallel_vision import state_lock, write_json


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT.parent / "work/pooled_human_fit_20261113_v47"
GOAL = ROOT / "research/HUMAN_FIT_GOAL_20261113_v47.json"
FIXTURES = {
    "3class": ("goal42-k3-lower-layer-extract-20261112t061524z", "4fcfaf990b95ad2e097c3ec89fdc24367cfa9bf999f78ab6a408f7f60af97560"),
    "4class": ("goal40-k4-lower-layer-extract-20261112t042436z", "4714a6bc56f3b3ace1446633e56af695946c0f89e2578212802c1929584dc557"),
}
LEVELS = {.68, .74, .8, .86, .92}
PER_CLASS = 6


def rank(task, source):
    return sha256(f"goal47-regional-timing|seed=0|{task}|{source}".encode()).digest()


def select(task, rows, fold):
    sources = defaultdict(list)
    labels = defaultdict(list)
    for row in rows:
        sources[row["source_id"]].append(row)
    if (set(sources) != set(fold["train_ids"]) or set(sources) & set(fold["validation_ids"])
            or len({row["index"] for row in rows}) != len(rows)):
        raise ValueError("Fixture must cover exactly the original TRAIN sources")
    for name, cells in sources.items():
        groups = {row["label"] for row in cells}
        if len(groups) != 1 or len(cells) != len(LEVELS) or {row["noise_level"] for row in cells} != LEVELS:
            raise ValueError("Each source must have one true class and all five masks")
        labels[next(iter(groups))].append(name)
    if set(labels) != set(range(int(task[0]))):
        raise ValueError("Original class ordering required")
    ranked = [sorted(names, key=lambda name: rank(task, name)) for _, names in sorted(labels.items())]
    if any(len(names) < 2 * PER_CLASS for names in ranked):
        raise ValueError("Screen and confirmation require distinct source groups")
    result = {}
    for name, offset in (("screen", 0), ("confirm", PER_CLASS)):
        selected = sorted(source for group in ranked for source in group[offset:offset + PER_CLASS])
        result[f"{name}_sources"] = selected
        result[f"{name}_indices"] = sorted(row["index"] for source in selected for row in sources[source])
    return dict(**result, sources_per_class_per_panel=PER_CLASS, train_signature=fold["train_signature"])


def run(output):
    goal = bind(GOAL)
    spec = bound(goal)
    protocol = bound(spec["original_protocol"])
    tasks = {}
    for task, (folder, digest) in FIXTURES.items():
        ref = dict(path=str(ROOT / "dist/kaggle_parallel_vision" / folder / "fixture.json"), sha256=digest)
        fixture = bound(ref)
        fold = protocol["tasks"][task]["folds"]["source"][0]
        tasks[task] = dict(fixture=ref, **select(task, fixture["rows"], fold))
    output = output.resolve()
    if output.parent != OUT.resolve():
        raise ValueError("Save the immutable panel in the Goal47 work directory")
    with state_lock(output):
        if output.exists():
            raise FileExistsError(output)
        write_json(output, dict(schema="goal47_regional_timing_train_panel_v1", status="locked_before_candidate_features",
            goal=goal, protocol=spec["original_protocol"], source=bind(__file__), context="source_0",
            selection="Ascending SHA256 of goal47-regional-timing|seed=0|<task>|<source_id> within each true class.",
            noise_levels=sorted(LEVELS), tasks=tasks, human_outcomes_opened=False))
    print(bind(output))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT / "panel_01.json")
    run(parser.parse_args().output)
