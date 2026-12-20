"""Replay the accepted three-choice edits and check the selected four-choice loss."""
import argparse
import json
from pathlib import Path
import sys

import temporal_optimizer as early
import unit_optimizer_v2 as whole
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from replay import read, verify_release


def pools(folder):
    with np.load(folder / 'selected_pools.npz', allow_pickle=False) as a:
        return [set(a[name + '_neuron_ids_0'].tolist()) for name in a['classes']]


def three(folder, search):
    spec = read(HERE / 'starts3.json')
    data = early.load_data(folder / 'conv3_first_bin.npz')
    candidates, ranks = early.rank_candidates(data)
    groups = []
    for by_time in ranks:
        order = []
        for j in range(192):
            for ids in (by_time[0], by_time[1], by_time[-1]):
                if j < len(ids) and int(ids[j]) not in order:
                    order.append(int(ids[j]))
        groups.append(set(order[:24]))
    assert list(map(len, groups)) == [24] * 3
    if search:
        groups, state, edits, _ = early.optimize(data, candidates, groups,
            spec['config'], search / '3class', max_steps=220)
        assert len(edits) == 132
    else:
        assert len(spec['moves']) == 132
        events = early.unit_events(data['first'], groups)
        previous = float(early.losses(early.state(events, data)['means'], data, spec['config']))
        for choice, unit, sign, removed, objective in spec['moves']:
            group = groups[choice]
            if removed is not None:
                group.remove(removed)
                whole.base.apply_event(events, data['first'], choice, removed, -1)
            if sign == 1:
                assert unit in candidates[choice] and unit not in group
                group.add(unit)
            else:
                assert sign == -1 and len(group) > 1
                group.remove(unit)
            whole.base.apply_event(events, data['first'], choice, unit, sign)
            state = early.state(events, data)
            actual = float(early.losses(state['means'], data, spec['config']))
            assert abs(objective - actual) < 1e-10 and actual < previous
            previous = actual
    assert groups == pools(folder)
    print('3class:', early.describe(state, data, spec['config'], groups)['loss'], 'loss, 132 moves')


def four(folder, search):
    starts = read(HERE / 'starts4.json')
    with np.load(folder / 'conv3_first_bin.npz', allow_pickle=False) as f:
        first = f['first_bin']
    with np.load(HERE.parent / 'reference/aggregate_reference.npz', allow_pickle=False) as ref:
        labels = ref['4class__labels']
        group = labels * 5 + np.searchsorted([68, 74, 80, 86, 92], ref['4class__noise'])
        cells = dict(labels=labels, group=group, indices=[np.flatnonzero(group == c)
                     for c in range(20)], target=ref['4class__human_accuracy'])
    with np.load(HERE / 'eligible4.npz', allow_pickle=False) as f:
        eligible = [f[f'ids_{i}'] for i in range(4)]
    selected = pools(folder)
    assert all(g.issubset(set(ids)) for g, ids in zip(selected, eligible))
    best = min(range(6), key=lambda i: starts[i]['MSE'])
    assert best == 3
    result = whole.make_state(whole.unit_events(first, selected), cells)
    assert abs(result['loss'] - starts[best]['MSE']) < 1e-12
    print('4class:', result['loss'], 'MSE, selected start', best)
    if search:
        for i, start in enumerate(starts):
            current = whole.optimize(first, eligible, cells, start['initial_supports'], start_id=i)
            (search / f'4class-start-{i}.json').write_text(json.dumps(current, indent=2), encoding='utf8')
            assert abs(current['MSE'] - start['MSE']) < 1e-12
            if i == best:
                assert list(map(set, current['supports'])) == selected


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run with Python assertions enabled')
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--assets', type=Path, required=True)
    cli.add_argument('--task', choices=('3class', '4class', 'both'), default='both')
    cli.add_argument('--search', type=Path, help='New output folder for an optional expensive search')
    args = cli.parse_args()
    if args.search:
        args.search.mkdir(parents=True, exist_ok=False)
    for task, run in [('3class', three), ('4class', four)]:
        if args.task in (task, 'both'):
            verify_release(task, args.assets, inputs_only=True)
            run(args.assets / task, args.search)
