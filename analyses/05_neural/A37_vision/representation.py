"""Aggregate frozen R10 Conv3 first events. No decoder or parameters are fitted."""
from argparse import ArgumentParser
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

CATALOG = Path(__file__).resolve().parents[2]
PUBLIC = CATALOG.parent / 'publication' / 'r10'
BEHAVIOR = CATALOG / '01_behavior' / 'A36_human' / 'files'
LEVELS = (68, 74, 80, 86, 92)
PCT = 100 / 90_000


def rows(path, task):
    with path.open(encoding='utf8', newline='') as stream:
        return [r for r in csv.DictReader(stream) if r['task'] == task]


def require(value, message):
    if not value:
        raise ValueError(message)


def read_task(assets, task):
    key = f'{task}/conv3_first_bin.npz'
    expected = json.loads((PUBLIC / 'artifact_sha256.json').read_bytes())
    require(hashlib.sha256((assets/key).read_bytes()).hexdigest() == expected[key],
            'Conv3 file differs from R10')
    with np.load(assets/key, allow_pickle=False) as z:
        bins = z['first_bin']
        np.testing.assert_array_equal(z['index'], np.arange(len(bins)))
        np.testing.assert_array_equal(z['geometry'], [30, 400, 15, 15])
        require(z['task'].item() == task and z['schema'].item() == 'conv3_spatial_first_bins_v1'
                and bins.shape == (180 * int(task[0]), 90000) and bins.dtype == np.uint8
                and bins.max() <= 30 and bins.any(axis=1).all(), 'Unexpected Conv3 coding')
    with np.load(PUBLIC/'reference/aggregate_reference.npz', allow_pickle=False) as z:
        names, label, level, src = (z[task+'__'+field] for field in
                                    ('classes', 'labels', 'noise', 'source_id'))
    ids = np.array([s.split('-')[0] for s in src])
    n_obj = 29 if task == '3class' else 39
    require(len(np.unique(ids)) == n_obj, 'Unexpected object count')
    split = json.loads((PUBLIC/task/'split.json').read_bytes())
    for field in ('training_sources', 'validation_sources', 'probe_sources'):
        other = set(split[field])
        require(not other.intersection(src) and set(ids) <= {s.split('-')[0] for s in other},
                'Source overlap differs from the release')
    for lv in LEVELS:
        mask = level == lv
        np.testing.assert_array_equal(np.sort(src[mask]), np.unique(src))
        np.testing.assert_array_equal(np.unique(ids[mask]), np.unique(ids))
        np.testing.assert_array_equal(np.bincount(label[mask]), np.full(len(names), 36))
    return bins, names, label, level, ids


def mean_by_object(values, obj, n):
    result = np.zeros((n, values.shape[1]), dtype=float)
    np.add.at(result, obj, values)
    return result / np.bincount(obj)[:, None]


def profiles(task, names, first, label, level, ids, out):
    archived = rows(CATALOG/'05_neural/A35_activation/files/conv3_profile.csv', task)
    require(len(archived) == len(LEVELS), 'A35 requires five profiles per task')
    fields = ['active_by_bin30_pct', 'active_by_bin5_pct', 'mean_first_bin_among_responders']
    # Each feature has at most one nonzero first-event bin. Bin zero means silent.
    hist = np.stack([np.bincount(row, minlength=31) for row in first])
    active = hist[:, 1:].cumsum(1)
    latency = hist[:, 1:] @ np.arange(1, 31) / active[:, -1]
    metrics = np.column_stack((active[:, -1]*PCT, active[:, 4]*PCT, latency, hist[:, 0]*PCT,
                               hist[:, 1:]*PCT, active*PCT))
    ends = {}
    for lv in LEVELS:
        for group in [-1, *range(len(names))]:
            chosen = (level == lv) & ((group < 0) | (label == group))
            unique, obj = np.unique(ids[chosen], return_inverse=True)
            by_obj = mean_by_object(metrics[chosen], obj, len(unique))
            values = by_obj.mean(axis=0)
            keys = dict(task=task, replacement_pct=lv, category='all' if group < 0 else names[group],
                        n_images=int(chosen.sum()), n_objects=len(unique))
            out['profile'].append(dict(**keys, **dict(zip(fields, values[:3])), silent_pct=values[3]))
            np.testing.assert_allclose(values[0]+values[3], 100, atol=1e-10, rtol=0)
            np.testing.assert_allclose(values[4:34].cumsum(), values[34:], atol=1e-10, rtol=0)
            for t in range(1, 31):
                out['time'].append(dict(**keys, bin=t, active_pct=values[33+t], new_pct=values[3+t]))
            if group < 0:
                ref = next(r for r in archived if int(r['replacement_pct']) == lv)
                actual = [chosen.sum(), len(unique), *values[:3]]
                expected = [float(ref[f]) for f in ['n_images', 'n_objects', *fields]]
                np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=0)
            if lv == 68:
                ends[group] = unique, by_obj[:, :3]
            elif lv == 92:
                baseline_ids, baseline = ends[group]
                np.testing.assert_array_equal(unique, baseline_ids)
                for field, change in zip(fields, (by_obj[:, :3]-baseline).T):
                    omit = (change.sum() - change) / (len(unique)-1)
                    out['change'].append(dict(task=task, category=keys['category'], metric=field,
                        n_objects=len(unique), change_92_minus_68=change.mean(),
                        objects_increased=int((change > 0).sum()), objects_decreased=int((change < 0).sum()),
                        leave_one_out_min=omit.min(), leave_one_out_max=omit.max()))


def similarities(task, names, first, label, level, ids, out):
    rates = {(int(r['replacement_pct']), r['target'], r['response']): float(r['response_pct'])
             for r in rows(BEHAVIOR/'choices.csv', task)}
    for lv in LEVELS:
        keep = level == lv
        bins, cats = first[keep], label[keep]
        objects, idx, obj = np.unique(ids[keep], return_index=True, return_inverse=True)
        n = len(objects)
        oid = cats[idx]
        np.testing.assert_array_equal(oid[obj], cats)
        a, b = np.triu_indices(len(bins), k=1)
        code = np.minimum(obj[a], obj[b])*n + np.maximum(obj[a], obj[b])
        member1, member2 = np.triu_indices(n)
        left, right = oid[member1], oid[member2]
        pair_keys = member1*n + member2
        masks = {'same_object': member1 == member2,
                 'same_category': (member1 != member2) & (left == right),
                 'other_category': left != right}
        for t in range(1, 31):
            spatial = ((bins > 0) & (bins <= t)).astype(np.float32)
            # Integer overlaps <= 90,000 are exact even in float32. Channel products
            # can exceed that bound, so accumulate those in float64.
            channel = spatial.reshape(len(bins), 400, 225).sum(axis=2, dtype=np.float64)
            for rep, data in [('spatial', spatial), ('channel', channel)]:
                gram = (data @ data.T).astype(np.float64)
                scale = np.sqrt(gram.diagonal())
                ok = (scale[a] > 0) & (scale[b] > 0)
                u, v = a[ok], b[ok]
                sim = gram[u, v] / (scale[u]*scale[v])
                require(np.all((sim >= 0) & (sim <= 1+1e-12)), 'Invalid cosine')
                count = np.bincount(code[ok], minlength=n*n)[pair_keys]
                summed = np.bincount(code[ok], weights=sim, minlength=n*n)[pair_keys]
                means = summed / np.maximum(count, 1)
                base = dict(task=task, replacement_pct=lv, bin=t, representation=rep)
                for relation, mask in masks.items():
                    valid = mask & (count > 0)
                    out['similarity'].append(dict(**base, relation=relation,
                        n_images=int((scale > 0).sum()), n_image_pairs=count[mask].sum(),
                        n_object_pairs=int(valid.sum()), cosine=means[valid].mean() if valid.any() else ''))
                if t not in (5, 30):
                    continue
                require(len(np.unique(obj[scale > 0])) == n, 'An object has no active views')
                for j, target in enumerate(names):
                    for k, response in enumerate(names):
                        if j == k:
                            continue
                        mask = ((left == j) & (right == k)) | ((left == k) & (right == j))
                        require((count[mask] > 0).all(), 'Incomplete cross-category support')
                        out['pairs'].append(dict(**base, target=target, response=response,
                            n_image_pairs=count[mask].sum(), n_object_pairs=mask.sum(),
                            cosine=means[mask].mean(), response_pct=rates[lv, target, response]))


def correspondence(task, names, out):
    # Center both metrics across the rivals of each target at each level.
    for t in (5, 30):
        for rep in ('spatial', 'channel'):
            by_key = [r for r in out['pairs'] if r['task'] == task and r['bin'] == t
                      and r['representation'] == rep]
            groups = []
            hits = 0
            unique = 0
            for lv in LEVELS:
                for target in names:
                    data = np.array([[r['cosine'], r['response_pct']] for r in by_key
                                     if r['replacement_pct'] == lv and r['target'] == target])
                    require(len(data) == len(names)-1, 'Missing rival')
                    groups.append(data-data.mean(axis=0))
                    top = data == data.max(axis=0)
                    if np.all(top.sum(axis=0) == 1):
                        unique += 1
                        hits += int(np.all(top, axis=1).any())
            x, y = np.vstack(groups).T
            a, b = np.array([[v['cosine'],v['response_pct']] for v in by_key]).T
            raw = np.corrcoef(a,b)[0,1] if a.std() and b.std() else ''
            r = np.corrcoef(x, y)[0, 1] if x.std() and y.std() else ''
            out['correspondence'].append(dict(task=task, bin=t, representation=rep,
                ordered_rivals=len(x), target_level_groups=len(groups), unique_top_groups=unique,
                matching_top_groups=hits, raw_r=raw, centered_r=r))


def main(assets, dest):
    out = {k: [] for k in ('profile', 'time', 'change', 'similarity', 'pairs', 'correspondence')}
    for task in ('3class', '4class'):
        inputs = read_task(assets, task)
        profiles(task, inputs[1], inputs[0], *inputs[2:], out)
        similarities(task, inputs[1], inputs[0], *inputs[2:], out)
        correspondence(task, inputs[1], out)
    dest.mkdir(parents=True, exist_ok=True)
    for name, results in out.items():
        with (dest/f'representation_{name}.csv').open('w', encoding='utf8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=results[0], lineterminator='\n')
            writer.writeheader()
            writer.writerows(results)
    print('Verified both archived event arrays and ten A35 profiles. Exported aggregate summaries.')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--assets', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    kwargs = parser.parse_args()
    main(kwargs.assets, kwargs.out)
