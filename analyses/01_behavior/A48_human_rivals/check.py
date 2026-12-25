"""Check the split estimator against explicit pairs and public table identities."""
import csv
import numpy as np
from agreement import HERE, prepare, score, check_by_pairs

rng = np.random.default_rng(48)
for k in (3, 4):
    a,b,w = (rng.integers(0, 4, size=(n, 14, k)).astype(float) for n in (3, 3, 1))
    a[:, 0, :] = 0
    groups = np.repeat([0, 1, 2], [6, 7, 1])
    objects = np.arange(14)
    d = prepare((a,b,w), groups, objects)
    v = score(d)
    check_by_pairs(d, v)
    np.testing.assert_allclose(score(prepare((b,a,w), groups, objects)), v)
    np.testing.assert_allclose(score(prepare((a,a,a), groups, objects))[:,10:], 0)
    # Explicitly repeat images and compare against integer multiplicity weights.
    mult = np.arange(14) % 3
    ids = np.repeat(objects, mult)
    expanded = prepare(tuple(x[:,ids] for x in (a,b,w)), groups[ids], objects[ids])
    np.testing.assert_allclose(score(d, np.tile(mult,(3,1)))[:,4:],score(expanded)[:,4:],atol=1e-10)
with (HERE/'files/agreement.csv').open(encoding='utf8') as f:
    rows=list(csv.DictReader(f))
assert len(rows)==9
for row in rows:
    for pair in ('hh','hw'):
        if row[pair+'_match']:
            val = float(row[pair+'_match'])-float(row[pair+'_reference'])
            assert abs(val-float(row[pair+'_excess']))<1e-6
    if row['hh_minus_hw']:
        assert abs(float(row['hh_excess'])-float(row['hw_excess'])-float(row['hh_minus_hw']))<1e-6
print('Pairing, symmetry, multiplicity and aggregate checks passed.')
