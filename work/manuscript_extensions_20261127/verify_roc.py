"""Independent exact-pair and area checks for the equal-unit ROC estimator."""
import itertools
import numpy as np
from behavior_analysis import roccurve, mean_roc, load_task, as_frame, read, OUT, pd


def pairs(c, s):
    c, s = np.asarray(c, bool), np.asarray(s, float)
    pos = s[c & np.isfinite(s)]
    neg = s[~c & np.isfinite(s)]
    if not len(pos) or not len(neg):
        return np.nan
    return ((pos[:, None] > neg).mean() + .5 * (pos[:, None] == neg).mean())


def test_small_samples():
    curves, areas = [], []
    for c in itertools.product([False, True], repeat=4):
        for s in itertools.product([0, 1, 2, np.nan], repeat=4):
            curves.append(roccurve(c, s))
            areas.append(pairs(c, s))
    _, record = mean_roc(curves, areas)
    assert np.isclose(record['area'], .5)
    assert roccurve([], []) is None
    for c, s in [([1,0],[1,0]), ([1,0],[0,1]), ([1,0],[0,0]), ([1,0,1],[2,1,0])]:
        x, r = mean_roc([roccurve(c,s)], [pairs(c,s)])
        assert r['area'] == pairs(c,s)
        assert (x[0],r['mean'][0],x[-1],r['mean'][-1]) == (0,0,1,1)


def verify():
    data = read(OUT/'data/behavior_analysis.json')
    checks = []
    for task in ('3class', '4class'):
        ref, a, h, meta = load_task(task)
        for who, fr in [('human', h.rename(columns={'subject':'unit'})),('model', as_frame(a))]:
            r = data['tasks'][task][who]
            auc = [pairs(q.correct, q.C) for _, q in fr.groupby('unit', sort=True)]
            np.testing.assert_allclose(auc, r['AUROC2_overall_units'], atol=1e-12, rtol=0)
            x = np.array(r['ROC_grid'])
            y = np.array(r['ROC']['mean'])
            assert (x[0],y[0],x[-1],y[-1]) == (0,0,1,1)
            assert np.all(np.diff(x)>=0) and np.all(np.diff(y)>=-1e-14)
            area = np.sum(np.diff(x)*(y[1:]+y[:-1])*.5)
            np.testing.assert_allclose(area, np.mean(auc), atol=1e-12, rtol=0)
            checks.append(dict(task=task, population=who, units=len(auc), vertices=len(x),
                               pairwise_AUC=np.mean(auc), mean_ROC_area=area,
                               absolute_error=abs(area-np.mean(auc)), pandas=pd.__version__))
    return pd.DataFrame(checks)


if __name__ == '__main__':
    test_small_samples()
    checks = verify()
    print(checks.to_string(index=False))
    checks.to_csv(OUT/'data/ROC_verification.csv',index=False)

