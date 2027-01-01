"""Reproduce the one-versus-three human error comparison from the workspace export.

No participant rows or image identifiers are written. Requires numpy and pandas.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

HERE = Path(__file__).absolute().parent
ROOT = HERE.parents[3]
TABLE = ROOT/'output/behavioral_DT3_C1_20261118_01/data/behavioral_4class_DT3_C1.csv'
SEED = 20270101
B = 10000
LEVELS = [68, 74, 80, 86, 92]
KEYS = ['noise', 'n', 'correct']


def image_data():
    digest = hashlib.sha256(TABLE.read_bytes()).hexdigest()
    assert digest == 'fc04402311b6998e835ea032c7b06f78773c20e69cc02afe53b0df99ecd879eb'
    columns = ['subject_id', 'vision_sample_index', 'source_id', 'noise_level',
               'choice_vision', 'true_label_vision', 'valid_choice', 'valid_DT',
               'valid_C', 'decision_time_s', 'confidence_0_100']
    t = pd.read_csv(TABLE, usecols=columns)
    assert len(t) == 14324 and t.subject_id.nunique() == 20
    assert not t.duplicated(['vision_sample_index','subject_id']).any()
    assert t.valid_choice.all() and t.valid_DT.all() and t.valid_C.sum() == 11117
    result = []
    for _,g in t.groupby('vision_sample_index'):
        assert g.noise_level.nunique() == g.source_id.nunique() == g.true_label_vision.nunique() == 1
        y = int(g.true_label_vision.iloc[0])
        counts = np.bincount(g.choice_vision.astype(int), minlength=4)
        err = np.delete(counts, y)
        result.append(dict(noise=int(round(100*g.noise_level.iloc[0])), category=y,
            obj=g.source_id.iloc[0].split('-')[0], n=len(g), correct=counts[y],
            errors=err.sum(), occupied=(err>0).sum(), largest=err.max(),
            DT_ms=1000*g.decision_time_s.mean(), confidence=g.loc[g.valid_C,'confidence_0_100'].mean()))
    f = pd.DataFrame(result)
    assert f.groupby('noise').size().tolist() == [144]*5
    labels, f['oid'] = np.unique(f.obj, return_inverse=True)
    assert len(labels) == 39
    return f, digest


def weights(f):
    rng = np.random.default_rng([SEED,4])
    w = np.ones((B+1,39))
    for c in range(4):
        ids = np.unique(f.loc[f.category==c,'oid'])
        w[1:,ids] = rng.multinomial(len(ids), np.full(len(ids),1/len(ids)), B)
    assert (w.sum(1) == 39).all()
    return w


def contrast(rows, w, rule, metric, strata):
    # The within-stratum coefficient weights each difference by n1*n3/(n1+n3).
    numerator = np.zeros(B+1)
    denominator = np.zeros(B+1)
    for (level,n,correct), block in rows.groupby(KEYS):
        if block.occupied.nunique() != 2:
            continue
        arm = []
        for size in [1,3]:
            part = block[block.occupied==size]
            W = w[:,part.oid.to_numpy()]
            arm.append((W.sum(1), W@part[metric].to_numpy()))
        (n1,s1),(n3,s3) = arm
        N = np.maximum(n1+n3,1.)
        numerator += (n1*s3-n3*s1)/N
        denominator += n1*n3/N
        strata.append(dict(rule=rule,measure=metric,noise=level,voters=n,correct=correct,
            images_one=int(n1[0]),images_three=int(n3[0]),mean_one=s1[0]/n1[0],
            mean_three=s3[0]/n3[0],three_minus_one=s3[0]/n3[0]-s1[0]/n1[0]))
    delta = np.divide(numerator,denominator,out=np.full(B+1,np.nan),where=denominator>0)
    keep = rows.groupby(KEYS).filter(lambda r:r.occupied.nunique()==2)
    # Independent fixed-effect regression for the point estimate.
    dummy = pd.get_dummies(keep.groupby(KEYS).ngroup(),dtype=float)
    design = np.column_stack([dummy,keep.occupied==3])
    beta = np.linalg.lstsq(design,keep[metric],rcond=None)[0][-1]
    np.testing.assert_allclose(beta,delta[0],atol=1e-8)
    lo,hi = np.nanpercentile(delta[1:],[2.5,97.5])
    return dict(rule=rule,measure=metric,images=len(keep),objects=keep.obj.nunique(),
                images_one=int((keep.occupied==1).sum()),images_three=int((keep.occupied==3).sum()),
                strata=keep.groupby(KEYS).ngroups,three_minus_one=delta[0],lo95=lo,hi95=hi,
                valid_draws=int(np.isfinite(delta[1:]).sum()))


def main():
    assert __debug__
    f,digest = image_data()
    w = weights(f)
    tables = HERE/'evidence'
    tables.mkdir(exist_ok=True)
    summaries, strata = [], []
    for rule,m in [('equal_thirds',3*f.largest==f.errors),
                   ('at_most_half',2*f.largest<=f.errors),
                   ('any_three',f.errors>0)]:
        chosen = f[(f.occupied==1)|((f.occupied==3)&m)]
        for metric in ['DT_ms','confidence']:
            summaries.append(contrast(chosen.dropna(subset=[metric]),w,rule,metric,strata))
    exact = pd.DataFrame(strata).query("rule=='equal_thirds'")
    assert set(exact.noise)=={68,80,86,92} and (exact.correct==17).all() and (exact.voters==20).all()
    assert [r['images'] for r in summaries]==[21,18,38,21,46,26]
    np.testing.assert_allclose([s['three_minus_one'] for s in summaries[:2]],[-43.01161157,-1.91897611],atol=1e-6)
    ranges = f.query("n==20").groupby(['category','noise']).agg(
        images=('correct','size'),min_correct=('correct','min'),max_correct=('correct','max')).reset_index()
    ranges['category']=ranges.category.map(dict(enumerate(['car','cow','cup','pear'])))
    ranges['voters']=20
    r = ranges.query("category=='cow' and noise==86").iloc[0]
    assert (r.images,r.min_correct,r.max_correct)==(31,8,18)
    exact70 = f[(f.n==20)&(f.correct==14)]
    a = exact70[exact70.occupied==1]
    b = exact70[(exact70.occupied==3)&(exact70.largest==2)]
    assert not set(a.noise)&set(b.noise)
    for name,z in [('one_vs_three',pd.DataFrame(summaries)),('matched_strata',pd.DataFrame(strata)),('accuracy_ranges',ranges)]:
        z.to_csv(tables/(name+'.csv'),index=False,lineterminator='\n',float_format='%.8f')
    support=dict(input_sha256=digest,seed=SEED,draws=B,eligible_human_choices=int(f.n.sum()),
        eligible_images=len(f),exact_seventy_percent=dict(single_option_levels=sorted(map(int,a.noise.unique())),
        equal_third_levels=sorted(map(int,b.noise.unique())),overlapping_levels=[]),
        coefficient_verified_by='within-stratum weighted difference and independent least squares')
    (tables/'support.json').write_text(json.dumps(support,indent=2)+'\n',encoding='utf8')
    print(pd.DataFrame(summaries).round(3).to_string(index=False))

if __name__=='__main__':
    main()
