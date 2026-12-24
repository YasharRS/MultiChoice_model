"""Verify held-out loss arithmetic, coverage and train/test isolation."""
from predict import *
t=pd.read_csv(OUT/'by_condition.csv')
u=pd.read_csv(OUT/'held_condition.csv')
s=pd.read_csv(OUT/'summary.csv')
v=pd.read_csv(OUT/'sensitivity.csv')
keys=['task','category','replacement_pct','endpoint']
assert len(t)==len(u)==105 and len(s)==30 and not t.duplicated(keys).any()
assert np.isfinite(t.select_dtypes('number')).all().all()
assert t.groupby('endpoint').images.sum().to_dict()==dict(accuracy_pct=1260,confidence=976,departure_ms=1260)
assert t.objects.min()>=6
assert s.lo95.min()>-2.6 and s.hi95.max()<4.6
a40=pd.read_csv(REPO/'analyses/01_behavior/A40_fit/files/images_cells.csv')
a=t.merge(a40,on=keys,validate='1:1')
assert len(a)==105 and (a.images_x==a.eligible_images).all()
for (task,ep),d in t.groupby(['task','endpoint']):
    def avg(x):return np.average(x,weights=d.images)
    base=avg(d.base_rmse**2)
    f=avg(d.full_rmse**2)
    for r in s[(s.task==task)&(s.endpoint==ep)].itertuples():
        drop=avg((d.full_rmse+d['rmse_reduction_'+r.block])**2)
        np.testing.assert_allclose([r.base_rmse**2,r.full_rmse**2,r.without_rmse**2,r.unique_gain],
            [base,f,drop,100*(drop-f)/base],rtol=1e-6,atol=1e-6)
    sub=u[(u.task==task)&(u.endpoint==ep)]
    loco=v[(v.run=='held_condition')&(v.task==task)&(v.endpoint==ep)]
    loss=((sub.human_image_mean-sub.full_prediction)**2).mean()
    np.testing.assert_allclose(loco.full_rmse**2,loss,rtol=1e-6)
# A change to responses on a held-out object must leave its own predictions invariant.
rng=np.random.default_rng(501)
groups=np.repeat(np.arange(9),5)
cells=np.tile(np.arange(5),9)
X=[rng.normal(size=(45,4)) for _ in BLOCKS]
Y=rng.normal(size=45)
for mode in ['object','cell']:
    test=(groups==1) if mode=='object' else cells==1
    first=fit(X,Y,cells,groups,.1,mode)
    next_y=Y+test*22
    np.testing.assert_allclose(first[test],fit(X,next_y,cells,groups,.1,mode)[test])
    for j in range(5):
        copy=list(X)
        copy[j]=X[j]*rng.random((45,4))
        np.testing.assert_allclose(first[:,j+2],fit(copy,Y,cells,groups,.1,mode)[:,j+2],atol=1e-10)
print('Verified 105 outcome cells, 525 removal estimates, A40 support, loss identities and isolation tests.')
