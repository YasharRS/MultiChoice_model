"""Object-held-out attribution of frozen features. Run from the project root."""
from pathlib import Path
import importlib, sys, json, hashlib
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
REPO=OUT.parents[3]
if not (REPO/"analyses/01_behavior/A40_fit/images.py").is_file():
    REPO=Path("repos/MultiChoice_model").resolve()
sys.path.insert(0,str(REPO/"analyses"))
A40=importlib.import_module("01_behavior.A40_fit.images")
DATA=Path("saved_results/causal_psychometric_reselection_20261121_01/source_reference")
CACHE=Path("outputs/origins_R10_stage6")
L=Path("outputs/R10_integrated_review")
BLOCKS=["Conv1","Conv2","Conv3","Input","Wang"]
LEVELS=[68,74,80,86,92]
ENDS=['accuracy_pct','departure_ms','confidence']
class Locations:
    def __truediv__(self,name):
        return DATA/name.split('_')[1]/"behavioral_DT3_C1.csv"

def visual(hist,stop):
    # Active fraction, participating channels and relative effective channel count.
    cumulative=hist[:,:,1:stop+1].astype(float).cumsum(axis=2)
    out=[]
    for b in ([1,2,3] if stop==3 else [1,2,3,5,10,20,30]):
        v=cumulative[:,:,b-1]
        mass=v.sum(1)
        p=v/np.maximum(mass[:,None],1)
        eff=np.exp(-(p*np.log(np.maximum(p,1e-32))).sum(1))*(mass>0)
        out.extend([mass/hist[0].sum(),(v>0).mean(1),eff/v.shape[1]])
    return np.array(out).T

def pool(x,y):
    target=x[np.arange(len(y)),y]
    rival=x.copy()
    rival[np.arange(len(y)),y]=-np.inf
    top=rival.max(1)
    total=x.sum(1)
    den=np.where(total==0,1,total)
    return np.column_stack([total,target,top,target-top,target/den,(target-top)/den])
def data(k):
    task=f"{k}class"
    cats,cell,group,mask,hc,df,model,prob=A40.load(Locations(),task)
    n=len(cell)
    assert len(np.unique(group))=={3:29,4:39}[k]
    m=pd.DataFrame(json.loads((REPO/f'publication/r10/{task}/extraction.json').read_bytes())['rows'])
    inputs=pd.read_csv(L/'images.csv').query("task==@task").reset_index(drop=True)
    assert np.array_equal(m.image_sha256,inputs.image_sha256)
    assert np.array_equal(cell,m.label*5+np.searchsorted(LEVELS,m.noise))
    assert (pd.crosstab(group,inputs.object_id)>0).sum().sum()==len(np.unique(group))
    with np.load(L/f'{task}_latencies.npz') as a:
        h=[a['conv1'],a['conv2']]
        assert np.array_equal(a['inputs'][:,0],np.arange(n))
    v=np.load(CACHE/'visual'/f'{task}.npz')
    z=np.load(CACHE/'cache'/f'{task}.npz')
    b=np.load(DATA/task/'conv3_first_bin.npz')['first_bin'].reshape(n,400,225)
    h.append(np.stack([np.stack([np.bincount(ch,minlength=31) for ch in image]) for image in b]))
    for i,hist in enumerate(h,1):
        np.testing.assert_allclose(100*hist[:,:,1:6].sum((1,2))/hist[0].sum(),inputs[f'L{i}_early_pct'],atol=1e-7)
    pre=[visual(a,3) for a in h]
    full=[visual(a,30) for a in h]
    assert np.array_equal(v['target'],m.label) and np.array_equal(v['replacement'],m.noise)
    assert np.array_equal(v['index'],np.arange(n))
    idx=z['image']
    assert np.array_equal(z['label'],v['target'][idx])
    assert np.array_equal(z['noise'],v['replacement'][idx])
    assert np.array_equal(np.sort(z['repeat']*n+idx),np.arange(n*10))
    assert np.nanmin(z['commit_ms'])>101.7
    inputs=[]; wang=[]
    fixed=z['fixed']
    ticks=v['output_ticks']
    for ms in [83.7,90.7,101.7]:
        duration=np.clip(round(ms*10)-ticks[:-1],0,np.diff(ticks))/1e4
        dose=(v['rates_hz']*duration[None,:,None]).sum(1)
        inputs.append(pool(dose,v['target']))
        j,=np.where(np.isclose(z['time'],ms))[0]
        counts=fixed[:,j].astype(float)
        signal=pool(counts,z['label'])
        x=np.zeros((10,n,signal.shape[1]))
        x[z['repeat'],idx]=signal
        wang.append(x.mean(0))
    assert np.count_nonzero(duration)==3
    downstream=[np.hstack(inputs),np.hstack(wang)]
    count,shares,y=A40.human(df,n,k)
    alt=A40.human(df[~df.metadata_source_conflict],n,k)[2] if k==3 else y
    human=pd.read_csv(REPO/'analyses/01_behavior/A36_human/files/human_cells.csv').query('task==@task')
    for i in range(5*k):
        q=human[(human.category==cats[i//5])&(human.replacement_pct==LEVELS[i%5])].iloc[0]
        assert count[cell==i].sum()==q.n_trials and mask[cell==i].sum()==q.n_c1_images
    return cats,cell,group,mask,y,alt,pre+downstream,full+downstream

def residualize(a,cell,train,test,known):
    if known:
        means=np.zeros((int(cell.max())+1,a.shape[1]))
        np.add.at(means,cell[train],a[train])
        sizes=np.bincount(cell[train],minlength=len(means))
        assert sizes.min()>0
        mx=means[cell]/sizes[cell,None]
    else:
        X=np.column_stack([np.ones(len(a)),np.eye(1+cell.max()//5)[cell//5,1:],np.eye(5)[cell%5,1:]])
        mx=X@np.linalg.lstsq(X[train],a[train],rcond=None)[0]
    return a-mx,mx[test]
def fit(blocks,y,cell,group,penalty,mode,control=None,clip=False):
    full=np.column_stack(blocks)
    assert np.isfinite(full).all() and np.isfinite(y).all()
    which=np.repeat(np.arange(5),[x.shape[1] for x in blocks])
    folds=group if mode=='object' else cell
    out=np.full((len(y),12),np.nan)
    for f in np.unique(folds):
        te=folds==f
        tr=~te
        centered,pred=residualize(np.column_stack([y,full]),cell,tr,te,mode=='object')
        if control is not None:
            nuisance,_=residualize(control[:,None],cell,tr,te,True)
            beta=np.linalg.lstsq(nuisance[tr],centered[tr],rcond=None)[0]
            centered-=nuisance@beta
            pred[:,0]+=nuisance[te,0]*beta[0,0]
        x=centered[:,1:]
        scale=x[tr].std(0)
        live=scale>1e-9
        x=x[:,live]/scale[live]
        if clip:
            x=np.clip(x,-4.,4.)
        labels=which[live]
        x/=np.sqrt(np.bincount(labels)[labels])
        gram=x[tr].T@x[tr]+penalty*tr.sum()*np.eye(x.shape[1])
        xy=x[tr].T@centered[tr,0]
        out[te,0]=pred[:,0]
        specs=[labels>=0]+[labels!=j for j in range(5)]+[labels==j for j in range(5)]
        for i,keep in enumerate(specs,1):
            coef=np.linalg.solve(gram[np.ix_(keep,keep)],xy[keep])
            out[te,i]=pred[:,0]+x[te][:,keep]@coef
    assert np.isfinite(out).all()
    return out
