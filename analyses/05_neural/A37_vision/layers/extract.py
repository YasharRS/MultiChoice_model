from pathlib import Path
import hashlib, numpy as np, json, time
from PIL import Image
from numpy.lib.stride_tricks import sliding_window_view as windows
from scipy.ndimage import uniform_filter

D=Path("outputs/R10_feature_layers")
P=Path("repos/multi-alternative-model-manuscript/figures/visual-preprocessing")
R=Path("repos/MultiChoice_model/publication/r10")
S=Path("saved_results/causal_psychometric_reselection_20261121_01/source_reference")
W=np.load("outputs/R10_all_weights/private/exact_weights.npz",allow_pickle=False)
E=json.loads((P/'preprocessing_evidence.json').read_bytes())
Q=np.load(P/"preprocessing_arrays.npz",allow_pickle=False)
import sys,csv
A=Path('work/conv3_stdp_validated_selectivity/eth_animal_v32')
D=D/'clean_and_noisy'
def sha(x):return hashlib.sha256(x).hexdigest()
def root(k):
    sub={3:'3-class_sim',4:'4-class'}[k]
    return A/sub/sub
def conv(a,f,pad,bg=0):
    x=np.pad(a.astype('f'),((0,0),(pad,pad),(pad,pad)),constant_values=bg)
    w=windows(x,f.shape[-2:],axis=(1,2))
    c,h,l=w.shape[:3]
    cols=np.ascontiguousarray(w.transpose(1,2,0,3,4).reshape(h*l,-1))
    return (cols@f.reshape(len(f),-1).T).T.reshape(-1,h,l)
def pool(x,k,s):
    return windows(x,(k,k),axis=(1,2))[:,::s,::s].max(axis=(-2,-1))
def encode(im,bg=127):
    im=im.astype("f")/255*255
    raw=conv(im[None],Q["kernels"][:,None],6,bg)
    raw[raw<50]=0
    norm=raw/(uniform_filter(raw,size=(1,17,17),mode='constant')+1e-12)
    step=np.count_nonzero(norm)//30
    first=np.zeros(norm.size,np.uint8)
    first[np.argsort(-norm.ravel(),kind='stable')[:30*step]]=np.repeat(np.arange(1,31),step)
    return first.reshape(norm.shape)

out=Path(__file__).resolve().parent
def cross(times,f,pad):
    # Nonnegative filters and cumulative inputs give monotone threshold crossings.
    w=windows(np.pad(times,((0,0),(pad,pad),(pad,pad)),constant_values=31),f.shape[-2:],axis=(1,2))
    c,h,l=w.shape[:3]
    x=np.ascontiguousarray(w.transpose(1,2,0,3,4).reshape(h*l,-1))
    weights=f.reshape(len(f),-1).T
    response=np.zeros((len(x),len(f)),np.uint8)
    if len(f)==4:
        ix=np.flatnonzero((x<31).sum(1)>5)
        xx=x[ix]
        for t in range(1,31):
            mask=(xx==t).any(1)
            ids=ix[mask]
            v=(xx[mask]<=t).astype('f')@weights
            response[ids]=np.where((response[ids]==0)&(v>5),t,response[ids])
    else:
        for t in range(1,31):
            ids=np.flatnonzero((x==t).any(1))
            if not len(ids):continue
            v=(x[ids]<=t).astype('f')@weights
            response[ids]=np.where((response[ids]==0)&(v>5),t,response[ids])
    return response.T.reshape(-1,h,l)
def first(im,f):
    e=encode(im)
    assert 30<=np.count_nonzero(e)
    a=cross(np.where(e,e,31),f[0],2)
    p=windows(np.where(a,a,31),(7,7),axis=(1,2))[:,::6,::6].min((-1,-2))
    b=cross(p,f[1],1)
    return e,a,b
def run(k,limit=None):
    t=f'{k}class'
    man=json.loads((R/t/'extraction.json').read_bytes())
    spec=man['checkpoint']
    assert spec['profile']=='gray_background'
    f=[W[f'k{k}_conv{j}_after'] for j in [1,2]]
    for j,z in enumerate(f,1):
        assert spec['model_settings'][f'conv{j}_t']==5 and z.min()>=0 and z.max()<=1
        assert np.array_equal(z,W[f'k{k}_conv{j}_before'])
        z[z<np.finfo('f').tiny]=0
    checks={int(r['index']):int(r['map_index']) for r in csv.DictReader((D/f'R10_{k}class_images.csv').open()) if int(r['index'])>=0}
    with np.load(D/f'R10_{k}class_first_spike_bins.npz') as ref:
        old=[ref[f'conv{j}'] for j in [1,2]]
    table=[]; stats=[];audit=[]
    start=time.perf_counter()
    for i,r in enumerate(man['rows'][:limit]):
        assert i==r['index']
        path=root(k)/'test_noisy'/r['relative_path']
        assert sha(path.read_bytes())==r['image_sha256']
        im=np.array(Image.open(path).convert('L'))
        e,a,b=first(im,f)
        if i in checks:
            audit.append([i]+[np.mean(z==ref[checks[i]]) for z,ref in zip([a,b],old)])
        table.append([i,int((e>0).sum()),int((e==1).sum()),int((e==30).sum())])
        stats.append([np.stack([np.bincount(channel.ravel(),minlength=31) for channel in x]).astype(np.uint32) for x in [a,b]])
        if (i+1)%100==0:print(t,i+1,round(time.perf_counter()-start,1),flush=True)
    print(t,len(table),time.perf_counter()-start,np.array(audit)[:3],flush=True)
    if limit is None:
        np.savez_compressed(out/f'{t}_latencies.npz',inputs=table,conv1=np.stack([s[0] for s in stats]),conv2=np.stack([s[1] for s in stats]),audit=audit)
if __name__=='__main__':
    for k in (3,4):run(k,int(sys.argv[1]) if len(sys.argv)>1 else None)
