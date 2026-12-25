"""Regenerate aggregate distributions from authorized R10 checkpoints."""
from pathlib import Path
import argparse, csv, hashlib, json, zipfile
import numpy as np

RANGES=["exact 0","(0, 1e-6)","[1e-6, 1e-5)","[1e-5, 1e-4)","[1e-4, .001)","[.001, .01)","[.01, .1)","[.1, 1]"]
STOPS=np.array([1e-6,1e-5,1e-4,1e-3,1e-2,.1])
TASK={3:"Three choices",4:"Four choices"}
SHAPES=[(4,2,5,5),(400,4,16,16),(400,400,5,5)]
NB=[200,409600,4000000]
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def read(path,expected):
    assert digest(path)==expected
    with zipfile.ZipFile(path) as z:
        base=z.namelist()[0].split("/")[0]
        return [np.frombuffer(z.read(f"{base}/data/{i}"),"<f4").reshape(shape)
                for i,shape in enumerate(SHAPES,1)]

def load(root):
    cat=Path(__file__).resolve().parents[2]
    pins=json.loads((cat/"05_neural/A14_conv3/files/learned_updates.json").read_bytes())
    weights={}
    for k in (3,4):
        task=str(k)+"class"
        p=pins[task]
        directory=root/task
        path=next(x for x in directory.glob("*.net") if digest(x)==p["original_trained_sha256"])
        before=read(directory/p["initial"],p["initial_sha256"])
        after=read(path,p["original_trained_sha256"])
        for j,(a,b) in enumerate(zip(before,after),1):
            assert a.size==NB[j-1]==b.size
            assert (np.array_equal(a,b))==(j!=3)
            for x in (a,b): assert np.isfinite(x).all() and x.min()>=0 and x.max()<=1
            weights[k,j]=(a,b)
    assert sum(a.size for a,b in weights.values())==8819600
    return weights

def coarse(a):
    return np.where(a==0,0,1+np.searchsorted(STOPS,a.astype(float),side="right")).astype(np.uint8)

def fine(a):
    # 0 stands alone. The smallest positive float32 in these checkpoints exceeds 10^-45.
    cuts=10.**np.arange(-44,0,dtype=float)
    return np.where(a==0,0,1+np.searchsorted(cuts,a.astype(float),side="right")).astype(np.uint8)

def counts(values,func,n):
    labels=func(values)
    result=np.bincount(labels.ravel(),minlength=n)
    assert len(result)==n and result.sum()==values.size and result[0]==np.count_nonzero(values==0)
    return result

def write(out,name,rows):
    with (out/(name+".csv")).open("w",encoding="utf8",newline="") as st:
        writer=csv.DictWriter(st,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

def summarize(out,weights):
    stats=[]; hist=[]; dec=[]; cross=[]
    for (k,j),(a,b) in weights.items():
        delta=b.astype(float)-a.astype(float)
        positives=delta>0; negatives=delta<0
        info=dict(choices=k,layer="Conv"+str(j),n=a.size,
                  increased=int(positives.sum()),decreased=int(negatives.sum()),same=int((delta==0).sum()),
                  changed_pct=100*np.mean(delta!=0),mean_change=delta.mean(),
                  positive_change_sum=delta[positives].sum(),negative_change_sum=delta[negatives].sum())
        assert info["increased"]+info["decreased"]+info["same"]==a.size
        for phase,x in zip(("before","after"),(a,b)):
            z=x.astype(float)
            for metric,val in zip(["min","p10","q25","median","q75","p90","p99","max"],
                np.quantile(z,[0,.10,.25,.50,.75,.90,.99,1])):
                info[phase+"_"+metric]=val
            info[phase+"_mean"]=z.mean()
            info[phase+"_sd"]=z.std()
            info[phase+"_zeros"]=np.count_nonzero(x==0)
            info[phase+"_zero_pct"]=100*np.mean(x==0)
            info[phase+"_ones"]=np.count_nonzero(x==1)
            for idx,n in enumerate(counts(x,coarse,8)):
                hist.append(dict(choices=k,layer=j,stage=phase,weight_range=RANGES[idx],count=n,percent=100*n/x.size))
            for idx,n in enumerate(counts(x,fine,46)):
                dec.append(dict(choices=k,layer=j,stage=phase,lower=0 if not idx else 10.**(idx-46),
                   upper=0 if not idx else 10.**(idx-45),count=n,percent=100*n/x.size))
        info["mean_change_pct"]=100*(info["after_mean"]/info["before_mean"]-1)
        np.testing.assert_allclose(info["mean_change"],info["after_mean"]-info["before_mean"],atol=1e-13)
        stats.append(info)
        if j==3:
            h=joint(a,b)
            for (r,c),val in np.ndenumerate(h):
                if val: cross.append(dict(choices=k,before_bin=c,after_bin=r,weights=val))
    write(out,"summary",stats); write(out,"magnitude",hist)
    write(out,"decades",dec); write(out,"paired_decades",cross)

def joint(a,b):
    h=np.bincount((fine(a).astype(int)+46*fine(b).astype(int)).ravel(),minlength=46**2).reshape(46,46)
    np.testing.assert_array_equal(h.sum(0),counts(a,fine,46))
    np.testing.assert_array_equal(h.sum(1),counts(b,fine,46))
    return h


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    summarize(args.out, load(args.checkpoints))
