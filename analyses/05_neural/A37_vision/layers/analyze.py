"""Descriptive image-level early-layer analysis and joins to the verified A41 grid."""
from pathlib import Path
import json,hashlib,sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
out=Path(__file__).resolve().parent
keys=['task','category','replacement_pct']
def meanbin(a):
    return np.divide(a@np.arange(1,31),a.sum(-1),out=np.full(a.shape[:-1],np.nan),where=a.sum(-1)>0)
def cv(x,y,groups,k):
    # Each fold removes identities, including every view. Centroids give each identity equal weight.
    res=[]
    for rep in range(20):
        rng=np.random.default_rng(110+rep)
        folds=np.empty(len(y),int)
        for c in range(k):
            for i,g in enumerate(rng.permutation(np.unique(groups[y==c]))):
                folds[groups==g]=i%5
        pred=np.empty(len(y))
        for fold in range(5):
            test=folds==fold
            proto=[]
            for c in range(k):
                train=(~test)&(y==c)
                proto.append(np.mean([x[groups==g].mean(0) for g in np.unique(groups[train])],0))
            dist=np.stack([np.square(x[test]-p).sum(1) for p in proto],axis=1)
            ties=dist==dist.min(1,keepdims=True)
            pred[test]=ties[np.arange(test.sum()),y[test]]/ties.sum(1)
        res.append(pred)
    return np.mean(res,axis=0)*100
def source(k):
    task=f'{k}class'
    m=json.loads(Path(f'repos/MultiChoice_model/publication/r10/{task}/extraction.json').read_bytes())
    z=np.load(out/(task+'_latencies.npz'))
    d=pd.DataFrame(m['rows']).rename(columns={'noise':'replacement_pct'})
    d['task']=task
    d['category']=d.source_id.str.split('/').str[0]
    d['object_id']=d.source_id.str.split('-').str[0]
    inp=z['inputs']
    assert len(d)==180*k and np.array_equal(inp[:,0],d['index'])
    assert (d.groupby('source_id').replacement_pct.nunique()==5).all()
    d['input_sites']=inp[:,1]
    check=pd.DataFrame(z['audit'],columns=['index','conv1_match','conv2_match'])
    assert len(check)==5*k and check.iloc[:,1:].min().min()>.99
    check['task']=task
    print(task,'replay',check.iloc[:,1:3].min().tolist())
    archive=Path(f'saved_results/causal_psychometric_reselection_20261121_01/source_reference/{task}/conv3_first_bin.npz')
    assert hashlib.sha256(archive.read_bytes()).hexdigest()=={3:"1b7b87b9f01faad89277c313a1a9165801d59fb1771f604ebeef1e7d9e341c85",4:"4a224620c09edfcf0c52b5c3aa6eeb7624bb69b37cd4d231698fa24f49344b96"}[k]
    v=np.load(archive)['first_bin'].reshape(len(d),400,225)
    hist=np.stack([np.stack([np.bincount(row,minlength=31) for row in im]) for im in v])
    channel=[]; profiles=[];metrics=['input_sites']
    for l,(h,w) in enumerate([(z['conv1'],262),(z['conv2'],30),(hist,15)],1):
        assert (h.sum(2)==w*w).all()
        s=h[:,:,1:].astype(float)
        a=s.sum(1)
        counts=s.sum(2)
        pct=100*a/(w*w*h.shape[1])
        cumulative=pct.cumsum(1)
        pre=f'L{l}_'
        p=counts/np.maximum(1,counts.sum(1,keepdims=True))
        info={'early_pct':cumulative[:,4],'active_pct':cumulative[:,-1],'onset':meanbin(a),
             'channels_pct':(counts>0).mean(1)*100,'effective_channels':np.exp(-(p*np.log(np.maximum(p,1e-50))).sum(1))*(counts.sum(1)>0),
             'median_bin':np.where(a.sum(1)>0,(a.cumsum(1)>=a.sum(1,keepdims=True)*.5).argmax(1)+1,np.nan)}
        for name,arr in info.items():
            d[pre+name]=arr
            metrics.append(pre+name)
        for n,sub in d.groupby('replacement_pct'):
            ii=sub.index.to_numpy()
            x=counts[ii]/(w*w)
            y=sub.label.to_numpy()
            group=sub.object_id.to_numpy()
            for kind,features in [('rate',x.mean(1,keepdims=True)),('channels',x),('shape',p[ii])]:
                name=pre+kind+'_cv_pct'
                d.loc[ii,name]=cv(features,y,group,k)
                if name not in metrics:metrics.append(name)
            for c,part in sub.groupby('category'):
                jj=part.index.to_numpy()
                for t in range(30):
                    profiles.append([task,c,n,l,t+1,pct[jj,t].mean(),cumulative[jj,t].mean()])
                for ch in range(h.shape[1]):
                    channel.append([task,c,n,l,ch,100*counts[jj,ch].mean()/(w*w),100*s[jj,ch,:5].sum(1).mean()/(w*w),meanbin(s[jj,ch,:].sum(0)).item(),int((counts[jj,ch]>0).sum())])
    return d,metrics,channel,profiles,check
if __name__=='__main__':
    jobs=[source(k) for k in [3,4]]
    d=pd.concat([j[0] for j in jobs],ignore_index=True)
    metrics=jobs[0][1]
    def write(x,name):x.to_csv(out/(name+'.csv'),index=False,float_format='%.10g')
    write(d,'images')
    write(pd.concat([j[4] for j in jobs]),'validation')
    write(pd.DataFrame(sum([j[2] for j in jobs],[]),columns=keys+['layer','channel','active_pct','early_pct','event_mean_bin','images_fired']),'channels')
    write(pd.DataFrame(sum([j[3] for j in jobs],[]),columns=keys+['layer','bin','new_pct','cumulative_pct']),'profiles')
    a41=pd.read_csv(out/'A41_verified_cells.csv')
    cells=d.groupby(keys)[metrics].mean().reset_index()
    obj=d.groupby(keys+['object_id'])[metrics].mean().reset_index()
    equal=obj.groupby(keys)[metrics].mean().reset_index()
    write(equal,'object_weighted')
    merged=a41.merge(cells,on=keys,validate='1:1')
    assert len(merged)==35 and (d.groupby(keys).size()==36).all()
    np.testing.assert_allclose(merged.active5_pct,merged.L3_early_pct,atol=1e-7)
    write(merged,'integrated_35')
    write(merged.groupby(['task','replacement_pct'])[metrics].mean().reset_index(),'levels')
    contrasts=[]
    for task,part in obj.groupby('task'):
        for m in metrics:
            wide=part.pivot(index=['category','object_id'],columns='replacement_pct',values=m)
            diff=(wide[92]-wide[68]).dropna()
            rng=np.random.default_rng(504)
            boot=np.mean([rng.choice(v.to_numpy(),size=(5000,len(v))).mean(1) for _,v in diff.groupby(level=0)],axis=0)
            contrasts.append([task,m,len(diff),int((diff<0).sum()),int((diff>0).sum()),diff.groupby(level=0).mean().mean(),*np.percentile(boot,[2.5,97.5])])
    write(pd.DataFrame(contrasts,columns=['task','measure','objects','decreased','increased','change_92_minus_68','lo95','hi95']),'paired_objects')
    rows=[]
    for task,part in merged.groupby('task'):
        ycols=['accuracy_pct_human','departure_ms_human','confidence_human','accuracy_pct_gap','departure_ms_gap','confidence_gap','early_target_minus_best','L3_early_pct']
        for m in [v for v in metrics if v.endswith(('early_pct','active_pct','_onset','_channels_cv_pct')) and not v.startswith('L3')]:
            for y in ycols:
                a=part[[m,y]]
                adj=a-a.groupby(part.category).transform('mean')-a.groupby(part.replacement_pct).transform('mean')+a.mean()
                rows.append([task,m,y,len(a),spearmanr(a[m],a[y]).statistic,adj[m].corr(adj[y])])
    write(pd.DataFrame(rows,columns=['task','predictor','outcome','conditions','spearman','pearson_after_category_and_noise']),'associations')
