"""R10 conditional rival agreement. No fitting. Write aggregates only.
Supply the authorized DT3/C1 directory via --human and a new output folder via --out.
"""
from pathlib import Path
import argparse
import csv
from hashlib import sha256
import json
import sys
import numpy as np

LEVELS = np.array([68,74,80,86,92])
KEYS = ('tv_mean_pp','agreement_pct','expected_pct','excess_pp')
HERE = Path(__file__).resolve().parent


def load(args,k):
    task = f'{k}class'
    with np.load(args.release/'reference'/'aggregate_reference.npz') as a:
        cats, y, lev, src = [a[task+'__'+key] for key in ('classes','labels','noise','source_id')]
    n = len(y)
    assert len(cats)==k and n==180*k and set(lev)==set(LEVELS)
    cell = y*5 + np.searchsorted(LEVELS,lev)
    assert np.all(np.bincount(cell)==36)
    obj, oi = np.unique([s.split('-')[0] for s in src],return_inverse=True)
    assert len(obj)=={3:29,4:39}[k]
    assert all(len(np.unique(y[oi==j]))==1 for j in range(len(obj)))
    # Each observer contributes at most one screened response per image.
    human = np.full((20,n),-2,int)
    people = {}
    suspect = set()
    with (args.human/f'behavioral_{task}_DT3_C1.csv').open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            j = int(r['vision_sample_index'])
            p = people.setdefault(r['subject_id'],len(people))
            c = int(r['choice_vision'])
            assert human[p,j]==-2 and 0<=c<k and cats[c]==r['choice_class']
            assert src[j]==r['source_id'] and y[j]==int(r['true_label_vision'])
            assert cats[y[j]]==r['class_name'] and abs(lev[j]-100*float(r['noise_level']))<1e-7
            assert all(r[v].lower() in ('true','1') for v in ('valid_choice','valid_DT'))
            human[p,j] = c
            if r['metadata_source_conflict'].lower() in ('true','1'): suspect.add(p)
    assert len(people)==20 and len(suspect)==int(k==3)
    assert (human>=0).sum()=={3:10785,4:14324}[k]
    wang = np.full((10,n),-2,int)
    with np.load(args.release/task/'expected.npz') as z:
        rep,idx,opt = [z[x] for x in ('repeat' if k==3 else 'repeat_ids','image_indices_0','choice')]
        assert np.array_equal(np.sort(rep*n+idx),np.arange(n*10))
        assert np.array_equal(opt<0,z['timeout'])
        wang[rep,idx] = opt
    assert wang.min()>=-1 and wang.max()<k
    assert (wang<0).sum()=={3:147,4:256}[k]
    # Check against published human/model counts, including omissions and correct responses.
    with args.reference.open(encoding='utf-8-sig',newline='') as f:
        refs = [r for r in csv.DictReader(f) if r['task']==task]
    assert len(refs)==5*k*(k+1)
    for r in refs:
        j = list(cats).index(r['category'])*5+list(LEVELS).index(int(r['replacement_pct']))
        c = -1 if r['role']=='timeout' else list(cats).index(r['response'])
        assert (human[:,cell==j]==c).sum()==int(r['human_count'])
        assert (wang[:,cell==j]==c).sum()==int(r['wang_count'])
    order = np.argsort(cell, kind='stable')
    def indicators(m):
        return ((m[:,order,None]==np.arange(k))&(m[:,order,None]!=y[None,order,None])).astype(float)
    H, W = indicators(human), indicators(wang)
    assert H.sum()=={3:4528,4:2298}[k] and W.sum()=={3:1914,4:941}[k]
    return (cats,cell[order],oi[order],H,W,np.array([i not in suspect for i in range(20)]),
            (wang[:,order]<0).sum(0), (human[:,order]>=0))


def norm(x):
    s = x.sum(-1, keepdims=True)
    return np.divide(x,s,where=s>0,out=np.zeros_like(x,dtype=float))


def calc(h,w,obj_w,min_n=1,min_cells=1):
    # Axes: bootstrap sample, image, named option. Probabilities exclude correct responses.
    B, n, k = h.shape
    C = k*5
    def pool(x):
        return x.reshape(B,C,36,-1).sum(2)
    hc,wc = [pool(a*obj_w[...,None]) for a in (h,w)]
    tv = 50*np.abs(norm(hc)-norm(wc)).sum(-1)
    ok = (hc.sum(-1)>0)&(wc.sum(-1)>0)
    tv[~ok] = np.nan
    shared = (h.sum(-1)>=min_n)&(w.sum(-1)>=min_n)
    weight = (shared*obj_w)[...,None]
    m = pool(weight)[...,0]
    # A singleton cannot discriminate alignments, but contributes identically to the two means.
    a,b = norm(h),norm(w)
    obs_sum = 100*pool((a*b).sum(-1,keepdims=True)*weight)[...,0]
    exp_sum = 100*(pool(a*weight)*pool(b*weight)).sum(-1)/np.maximum(m,1)
    valid = m>=min_cells
    size = np.where(valid,m,0).sum(1)
    def score(part):
        return np.where(valid,part,0).sum(1)/size
    obs,exp = score(obs_sum),score(exp_sum)
    return dict(tv_mean_pp=tv.mean(1),agreement_pct=obs,expected_pct=exp,excess_pp=obs-exp,
        m=m, nshared=size, cells=valid.sum(1),tv=tv,hc=hc,wc=wc,
        obs_sum=obs_sum,exp_sum=exp_sum,common=shared)


def resample(H,W,oi,draws,seed,kind):
    # Sample object IDs within target; one weight for every view and replacement.
    # Independently sample participant and repeat IDs with replacement as whole units.
    k = H.shape[-1]
    g = int(oi.max())+1
    objgroups = [np.unique(z) for z in oi.reshape(k,180)]
    assert sum(map(len,objgroups))==g
    rng = np.random.default_rng(seed)
    def counts(d,n): return rng.multinomial(n,np.full(n,1/n),size=d)
    buf = []
    for i in range(0,draws,128):
        d = min(128,draws-i)
        ob = np.ones((d,g))
        if kind!='units':
            for ids in objgroups: ob[:,ids] = counts(d,len(ids))
        def aggregate(u):
            wt = counts(d,len(u)) if kind!='objects' else np.ones((d,len(u)))
            return (wt@u.reshape(len(u),-1)).reshape((d,)+u.shape[1:])
        out = calc(aggregate(H),aggregate(W),ob[:,oi])
        buf.append(np.column_stack([out[q] for q in KEYS+('nshared','cells')]))
    return np.vstack(buf)


def analysis(cats,cell,oi,H,W,omitted,valid_h,tag,tables,draws):
    k = len(cats)
    task = f'{k}class'
    h,w = H.sum(0),W.sum(0)
    base = dict(task=task,schedule=tag)
    def estimate(min_n=1,min_cells=1):
        return calc(h[None],w[None],np.ones((1,len(cell))),min_n,min_cells)
    def point(est): return {x:float(est[x][0]) for x in KEYS}
    out = estimate()
    match = out['common'][0]
    assert np.isfinite(out['tv']).all()
    for i in range(k*5):
        hc,wc = out['hc'][0,i],out['wc'][0,i]
        n = int(out['m'][0,i])
        f = cell==i
        meta = dict(**base,target=cats[i//5],replacement=int(LEVELS[i%5]),
                    human_n=int(valid_h[:,f].sum()),wang_n=int(len(W)*f.sum()),
                    human_errors=int(hc.sum()),wang_errors=int(wc.sum()),
                    timeouts=int(omitted[f].sum()))
        for j,r in enumerate(cats):
            if i//5==j: continue
            tables['rivals'].append(dict(**meta,rival=r,human_count=int(hc[j]),wang_count=int(wc[j]),
                human_error_share_pct=100*norm(hc)[j],wang_error_share_pct=100*norm(wc)[j]))
        obs = out['obs_sum'][0,i]/n if n else np.nan
        exp = out['exp_sum'][0,i]/n if n else np.nan
        tables['cells'].append(dict(**meta,tv_pp=out['tv'][0,i],human_images=int((h[f].sum(-1)>0).sum()),
            wang_images=int((w[f].sum(-1)>0).sum()),shared_images=n,
            shared_human_errors=int(h[match&f].sum()),shared_wang_errors=int(w[match&f].sum()),
            agreement_pct=obs,expected_pct=exp,excess_pp=obs-exp))
        # Direct all-image and all-pair calculations serve as independent checks.
        if n:
            matrix = norm(h[match&f])@norm(w[match&f]).T
            np.testing.assert_allclose([obs,exp],100*np.array([np.diag(matrix).mean(),matrix.mean()]),atol=1e-10)
    summaries = dict(**base,human_n=int(valid_h.sum()),wang_n=int(len(W)*len(cell)),observers=len(H),
            human_errors=int(h.sum()),wang_errors=int(w.sum()),timeouts=int(omitted.sum()),
            human_images=int((h.sum(1)>0).sum()),wang_images=int((w.sum(1)>0).sum()),
            shared_images=int(match.sum()),shared_objects=len(np.unique(oi[match])),
            shared_human_errors=int(h[match].sum()),shared_wang_errors=int(w[match].sum()),
            cells=len(cats)*5,empty_cells=int((out['m']==0).sum()),singleton_cells=int((out['m']==1).sum()),
            **point(out))
    for field in ('errors','error_images','shared_images'):
        for cutoff in ((10,20,50) if field=='errors' else (2,5)):
            def enough(row):
                if field=='shared_images': return row[field]>=cutoff
                suffix = 'images' if field=='error_images' else 'errors'
                return min(row[f'{j}_{suffix}'] for j in ('wang','human'))>=cutoff
            use = [row for row in tables['cells'] if row['task']==task and row['schedule']==tag and enough(row)]
            tables['tv_checks'].append(dict(**base,measure=field,minimum=cutoff,included_cells=len(use),
                tv_mean_pp=np.mean([row['tv_pp'] for row in use])))
    for mn,mc in ((1,2),(1,5),(2,1),(2,2)):
        est = estimate(mn,mc)
        tables['support_checks'].append(dict(**base,min_errors_per_source=mn,min_images_per_cell=mc,
            included_images=int(est['nshared'][0]),included_cells=int(est['cells'][0]),
            **{x:float(est[x][0]) for x in KEYS[1:]}))
    for i,kind in enumerate(('crossed','units','objects')):
        seed = 1720400+k*10+i
        raw = resample(H,W,oi,draws,seed,kind)
        assert np.isfinite(raw[:,1:]).all()
        for j,q in enumerate(KEYS+('nshared','cells')):
            s = raw[:,j]
            m = np.isfinite(s)
            lo,med,hi = np.quantile(s[m],[.025,.5,.975])
            tables['bootstrap'].append(dict(**base,scheme=kind,seed=seed,draws=draws,metric=q,
                finite_draws=int(m.sum()),lower95=lo,median=med,upper95=hi))
            if kind=='crossed' and q=='excess_pp': summaries.update(excess_lower95=lo,excess_upper95=hi)
    tables['summary'].append(summaries)
    print(summaries,flush=True)


def save(rows,path):
    def fmt(v):
        if isinstance(v,(float,np.floating)): return f'{v:.10g}' if np.isfinite(v) else ''
        return v
    with path.open('w',encoding='utf-8',newline='') as f:
        wr = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        wr.writeheader()
        for row in rows: wr.writerow({key:fmt(v) for key,v in row.items()})


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--human', type=Path,required=True)
    p.add_argument('--release', type=Path,default=HERE.parents[2]/'publication/r10')
    p.add_argument('--reference', type=Path,default=HERE.parent/'A40_fit/files/choice_shares.csv')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--draws',type=int,default=10000)
    a = p.parse_args()
    assert a.draws>=1000
    a.out.mkdir(exist_ok=True,parents=True)
    tables = {q:[] for q in ('rivals','cells','summary','bootstrap','support_checks','tv_checks')}
    for k in (3,4):
        cats,cell,oi,H,W,keep,omitted,valid = load(a,k)
        analysis(cats,cell,oi,H,W,omitted,valid,'all',tables,a.draws)
        if k==3: analysis(cats,cell,oi,H[keep],W,omitted,valid[keep],'exclude_conflict',tables,a.draws)
    for key, rows in tables.items(): save(rows,a.out/('rival_'+key+'.csv'))
    meta = dict(draws=a.draws,numpy=np.__version__,python=sys.version.split()[0],
        aggregate_reference_sha256=sha256((a.release/'reference'/'aggregate_reference.npz').read_bytes()).hexdigest(),
        choice_shares_sha256=sha256(a.reference.read_bytes()).hexdigest(),
        model_sha256={str(k):sha256((a.release/f'{k}class'/'expected.npz').read_bytes()).hexdigest() for k in (3,4)},
        checks=['All 160 reported response counts per source including timeouts agree with A40.',
                'Verified archived identities, target codes, levels and participant/repeat uniqueness.',
                'Pair-matrix diagonal and grand mean agree with matched and expected probabilities in every supported cell.'])
    assert len([r for r in tables['cells'] if r['schedule']=='all'])==35
    (a.out/'rival_verification.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf-8')
