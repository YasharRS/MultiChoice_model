"""Reapply alternative readers to archived R10 selective spikes. Private cache only."""
import argparse
from dataclasses import dataclass, replace, asdict
from itertools import product
from pathlib import Path
import sys
import json

import numpy as np

HERE = Path(__file__).resolve().parent
CAT = HERE.parents[1]
sys.path.insert(0,str(CAT/'05_neural'))
from A39_wang.reader import RELEASE, read_rule, replay


@dataclass(frozen=True)
class Rule:
    name: str
    family: str
    window_ms: float
    threshold_hz: float
    gap_hz: float
    gate_ms: float
    dwell_ms: float
    deadline_ms: float
    confidence_ms: float = 50.
    scope: str = 'local'

    def limits(self, size):
        # Strict rates on the integer grid. Remove floating point noise at exact integers.
        return tuple(int(np.floor(size*self.window_ms*v/1000+1e-9))+1
                     for v in [self.threshold_hz,self.gap_hz])


def rules(task):
    cfg = read_rule(task)
    r = Rule('original','original',**{k:cfg[k] for k in
             ['window_ms','threshold_hz','gap_hz','gate_ms','dwell_ms','deadline_ms']},scope='reference')
    assert r.limits(cfg['pool_size'])==(cfg['min_top'],cfg['min_gap'])
    yield r
    for tag,key in [('window','window_ms'),('rate','threshold_hz'),('gap','gap_hz'),
                    ('confidence','confidence_ms')]:
        for pct in [-20,-10,10,20]:
            yield replace(r,name=f'{tag}{pct:+d}pct',family=tag,scope='local' if abs(pct)==10 else 'wide',
                          **{key:getattr(r,key)*(100+pct)/100})
    for delta in ([-20,-10,-5,5,10,20] if task=='3class' else [5,10,20,64.7]):
        yield replace(r,name=f'gate{delta:+g}ms',family='gate',gate_ms=round(r.gate_ms+delta,1),
                      scope='local' if abs(delta)<=5 else 'wide')
    for delta in ([1,5,12] if task=='3class' else [-12,-5,-1,1,5]):
        yield replace(r,name=f'dwell{delta:+d}ms',family='dwell',dwell_ms=r.dwell_ms+delta,
                      scope='local' if abs(delta)==1 else 'wide')
    for end in ([466.7,516.7,616.7,666.7] if task=='3class' else [566.7,1000,1500,2500]):
        yield replace(r,name=f'end{end:g}ms',family='deadline',deadline_ms=end,scope='horizon')
    for w,a,b in product([90,110],repeat=3):
        yield replace(r,name=f'joint_{w}_{a}_{b}',family='joint',scope='joint',
                      window_ms=r.window_ms*w/100,threshold_hz=r.threshold_hz*a/100,gap_hz=r.gap_hz*b/100)


def decide(top,gap,win,rule,size):
    """Locate the first uninterrupted eligible run, using consecutive same-winner intervals."""
    a,b = rule.limits(size)
    gate,end,dwell = [round(t*10) for t in [rule.gate_ms,rule.deadline_ms,rule.dwell_ms]]
    ok = (top[:,:end+1]>=a)&(gap[:,:end+1]>=b)
    pre = ok[:,:500].any(1)
    ok[:,:gate] = False
    if not dwell:
        return np.where(ok.any(1),ok.argmax(1),-1),pre
    labels = np.where(ok,win[:,:end+1],-1)
    change = labels[:,1:]!=labels[:,:-1]
    start = ok.copy()
    start[:,1:] &= change
    stop = ok.copy()
    stop[:,:-1] &= change
    n,m = ok.shape
    first,last = np.flatnonzero(start),np.flatnonzero(stop)
    assert len(first)==len(last)
    eligible = first[last-first>=dwell]
    out = np.full(n,m,dtype=np.int32)
    np.minimum.at(out,eligible//m,eligible%m+dwell)
    return np.where(out==m,-1,out),pre


def evaluate(counts,settings,size):
    n,k,t = counts.shape
    s = np.zeros((n,k,t+1),np.int32)
    np.cumsum(counts,axis=2,dtype=np.int32,out=s[:,:,1:])
    ix = np.arange(n)
    answers = {}
    for width in sorted(set(r.window_ms for r in settings)):
        ticks = round(10*width)
        u = s[:,:,1:].copy()
        u[:,:,ticks:] -= s[:,:,1:-ticks]
        top = u[:,0].copy()
        runner = np.zeros_like(top)
        win = np.zeros_like(top,dtype=np.int8)
        for j in range(1,k):
            candidate = u[:,j]
            win[candidate>top] = j
            np.maximum(runner,np.minimum(candidate,top),out=runner)
            np.maximum(top,candidate,out=top)
        gap = top-runner
        del u,runner
        known = {}
        for r in settings:
            if r.window_ms!=width:
                continue
            key = (*r.limits(size),r.gate_ms,r.dwell_ms,r.deadline_ms)
            if key not in known:
                known[key] = decide(top,gap,win,r,size)
            tick,pre = known[key]
            choice = np.where(tick>=0,win[ix,tick],-1)
            width_c = round(r.confidence_ms*10)
            z = s[ix,:,tick+1]-s[ix,:,np.maximum(0,tick+1-width_c)]
            selected = z[ix,choice].copy()
            z[ix,choice] = -1
            delta = (selected-z.max(1))/(size*width_c/10000)
            answers[r.name] = (choice,tick,pre,np.where(tick>=0,delta,np.nan))
    return np.array([answers[r.name] for r in settings])


def run(task,assets,out):
    replay.verify_release(task)
    settings = list(rules(task))
    names = [r.name for r in settings]
    assert len(set(names))==len(names)
    cfg = read_rule(task)
    k,size = int(task[0]),cfg['pool_size']
    with np.load(RELEASE/task/'expected.npz') as z:
        img = z['image_indices_0']
        rep = z['repeat' if k==3 else 'repeat_ids']
        choice,ms,raw = z['choice'],z['crossing_time_ms'],z['confidence_fixed50']
    n = len(img)
    lookup = np.full((10,n//10),-1,dtype=int)
    lookup[rep,img] = np.arange(n)
    assert lookup.min()==0
    hashes = replay.read(RELEASE/'artifact_sha256.json')
    files = sorted(x for x in hashes if x.startswith(task+'/raw/r') and x.endswith('.npz'))
    assert len(files)==(50 if k==3 else 60)
    result = np.full((len(settings),4,n+400),np.nan)
    seen = np.zeros(n+400,int)
    last = round(max(r.deadline_ms for r in settings)*10)
    for i,name in enumerate(files):
        src = assets/task/'raw'/Path(name).name
        replay.check_file(src,hashes[name])
        with np.load(src,allow_pickle=False) as z:
            assert int(z['pool_size'])==size
            np.testing.assert_allclose(z['time_ms'],np.arange(30000)/10,atol=1e-8,rtol=0)
            if k==3:
                assert int(z['actual_native_ticks'])==30000
            r = int(z['repeat'])
            slots = np.flatnonzero(z['phase']=='data')
            order = lookup[r,z['image_indices_0'][slots]]
            for j,phase in enumerate(['background','preferred']):
                ids = np.flatnonzero(z['phase']==phase)
                if len(ids):
                    assert len(ids)==20
                    if j==0:
                        assert not z['input_bin_rates_hz'][ids].any()
                    else:
                        np.testing.assert_array_equal(z['input_bin_rates_hz'][ids].sum(1).argmax(1),np.arange(20)%k)
                    slots = np.r_[slots,ids]
                    order = np.r_[order,n+40*r+20*j+np.arange(20)]
            x = z['pool_counts'][slots,:,:last+1]
        assert x.shape==(len(order),k,last+1) and x.dtype==np.uint16
        np.add.at(seen,order,1)
        # Re-evaluate any unresolved rows through the full deadline after a short first pass.
        for j in range(0,len(order),24):
            ix = order[j:j+24]
            part = x[j:j+24]
            if k==4:
                short = [replace(rule,deadline_ms=min(650.,rule.deadline_ms)) for rule in settings]
                a = evaluate(part[:,:,:6501],short,size)
                pending = (a[np.array([rule.deadline_ms>650 for rule in settings]),1]<0).any(0)
                if pending.any():
                    a[:,:,pending] = evaluate(part[pending],settings,size)
            else:
                a = evaluate(part,settings,size)
            result[:,:,ix] = a
        if i%10==9:
            print(task,i+1,'batches verified and replayed',flush=True)
    assert (seen==1).all()
    c,t,pre,g = result[0,:,:n]
    np.testing.assert_array_equal(c,choice)
    np.testing.assert_allclose(np.where(t<0,np.nan,t/10),ms,rtol=0,atol=1e-9)
    assert not pre.any()
    mp = json.loads((RELEASE/'reference/frozen_confidence_maps.json').read_text())[task]
    score = 100/(1+np.exp(-mp['intercept']-mp['slope']*np.log1p(np.where(g>0,g,np.nan))))
    np.testing.assert_allclose(score,raw,rtol=0,atol=1e-8)
    assert np.isfinite(result[:,:3]).all()
    np.testing.assert_array_equal(np.isfinite(result[:,3]),result[:,0]>=0)
    np.savez_compressed(out/(task+'.npz'),result=result,image=img,repeat=rep,
                        settings=json.dumps([asdict(r) for r in settings]))
    print(task,len(names),'readers including original. Choice, time and confidence verified.',flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets',type=Path,required=True)
    parser.add_argument('--local-cache',type=Path,required=True)
    args = parser.parse_args()
    if not __debug__ or args.local_cache.resolve().is_relative_to(CAT.parent):
        raise RuntimeError('Use assertions and a cache outside the repository.')
    args.local_cache.mkdir(exist_ok=True,parents=True)
    for task in ['3class','4class']:
        run(task,args.assets,args.local_cache)
