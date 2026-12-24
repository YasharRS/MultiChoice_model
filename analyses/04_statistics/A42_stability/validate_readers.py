"""Independently check the A42 offline readers using the earlier A39 running-clock method."""
import argparse
from pathlib import Path
from fractions import Fraction

import numpy as np
import pandas as pd

from replay_counts import RELEASE, replay, rules
from A39_wang.reader import audit


def check(task,assets,cache):
    k = int(task[0])
    size = k*120
    with np.load(cache/(task+'.npz')) as z:
        result,im,rep = z['result'],z['image'],z['repeat']
    n = len(im)
    idx = np.full((10,n//10),-1,dtype=int)
    idx[rep,im] = np.arange(n)
    assert idx.min()==0
    hashes = replay.read(RELEASE/'artifact_sha256.json')
    names = sorted(x for x in hashes if x.startswith(task+'/raw/r') and x.endswith('.npz'))
    seen = []
    for name in names:
        file = assets/task/'raw'/Path(name).name
        replay.check_file(file,hashes[name])
        with np.load(file,allow_pickle=False) as z:
            slots = np.flatnonzero(z['phase']=='data')
            repeat = int(z['repeat'])
            rows = idx[repeat,z['image_indices_0'][slots]]
            chosen = result[:,0,rows]
            # Four spaced paths, one with the most response changes and the latest
            # original decision. Include an unresolved path when available.
            take = list(np.linspace(0,len(rows)-1,4,dtype=int))
            take += [(chosen!=chosen[0]).sum(0).argmax(),result[0,1,rows].argmax()]
            if (chosen[0]<0).any():
                take.append((chosen[0]<0).argmax())
            take = np.unique(take)
            slots,rows = slots[take],rows[take]
            for j,phase in enumerate(['background','preferred']):
                pts = np.flatnonzero(z['phase']==phase)
                if len(pts):
                    slots = np.r_[slots,pts[0],pts[-1]]
                    rows = np.r_[rows,n+40*repeat+20*j+np.array([0,19])]
            counts = z['pool_counts'][slots]
        seen.extend(rows)
        for j,r in enumerate(rules(task)):
            cfg = {a:getattr(r,a) for a in ['window_ms','gate_ms','dwell_ms','deadline_ms']}
            def minimum(hz):
                return int(Fraction(str(hz))*Fraction(str(r.window_ms))*size/1000)+1
            cfg.update(min_top=minimum(r.threshold_hz),min_gap=minimum(r.gap_hz),pool_size=size)
            c,t,pre = audit(counts,cfg)
            actual = result[j][:,rows]
            np.testing.assert_array_equal(np.vstack([c,t,pre]),actual[:3])
            width = round(r.confidence_ms*10)
            for index in np.flatnonzero(c>=0):
                end = t[index]+1
                totals = counts[index,:,max(0,end-width):end].sum(1,dtype=np.int64)
                gap = totals[c[index]]-np.delete(totals,c[index]).max()
                assert abs(gap*10000/(size*width)-actual[3,index])<1e-9
    assert len(seen)==len(set(seen))
    return dict(task=task,batches=len(names),settings=len(list(rules(task))),
                data_paths=sum(i<n for i in seen),controls=sum(i>=n for i in seen),
                comparisons=len(seen)*len(list(rules(task))),mismatches=0)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ['assets','local-cache','out']:
        parser.add_argument('--'+key,type=Path,required=True)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('Enable assertions.')
    rows = []
    for task in ['3class','4class']:
        rows.append(check(task,args.assets,args.local_cache))
        print(rows[-1],flush=True)
    args.out.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(rows).to_csv(args.out/'readout_checks.csv',index=False,lineterminator='\n')
