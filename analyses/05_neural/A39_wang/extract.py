"""Extract portable, local-only traces from the frozen R10 native release."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RELEASE = ROOT / 'publication/r10'
sys.path.insert(0, str(RELEASE))
import replay

# Times are ticks of 0.1 ms. Spike windows end on the named sample.
FIXED = np.arange(667, 5668, 10)
REL = np.arange(-500, 1001, 10)
AFTER = np.array([5667, 6167, 6667, 7667, 10667, 15667, 25667, 29999])
WIDTHS = np.array([200, 350, 500, 1000, 1950])


def window(prefix, at, width=500):
    """Inclusive trailing counts. Zero history before simulation onset."""
    row = np.arange(len(prefix))[:, None]
    return prefix[row, at+1] - prefix[row, np.maximum(0, at+1-width)]


def task_cache(task, assets, cache, controls):
    replay.verify_release(task, assets)
    k = int(task[0])
    size = 120*k
    folder = assets/task/'raw'
    manifest = json.loads((folder/'dataset_manifest.json').read_text())
    with np.load(RELEASE/'reference/aggregate_reference.npz') as z:
        cats, y, level, src, mask = [z[task+'__'+key] for key in
            ['classes', 'labels', 'noise', 'source_id', 'confidence_C1_mask']]
    with np.load(RELEASE/task/'expected.npz') as z:
        image, choice, ms, valid, conf = [z[key] for key in
            ['image_indices_0', 'choice', 'crossing_time_ms', 'confidence_valid_C1', 'confidence_fixed50']]
        rep = z['repeat' if k == 3 else 'repeat_ids']
    n = len(image)
    hit = choice >= 0
    tick = np.rint(np.where(hit, ms*10, 0)).astype(int)
    assert np.isfinite(ms).tolist() == hit.tolist() and tick[hit].min() > 1017
    assert tick.max()+REL.max() < 30000
    lookup = np.full((10, len(y)), -1)
    lookup[rep, image] = np.arange(n)
    assert (lookup >= 0).all() and lookup.size == n
    fixed = np.zeros((n,len(FIXED),k), np.int32)
    event = np.zeros((n,len(REL),k), np.int32)
    late = np.zeros((n,len(AFTER),k), np.int32)
    scales = np.zeros((n,len(WIDTHS),2,k), np.int32)
    dose = np.zeros((n,3,k))
    extra_dose = np.zeros((n,2,k))
    seen = np.zeros(n,int)
    for row in manifest['batches']:
        file = folder/row['raw_file']
        assert hashlib.sha256(file.read_bytes()).hexdigest() == row['raw_sha256']
        with np.load(file) as z:
            assert int(z['pool_size']) == size and int(z['repeat']) == row['repeat']
            np.testing.assert_allclose(z['time_ms'], np.arange(30000)/10, rtol=0, atol=1e-8)
            phase, counts, rates = z['phase'], z['pool_counts'], z['input_bin_rates_hz']
            edges = z['input_rate_tick_edges']
            assert edges[0] == 667 and edges[-1] == 5667
            data = phase == 'data'
            idx = lookup[row['repeat'], z['image_indices_0'][data]]
        seen[idx] += 1
        assert counts.shape == (len(phase), k, 30000)
        prefix = np.zeros((len(phase),30001,k), np.int32)
        np.cumsum(counts.transpose(0,2,1), axis=1, dtype=np.int32, out=prefix[:,1:])
        fixed[idx] = window(prefix, FIXED)[data]
        late[idx] = window(prefix, AFTER)[data]
        for p in ('preferred', 'background'):
            keep = phase == p
            if not keep.any():
                continue
            drive = rates[keep]
            fav = drive[:,0].argmax(-1)
            if p == 'preferred':
                np.testing.assert_array_equal(drive, np.repeat(
                    (40+200*np.eye(k)[fav])[:,None,:],30,axis=1))
            else:
                assert not drive.any()
            for t in [667,1017,1667,5667,6667,29999]:
                cnt = window(prefix,np.array([t]))[keep,0]
                hz = cnt/(size*.05)
                clear = (cnt==cnt.max(1,keepdims=True)).sum(1)==1
                high = hz[np.arange(len(hz)),fav]
                controls.append(dict(task=task, control=p, time_ms=t/10, paths=len(cnt),
                    pool_sum=hz.sum()/k, leader_sum=hz.max(1).sum(), ties=(~clear).sum(),
                    preferred_leads=((cnt.argmax(1)==fav)&clear).sum() if p=='preferred' else np.nan,
                    preferred_sum=high.sum() if p=='preferred' else np.nan,
                    other_sum=(hz.sum()-high.sum())/(k-1) if p=='preferred' else np.nan))
        prefix = prefix[data]
        t = tick[idx]
        ok = hit[idx]
        event[idx[ok]] = window(prefix[ok], t[ok,None]+REL)
        ends = np.column_stack([np.full(len(t),1017),t])
        for i,w in enumerate(WIDTHS):
            scales[idx,i] = window(prefix,ends,w)
        cutoffs = np.column_stack([ends, np.where(ok,t+1000,0)])
        widths = np.clip(cutoffs[:,:,None]-edges[:-1],0,np.diff(edges))
        dose[idx] = np.einsum('ntb,nbk->ntk',widths/10000,rates[data])
        duration = (np.clip((t[:,None]+np.array([500,1000]))[:,:,None]-edges[:-1],0,np.diff(edges))
                    -widths[:,1:2])
        extra_dose[idx] = np.einsum('ntb,nbk->ntk',duration/10000,rates[data])*ok[:,None,None]
    np.testing.assert_allclose(extra_dose[:,1],dose[:,2]-dose[:,1],rtol=0,atol=1e-10)
    assert (seen == 1).all()
    np.testing.assert_array_equal(fixed[:,35],scales[:,2,0])
    np.testing.assert_array_equal(late[:,0],fixed[:,-1])
    np.testing.assert_array_equal(event[:,50],scales[:,2,1]*hit[:,None])
    np.testing.assert_array_equal(dose[lookup,0],np.broadcast_to(dose[lookup[0],0],(10,len(y),k)))
    total = fixed.sum(-1)
    assert total.min() > 0
    endpoint = event[:,50]
    chosen = endpoint[np.arange(n),choice]
    rival = np.where(np.arange(k)==choice[:,None],-1,endpoint).max(1)
    gap = (chosen-rival)/(size*.05)
    np.testing.assert_array_equal(valid,hit & mask[image] & (gap>0))
    mapping = json.loads((RELEASE/'reference/frozen_confidence_maps.json').read_text())[task]
    logits = mapping['intercept']+mapping['slope']*np.log1p(gap[valid])
    np.testing.assert_allclose(conf[valid],100/(1+np.exp(-logits)),atol=1e-8,rtol=0)
    np.savez(cache/(task+'.npz'), classes=cats, image=image, repeat=rep, choice=choice,
        label=y[image], noise=level[image], commit_ms=ms, confidence=np.where(valid,conf,np.nan),
        object=np.array([s.split('-')[0] for s in src])[image], time=FIXED/10,
        position=fixed/total[:,:,None], total_hz=total/(size*.05), fixed=fixed,
        rel_ms=REL/10, event=event, late_ms=AFTER/10, late=late, widths=WIDTHS/10,
        scales=scales, extra_dose=extra_dose, dose=dose, size=size)
    print(task, n, 'paths,', len(manifest['batches']), 'verified batches,', valid.sum(),
          'eligible confidence scores matched', flush=True)


def main(assets, cache, out):
    if not __debug__ or cache.resolve().is_relative_to(ROOT):
        raise ValueError('Enable assertions and keep path-level data outside the repository.')
    cache.mkdir(exist_ok=True,parents=True)
    out.mkdir(exist_ok=True,parents=True)
    rows = []
    for task in ['3class','4class']:
        task_cache(task,assets,cache,rows)
    df = pd.DataFrame(rows).groupby(['task','control','time_ms'],as_index=False).sum(min_count=1)
    for name in ['pool','leader','preferred','other']:
        df[name+'_hz'] = df.pop(name+'_sum')/df.paths
    df.to_csv(out/'controls.csv',index=False,float_format='%.12g',lineterminator='\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('assets','cache','out'):
        parser.add_argument('--'+key,type=Path,required=True)
    args = parser.parse_args()
    main(args.assets,args.cache,args.out)
