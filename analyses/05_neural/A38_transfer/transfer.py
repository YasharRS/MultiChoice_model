"""Reconstruct R10 visual input, verify native schedules, and analyze transmission.

Only aggregate outputs are written by default. --local-cache is optional and
restricted to outside the repository. No simulator or random input is run.
"""
from pathlib import Path
from collections import defaultdict
import argparse
import hashlib
import json
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / 'A37_vision'
sys.path.insert(0, str(PREVIOUS))
from selectivity import data, save, replay, RELEASE, LEVELS

# All boundaries are physical ticks on the 0.1-ms grid. Windows are half-open.
START, EARLY, END = 667, 1017, 5667
WINDOWS = [('first35', START, EARLY), ('next35', EARLY, EARLY+350),
           ('whole', START, END)] + [
    (f'segment{i+1}', START+i*1000, START+(i+1)*1000) for i in range(5)]
TRIALS = 10000
BOOT_SEED = 38041


def ratio(num, den):
    return np.divide(num, den, out=np.full(np.broadcast_shapes(np.shape(num),np.shape(den)),np.nan),
                     where=np.asarray(den)>0)


def leader(a):
    """Index of unique leader, -1 for an active tie and -2 for no input."""
    total = a.sum(-1)
    top = np.sort(a,axis=-1)
    clear = (top[...,-1]-top[...,-2]) > 1e-12*total
    return np.where(total==0,-2,np.where(clear,a.argmax(-1),-1))


def split(a, y):
    """Target and two rival summaries for every image, preserving middle axes."""
    n,k = len(y),a.shape[-1]
    lookup = np.arange(n)
    by_option = np.moveaxis(a,-1,1)
    others = by_option[np.arange(k)[None,:]!=y[:,None]].reshape(n,k-1,*a.shape[1:-1])
    return by_option[lookup,y],others.max(1),others.mean(1)


def tick_digest(rates, edges):
    # Stream the exact little-endian time x replica x option array to avoid
    # materializing a 30,000-tick buffer. Include controls and padding.
    nt = 30000
    dims = [nt,len(rates),rates.shape[-1]]
    h = hashlib.sha256(json.dumps(dict(dt_ms=.1,shape=dims),sort_keys=True).encode())
    zeros = bytes(len(rates)*rates.shape[-1]*8)
    h.update(zeros*int(edges[0]))
    for b,w in enumerate(np.diff(edges)):
        h.update(rates[:,b].astype('<f8',copy=False).tobytes(order='C')*int(w))
    tail = nt-int(edges[-1])
    while tail:
        step = min(tail,500)
        h.update(zeros*step)
        tail -= step
    return h.hexdigest()


def verify(task, folder, first, pools, rates, tables):
    replay.verify_release(task,folder.parent)
    with np.load(folder/'input_capsule.npz') as z:
        edges = z['output_tick_edges']
        observed = z['observation_tick_edges']
        gain = float(z['task_output_unit_gain'])
        counts = z['unit_first_event_by_bin'].astype(np.int64)
        assert float(z['dt_ms'])==.1 and z['default_sigma_hz']==0
    protocol = replay.read(RELEASE/task/'protocol.json')
    scale = gain*protocol['mu0']
    n,nb,k = rates.shape
    assert edges[0]==START and edges[-1]==END and nb==30
    np.testing.assert_array_equal(edges,observed+167)
    assert (edges[:-1]>=observed[1:]).all()
    widths = np.diff(edges)
    assert set(widths)=={166,167}
    for j,ids in enumerate(pools):
        bins = first[:,ids]
        hist = np.array([np.bincount(row,minlength=31)[1:] for row in bins])
        np.testing.assert_array_equal(hist,counts[:,:,j])
    cum = counts.cumsum(1)
    weights = np.exp(cum-cum.max(2,keepdims=True))
    shares = weights/weights.sum(2,keepdims=True)
    added = counts.sum(2)
    active = added>0
    mass = rates*(widths[None,:,None]/10000)
    np.testing.assert_allclose(mass,shares*added[:,:,None]*scale,atol=1e-12,rtol=0)
    np.testing.assert_allclose(mass.sum(-1),scale*added,atol=1e-12,rtol=0)
    assert np.array_equal(rates.sum(-1)==0,~active)
    np.testing.assert_array_equal(leader(cum)[active],leader(rates)[active])
    np.testing.assert_array_equal(leader(cum)[active],leader(shares)[active])
    raw = folder/'raw'
    log = replay.read(raw/'dataset_manifest.json')
    audit = replay.read(HERE.parents[1]/'06_audits/A26_selection/files/aggregates.json')['tasks'][task]['rates']
    assert log['mu0']==protocol['mu0'] and log['status']=='complete_verified'
    assert len(log['batches'])==audit['total_batches']
    coverage = np.zeros((10,n),int)
    max_diff = 0.
    verified = {}
    for row in log['batches']:
        with np.load(raw/row['raw_file']) as z:
            idx = z['image_indices_0']
            use = z['phase']=='data'
            ii = idx[use]
            assert (ii>=0).all() and (ii<n).all() and use.sum()==row['data_images']
            rr = int(z['repeat'])
            assert rr==row['repeat']
            np.add.at(coverage[rr],ii,1)
            physical = z['input_bin_rates_hz']
            np.testing.assert_array_equal(z['input_rate_tick_edges'],edges)
            max_diff = max(max_diff,np.max(np.abs(physical[use]-rates[ii])))
            fingerprint = hashlib.sha256(physical.tobytes()).digest()
            if fingerprint not in verified:
                verified[fingerprint] = tick_digest(physical,edges)
            assert row['input_sha256']==str(z['input_schedule_sha256'])==verified[fingerprint]
    assert len(verified)==audit['distinct_verified_30000_tick_schedules']
    assert max_diff<=1e-11 and rates.size*10==audit['all_data_values']
    np.testing.assert_array_equal(coverage,np.ones_like(coverage))
    np.testing.assert_allclose(rates.max(),audit['max_hz'],atol=1e-11,rtol=0)
    tables['rate_checks'].append(dict(task=task,images=n,memberships=sum(map(len,pools)),
        distinct_sites=len(np.unique(np.concatenate(pools))),conversion_gain=gain,mu0=protocol['mu0'],
        expected_events_per_new_membership=scale,batches=len(log['batches']),unique_schedules=len(verified),
        paths=coverage.sum(),rate_values=rates.size*10,max_abs_error_hz=max_diff,
        tolerance_hz=1e-11,max_rate_hz=rates.max(),max_step_probability=rates.max()/10000,
        bins_per_image=nb,image_bins=n*nb,active_bins=active.sum(),silent_bins=(~active).sum(),
        active_top_ties=int((leader(rates)==-1).sum()),
        changed_active_leaders=np.count_nonzero((leader(cum)!=leader(rates))&active),
        max_event_balance_error=np.max(np.abs(mass.sum(-1)-added*scale))))
    return edges,counts,cum,shares,mass


def masks(cats, y, levels):
    # The N01 reference example is checked before the rest of the grid.
    names = (['cow','dog','horse'] if len(cats)==3 else list(cats))
    for target in [*names,'all']:
        for lev in (80,68,74,86,92,'all'):
            if lev=='all' and target!='all':
                continue
            use = np.ones(len(y),bool)
            if lev!='all':
                use &= levels==lev
            if target!='all':
                use &= cats[y]==target
                assert use.sum()==36
            yield target,lev,use


def curves(task, cats, y, levels, edges, counts, cum, prob, rates, mass, tables):
    target, best, avg = split(rates,y)
    sums = rates.sum(2)
    active = sums>0
    winners = leader(rates)
    tied = winners==-1
    dose = mass.cumsum(1)
    q, br, ar = split(dose,y)
    st = leader(dose)
    cum_target,cum_best,cum_avg = split(cum,y)
    for category,lv,use in masks(cats,y,levels):
        meta = dict(task=task,category=category,replacement_pct=lv,images=int(use.sum()))
        for b,(left,right) in enumerate(zip(edges,edges[1:])):
            info = dict(**meta,bin=b+1,start_ms=left/10,end_ms=right/10)
            ac = active[use,b]
            lead = winners[use,b]
            labels = y[use]
            t = target[use,b]
            tables['timecourse'].append(dict(**info,active_images=ac.sum(),silent=(~ac).sum(),
                target_unique=(lead==labels).sum(),rival_unique=((lead>=0)&(lead!=labels)).sum(),
                tied=tied[use,b].sum(),mean_target_count=cum_target[use,b].mean(),
                mean_best_rival_count=cum_best[use,b].mean(),mean_other_count=cum_avg[use,b].mean(),
                target_hz=t.mean(),strongest_rival_hz=best[use,b].mean(),
                average_rival_hz=avg[use,b].mean(),total_hz=sums[use,b].mean(),
                target_minus_best_hz=(t-best[use,b]).mean(),target_minus_avg_hz=(t-avg[use,b]).mean(),
                cum_target_events=q[use,b].mean(),cum_best_rival_events=br[use,b].mean(),
                cum_mean_rival_events=ar[use,b].mean(),
                cum_target_unique_pct=100*(st[use,b]==labels).mean(),
                cum_ties=int((st[use,b]==-1).sum()),cum_silent=int((st[use,b]==-2).sum())))
            if category=='all':
                continue
            for j,option in enumerate(cats):
                z = prob[use,b,j][ac]
                tables['option_bins'].append(dict(**info,option=option,observed_end_ms=(right-167)/10,
                    active_images=len(z),new_memberships=counts[use,b,j].mean(),
                    cumulative_memberships=cum[use,b,j].mean(),
                    active_mean_softmax_pct=100*z.mean() if len(z) else None,
                    rate_hz=rates[use,b,j].mean(),expected_events=mass[use,b,j].mean(),
                    cumulative_events=dose[use,b,j].mean()))
    return dict(target_hz=target,best_rival_hz=best,mean_rival_hz=avg,
                target_minus_best_hz=target-best,target_minus_mean_hz=target-avg,
                cumulative_dose=dose,rate_leader=winners,dose_leader=st)


def mean(v):
    v = np.asarray(v)
    return v.mean() if v.size else None


def timing(task, cats, y, levels, edges, counts, cum, prob, rates, tables):
    winners = leader(rates)
    target,best,avg = split(rates,y)
    target_counts,_,_ = split(counts,y)
    active = rates.sum(-1)>0
    new = leader(counts)
    labels = y[:,None]
    total = rates.sum(-1)
    tlead = winners==labels
    rlead = (winners>=0)&~tlead
    peak_share = prob.max(-1)
    entropy = -(prob*np.log(prob)).sum(-1)/np.log(len(cats))
    high = peak_share>=.95
    va = pd.read_csv(PREVIOUS/'files/vision_cells.csv')
    va = va[va.task==task].set_index(['category','replacement_pct'])
    per_image = {}
    for key,left,right in WINDOWS:
        overlap = np.maximum(np.minimum(edges[1:],right)-np.maximum(left,edges[:-1]),0)
        assert overlap.sum()==right-left
        width_ms = overlap/10
        valid_bins = overlap>0
        idx = np.flatnonzero(valid_bins)
        seconds = overlap/10000
        dose = (rates*seconds[None,:,None]).sum(1)
        final = dose.sum(1)
        positive = final>0
        t,b,a = split(dose,y)
        dl = leader(dose)
        no = dl==-2
        ld = leader(cum[:,idx[-1]])
        live = active & valid_bins
        did_both = (ld>=0)&(dl>=0)
        lead_ms = tlead@width_ms
        silence_ms = (~active)@width_ms
        tied_ms = (winners==-1)@width_ms
        rival_ms = rlead@width_ms
        np.testing.assert_allclose(lead_ms+silence_ms+tied_ms+rival_ms,(right-left)/10,rtol=0,atol=1e-10)
        assert np.all(no==~positive)
        np.testing.assert_allclose(target@seconds,t,atol=1e-12,rtol=0)
        np.testing.assert_allclose(avg@seconds,a,atol=1e-12,rtol=0)
        assert np.all(best@seconds >= b-1e-11)
        def onset(hit):
            seen = hit & valid_bins
            return np.where(seen.any(1),(np.maximum(edges[seen.argmax(1)],left)-left)/10,np.nan)
        tfirst = onset(tlead)
        first = onset(active)
        raw_first = onset(target_counts>0)
        def peak(v):
            loc = v[:,idx].argmax(1)
            val = v[:,idx].max(1)
            return val,np.where(val>0,(np.maximum(edges[idx[loc]],left)-left)/10,np.nan)
        peak_hz,at_peak = peak(target)
        total_peak,when_total = peak(total)
        m = ratio(100*t,final)
        # Conditional share is missing when the stimulus supplied no input.
        if key in ('first35','whole'):
            per_image[key] = dict(total_events=final,target_events=t,
                target_minus_best=t-b,target_minus_avg=t-a,
                target_lead_ms=lead_ms,active_ms=live@width_ms,
                unique_target_pct=100.*(dl==y),switch_pct=100.*((ld!=dl)&did_both),
                unique_both_pct=100.*did_both)
        for category,lv,u in masks(cats,y,levels):
            im = u & positive
            q = dict(task=task,category=category,replacement_pct=lv,window=key,
                     start_ms=left/10,end_ms=right/10,images=int(u.sum()))
            def conditional(x):
                return mean(x[u & np.isfinite(x)])
            tables['windows'].append(dict(**q,
                no_input=no[u].sum(),positive=im.sum(),
                unique_target=(dl[u]==y[u]).sum(),unique_rival=((dl[u]>=0)&(dl[u]!=y[u])).sum(),
                tied=(dl[u]==-1).sum(),target_lead_pct=100*(dl[u]==y[u]).mean(),
                total_events=final[u].mean(),target_events=t[u].mean(),
                avg_rival_events=a[u].mean(),best_rival_events=b[u].mean(),
                target_minus_avg=(t-a)[u].mean(),target_minus_best=(t-b)[u].mean(),
                sum_of_binwise_best=(best[u]@seconds).mean(),
                target_share_active_pct=conditional(m),
                target_lead_ms=lead_ms[u].mean(),rival_lead_ms=rival_ms[u].mean(),
                tie_ms=tied_ms[u].mean(),silent_ms=silence_ms[u].mean(),
                mean_target_hz=t[u].mean()*10000/(right-left),
                total_mean_hz=final[u].mean()*10000/(right-left),
                total_peak_hz=total_peak[u].mean(),target_peak_hz=peak_hz[u].mean(),
                input_onset_ms=conditional(first),total_peak_at_ms=conditional(when_total),
                target_peak_at_ms=conditional(at_peak),n_target_lead=int(np.isfinite(tfirst[u]).sum()),
                first_target_lead_ms=conditional(tfirst)))
            # The first selected target membership belongs to a source bin, even if
            # only part of that bin is delivered by the end of this prefix.
            if key not in ('first35','whole'):
                continue
            if category!='all':
                ref = va.loc[category,lv]
                if key=='whole':
                    np.testing.assert_allclose(conditional(m),ref.full_target_share_pct,atol=1e-8,rtol=0)
                else:
                    np.testing.assert_allclose((t-a)[u].mean(),ref.early_dose_margin,atol=1e-8,rtol=0)
                    assert im.sum()==ref.early_positive
            compare = did_both & u
            tables['leader_changes'].append(dict(**q,
                prefix_ties=(ld[u]==-1).sum(),prefix_silent=(ld[u]==-2).sum(),
                dose_ties=(dl[u]==-1).sum(),dose_silent=no[u].sum(),
                both_unique=compare.sum(),agree=int(np.sum(compare&(ld==dl))),
                changed=int(np.sum(compare&(ld!=dl))),
                changed_pct=mean(100*(ld[compare]!=dl[compare])),
                target_to_rival=int((compare&(ld==y)&(dl!=y)).sum()),
                rival_to_target=int((compare&(ld!=y)&(dl==y)).sum()),
                rival_to_other=int((compare&(ld!=y)&(dl!=y)&(ld!=dl)).sum()),
                n_target_pool_contributed=int(np.isfinite(raw_first[u]).sum()),
                first_target_pool_delivery_ms=conditional(raw_first)))
            positive_bins = live[u]
            eligible = (new[u]>=0)&(winners[u]>=0)&positive_bins
            tg = tlead[u]
            wrong = rlead[u]
            top = peak_share[u]
            rival_dom = positive_bins & wrong & high[u]
            z = prob[u][positive_bins]
            # A saturated leader can have small positive rivals even when float64
            # has rounded its own share to one.
            tables['shape'].append(dict(**q,
                image_bins=valid_bins.sum()*u.sum(),active_bins=positive_bins.sum(),
                ties=int(((winners[u]==-1)&positive_bins).sum()),
                new_and_cumulative_unique=eligible.sum(),
                different_new_and_cumulative=int(((new[u]!=winners[u])&eligible).sum()),
                mean_top_share_pct=mean(100*top[positive_bins]),
                mean_normalized_entropy=mean(entropy[u][positive_bins]),
                top95=int((high[u]&positive_bins).sum()),top99=int(((top>=.99)&positive_bins).sum()),
                top95_pct=mean(100*high[u][positive_bins]),
                top99_pct=mean(100*(top[positive_bins]>=.99)),
                rounded_one=int((top[positive_bins]==1.).sum()),min_positive_share=z.min() if z.size else None,
                target_top95=int((tg&high[u]&positive_bins).sum()),rival_top95=rival_dom.sum(),
                top95_ms=(high[u]*positive_bins@width_ms).mean(),
                target_top95_ms=(high[u]*positive_bins*tg@width_ms).mean(),
                rival_top95_ms=(rival_dom@width_ms).mean(),
                total_peak_source_hz=rates[u][:,idx,:].max()))
            for j,name in enumerate(cats):
                if category=='all':
                    continue
                option_dose = dose[:,j]
                rival_max = (option_dose==b)&positive
                tables['option_windows'].append(dict(**q,option=name,role='target' if name==category else 'rival',
                    active_images=im.sum(),mean_events=option_dose[u].mean(),
                    mean_share_active_pct=mean(100*option_dose[im]/final[im]),
                    option_leads=(dl[u]==j).sum(),
                    tied_or_best_rival=None if name==category else int(rival_max[u].sum()),
                    target_minus_option=(t-option_dose)[u].mean()))
    return per_image


def endpoints(task,cats,y,levels,objects,profiles,tables):
    # Pair the same objects at both levels. Each object carries all its views.
    rng = np.random.default_rng(BOOT_SEED + len(cats))
    ids = np.unique(objects)
    category = np.array([y[objects==o][0] for o in ids])
    strata = [np.flatnonzero(category==j) for j in range(len(cats))]
    sample = np.concatenate([rng.choice(a,(TRIALS,len(a))) for a in strata],axis=1)
    for key,values in profiles.items():
        for measure,v in values.items():
            if measure in ('switch_pct','unique_both_pct'):
                continue
            x,z = [np.array([v[(levels==lv)&(objects==o)].mean() for o in ids]) for lv in (68,92)]
            d = z-x
            loo = (d.sum()-d)/(len(d)-1)
            lo,hi = np.quantile(d[sample].mean(1),[.025,.975])
            tables['paired_changes'].append(dict(task=task,window=key,measure=measure,objects=len(ids),
                mean68=x.mean(),mean92=z.mean(),change=d.mean(),lower95=lo,upper95=hi,
                min_omit_one=loo.min(),max_omit_one=loo.max(),n_increasing=(d>0).sum(),
                n_decreasing=(d<0).sum()))
        num, den = values['switch_pct'], values['unique_both_pct']
        a,b = [np.array([v[objects==o].sum() for o in ids]) for v in [num,den]]
        bs = ratio(100*a[sample].sum(1),b[sample].sum(1))
        loo = ratio(100*(a.sum()-a),b.sum()-b)
        lo,hi = np.nanquantile(bs,[.025,.975])
        tables['leader_sensitivity'].append(dict(task=task,window=key,images=len(y),objects=len(ids),
            unique_pairs=round(b.sum()/100),changes=round(a.sum()/100),
            changed_pct=100*a.sum()/b.sum(),lower95=lo,upper95=hi,
            min_omit_one=loo.min(),max_omit_one=loo.max()))


def main(assets, out, cache):
    if cache is not None:
        if cache.resolve().is_relative_to(HERE.parents[2]):
            raise ValueError('Keep the local cache outside the repository.')
        cache.mkdir(parents=True,exist_ok=True)
    tables = defaultdict(list)
    for task in replay.TASKS:
        first,cats,y,levels,objects,pools,rates = data(assets,task)
        edges,counts,cum,p,mass = verify(task,assets/task,first,pools,rates,tables)
        history = curves(task,cats,y,levels,edges,counts,cum,p,rates,mass,tables)
        profiles = timing(task,cats,y,levels,edges,counts,cum,p,rates,tables)
        endpoints(task,cats,y,levels,objects,profiles,tables)
        if cache is not None:
            np.savez_compressed(cache/(task+'.npz'),index=np.arange(len(y)),classes=cats,
                target=y,replacement=levels,output_ticks=edges,new_events=counts,
                prefix_counts=cum,allocation=p,rates_hz=rates,**history)
        print(task,'verified schedules for',len(y)*10,'paths')
    save(out,tables)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--local-cache',type=Path,help='Optional intermediate arrays outside repository')
    args = parser.parse_args()
    main(args.assets,args.out,args.local_cache)
