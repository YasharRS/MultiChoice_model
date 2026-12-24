"""Additive descriptions of R10 target shares and matched human accuracy differences."""
from collections import defaultdict
import numpy as np
import pandas as pd
from trace import (CAT, KEY, ROUTES, groups, load, mean, options, same, save, score)


def share_vectors(d):
    """Track mass assigned to the target. Final comparison is the actual 0 or 1 outcome."""
    hit,y = d.hit,d.y
    counts = score(d.counts,y)
    full = score(d.full,y)
    # The unresolved branch drops all full-input target mass at the coverage step.
    def stopped(values):
        a = np.zeros(len(hit))
        a[hit] = score(values[hit],y[hit])
        return a
    return dict(human=d.pool,final_counts=counts,full_input=full,
        covered_input=full*hit,stopped_input=stopped(d.dose),
        pool50=stopped(d.z.event[:,50]),native=stopped(d.native),wang=1.*(d.c==y))


def balance(d,table):
    """Two exact, complementary identities. One uses shares, one uses human responses."""
    vectors = share_vectors(d)
    keys = list(vectors)
    x = np.column_stack(list(vectors.values()))*100
    steps = ['count_gap','delivery','coverage','cutoff','pool_change','window_change','hard_choice']
    change = np.diff(x,axis=1)
    same(change.sum(1),x[:,-1]-x[:,0])
    correct,error,timeout = (d.flags[key] for key in ['correct','error','timeout'])
    # Under equal image weights compare each outcome to the observed human rate on that image.
    terms = dict(weighting=d.ph-d.pool,correct_against_error=correct*(1-d.ph),
                 **{name:-d.ph*error*(d.route==name) for name in ROUTES},unresolved=-d.ph*timeout)
    decomp = np.column_stack(list(terms.values()))*100
    same(decomp.sum(1),x[:,-1]-x[:,0])
    for base,use in groups(d):
        row = dict(**base,paths=use.sum(),images=len(np.unique(d.idx[use])),
                   **dict(zip(keys,x[use].mean(0))),
                   **dict(zip(steps,change[use].mean(0))),gap_pp=mean(x[use,-1]-x[use,0]))
        table['target_shares'].append(row)
        g = decomp[use].mean(0)
        same(g.sum(),row['gap_pp'])
        table['human_balance'].append(dict(**base,**dict(zip(terms,g)),gap_pp=g.sum(),
            rival_loss=-g[2:-1].sum(),timeout_loss=-g[-1],
            human_same_error_pp=100*np.nansum(d.pchoice[use&error])/use.sum()))
        for group,sel in [('correct',correct),('error',error),('timeout',timeout)]:
            q = sel&use
            if not q.any():
                continue
            every = np.bincount(d.idx,weights=d.hit)
            repeats = every[d.idx]
            result = dict(**base,outcome=group,paths=q.sum(),images=len(np.unique(d.idx[q])),
                human_target_pct=100*mean(d.ph[q]),full_input_target_pct=100*mean(d.full_input[q]==d.y[q]),
                full_target_share_pct=100*mean(x[q,2]/100),full_events=mean(d.full[q].sum(1)),
                images_never_resolved=len(np.unique(d.idx[q&(repeats==0)])),
                mean_early_events=mean(d.z.dose[q,0].sum(1)),
                mean_early_top_rate_hz=mean(d.z.fixed[q,35].max(1)/(d.z.size*.05)))
            if group!='timeout':
                result.update(human_chosen_pct=100*mean(d.pchoice[q]),
                    integrated_chosen_pct=100*mean(d.b[q]==d.c[q]),
                    median_decision_ms=np.median(d.tick[q])/10,
                    target_input_share_pct=mean(x[q,4]),target_pool_share_pct=mean(x[q,5]),
                    target_native_share_pct=mean(x[q,6]))
            table['outcome_support'].append(result)
    grid = np.stack([x[d.cell==i].mean(0) for i in range(5*d.k)])
    for j,name in enumerate(keys[1:],1):
        err = abs(grid[:,j]-grid[:,0])
        prior = abs(grid[:,j-1]-grid[:,0])
        table['target_distances'].append(dict(task=d.task,stage=name,conditions=len(grid),
            target_pct=grid[:,j].mean(),bias_pp=(grid[:,j]-grid[:,0]).mean(),mae_pp=err.mean(),
            step_pp=(grid[:,j]-grid[:,j-1]).mean(),mae_change_pp=(err-prior).mean(),
            closer=(err<prior-1e-10).sum(),farther=(err>prior+1e-10).sum(),
            tied=(abs(err-prior)<=1e-10).sum()))


def resample(d,table):
    # Use per-object sufficient statistics so each draw retains all views and all ten paths.
    # Ratios pool observed paths within each selected set of objects.
    unique,group = np.unique(d.obj,return_inverse=True)
    n = len(unique)
    rng = np.random.default_rng(41010+d.k)
    size = 10000
    weights = np.zeros((size,n))
    for y in range(d.k):
        ids = np.unique(group[d.y==y])
        weights[:,ids] = rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),size=size)
    assert (weights.sum(1)==n).all()
    def totals(v):
        return np.bincount(group,weights=v,minlength=n)
    error = d.flags['error']
    split = error&(d.a==d.y)&(d.b==d.c)
    both = error&(d.a==d.c)&(d.b==d.c)
    # Match within image where both histories occur on different wrong paths.
    left,right = (np.bincount(d.idx,weights=m) for m in (split,both))
    overlap = (left>0)&(right>0)
    assert overlap.any()
    image_group = group[np.argsort(d.idx)[::10]]
    same(image_group[d.idx],group)
    key = image_group[overlap]
    bw = weights[:,key]
    valid = bw.sum(1)>0
    for name,value in [('pool_target_pct',100.*(d.post==d.y)),('crossing_ms',d.tick/10),
                       ('input_target_pct',100.*(d.full_input==d.y))]:
        x,y = [np.bincount(d.idx,weights=value*m)[overlap]/counts[overlap]
               for m,counts in [(split,left),(both,right)]]
        diff = x-y
        low,high = np.quantile((bw[valid]@diff)/bw[valid].sum(1),[.025,.975])
        table['overlap'].append(dict(task=d.task,measure=name,images=len(key),objects=len(set(key)),
            split_paths=left[overlap].sum(),both_paths=right[overlap].sum(),
            count_target=x.mean(),count_chosen=y.mean(),difference=diff.mean(),
            lower95=low,upper95=high,valid_draws=valid.sum()))
    comp = {}
    def report(key,est,boot,leave,paths,objects):
        low,hi = np.nanquantile(boot,[.025,.975])
        table['object_checks'].append(dict(task=d.task,measure=key,paths=paths,objects=objects,
             estimate_pct=est,lower95=low,upper95=hi,omit_min=np.nanmin(leave),omit_max=np.nanmax(leave),
             draws=np.isfinite(boot).sum()))
    for key,mask,values in [
        ('all_match',error,d.route=='all_match'),('count_target_input_chosen',error,split),
        ('input_chosen',error,d.b==d.c),('native_only',error,d.route=='native_only'),
        ('target_after_split',split,d.post==d.y),('target_after_both_chosen',both,d.post==d.y),
        ('human_target_split',split,d.ph),('human_target_both_chosen',both,d.ph),
        ('human_same_rival_split',split,np.nan_to_num(d.pchoice)),
        ('human_same_rival_both_chosen',both,np.nan_to_num(d.pchoice)),
        ('timeout_all',np.ones(len(d.y),bool),~d.hit)]:
        a,b = totals(mask*values),totals(mask)
        top,den = weights@a,weights@b
        boot = np.divide(100*top,den,where=den>0,out=np.full(size,np.nan))
        omit = 100*(a.sum()-a)/(b.sum()-b)
        est = 100*a.sum()/b.sum()
        comp[key] = (est,boot,omit)
        report(key,est,boot,omit,mask.sum(),(b>0).sum())
    for root in ['target_after','human_target','human_same_rival']:
        contrast = [x-y for x,y in zip(comp[root+'_split'],comp[root+'_both_chosen'])]
        report(root+'_difference_pp',*contrast,(split|both).sum(),len(np.unique(d.obj[split|both])))


def make_grid(table,out):
    def cells(frame):
        f = frame[frame.category!='all'].copy()
        f['replacement_pct'] = f.replacement_pct.astype(int)
        assert len(f)==35 and not f.duplicated(KEY).any()
        return f.set_index(KEY).sort_index()
    def previous(path):
        return cells(pd.read_csv(CAT/path))
    info = previous('01_behavior/A40_fit/files/fit_cells.csv')
    a = previous('05_neural/A37_vision/files/vision_cells.csv')
    b = previous('05_neural/A38_transfer/files/transfer_cells.csv')
    c = previous('05_neural/A39_wang/files/reader_cells.csv')
    trace = cells(pd.read_csv(out/'origins_cells.csv'))
    share = cells(pd.DataFrame(table['target_shares']))
    split = cells(pd.DataFrame(table['human_balance']))
    timing = cells(pd.read_csv(out/'timeparts_cells.csv'))
    conf = cells(pd.read_csv(out/'confidence_cells.csv').query('screen=="C1"'))
    readout = pd.read_csv(out/'scores_readout.csv')
    first = cells(readout[readout.earlier=='pools'])
    last = cells(readout[readout.earlier=='native'])
    scores = pd.read_csv(out/'scores_stages.csv').query('cutoff=="crossing"')
    start = [cells(scores[scores.stage==stage]).brier.rename('brier_'+stage)
             for stage in ('counts','allocation','input','pools','choice')]
    for frame in [a,b,c,trace,share,split,timing,conf,first,last,*start]:
        assert frame.index.equals(info.index)
    same(timing.gap_ms,info.departure_ms_gap)
    same(conf.gap,info.confidence_gap)
    same(first.after,last.before)
    same(first.before,start[3])
    same(last.after,start[4])
    same(share.full_input,a.full_target_share_pct)
    same(share.gap_pp,info.accuracy_pct_gap)
    same(split.gap_pp,info.accuracy_pct_gap)
    same(trace.gap_pp,info.accuracy_pct_gap)
    same(trace.errors,c.error)
    same(trace.timeouts,c.never_rate+c.rate_no_gap+c.dwell_short)
    merged = pd.concat([info,
        a[['n_objects','active5_pct','full_target_share_pct']],
        b[['early_target_minus_best','mean_exposure_pct']],
        trace[['errors','all_match','from_input','from_pool','native_only','count_target_input_chosen',
               'split_post_target','errors_full_input_target','errors_post_target']],
        c[['at_floor','never_rate','rate_no_gap','dwell_short','mean_wait_rate_ms','mean_extra_wait_gap_ms']],
        share[['count_gap','delivery','coverage','cutoff','pool_change','window_change','hard_choice']],
        split[['weighting','correct_against_error','rival_loss','timeout_loss']],
        *start[:4],last.before.rename('brier_native'),start[4],
        timing[['floor_ms','minimum_mae_ms','excess_late_ms','early_ms','matched_gap_ms','complete_gap_ms']],
        conf[['mixture','correct_scores','error_scores']].add_prefix('confidence_')],axis=1)
    assert not merged.columns.duplicated().any()
    table['integrated_cells'] = merged.reset_index().to_dict('records')


if __name__=='__main__':
    args = options()
    tables = defaultdict(list)
    for task in ['3class','4class']:
        d = load(args,task)
        balance(d,tables)
        resample(d,tables)
    make_grid(tables,args.out)
    save(args.out,tables)
