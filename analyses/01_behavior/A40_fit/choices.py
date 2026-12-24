"""Partition response errors and distinguish accuracy from response coverage."""
import argparse
from collections import defaultdict

import numpy as np
import pandas as pd
from fit import CAT, LEVELS, KEY, Path, data, same, save


def analyze(folder,task,tables):
    cats,grid,src,c1,h,w,human,wang,ref,protocol = data(folder,task)
    k = len(cats)
    reader = pd.read_csv(CAT/'05_neural/A39_wang/files/reader_cells.csv').set_index(KEY)
    previous = pd.read_csv(CAT/'05_neural/A38_transfer/files/transfer_cells.csv').set_index(KEY)
    rng = np.random.default_rng(40000+k)
    wh = rng.multinomial(20,np.full(20,.05),size=10000)
    ww = rng.multinomial(10,np.full(10,.1),size=10000)
    category_rows = []
    tv_draws = []
    for i,cat in enumerate(cats):
        for j,v in enumerate(LEVELS):
            ids = grid[i,j]
            key = dict(task=task,category=cat,replacement_pct=v)
            hcount = np.stack([(human[:,ids]==alt).sum(1) for alt in range(k)],axis=1)
            wc = np.stack([(wang[:,ids]==alt).sum(1) for alt in range(k)],axis=1)
            wc = np.column_stack([wc,(wang[:,ids]<0).sum(1)])
            hc = np.column_stack([hcount,np.zeros(20,int)])
            assert (wc.sum(1)==36).all()
            htot,wtot = hc.sum(0),wc.sum(0)
            nh,nw = htot.sum(),wtot.sum()
            ph,pw = htot/nh,wtot/nw
            un = wtot[-1]
            decided = nw-un
            row = reader.loc[(task,cat,v)]
            old = previous.loc[(task,cat,v)]
            same([wtot[i],un,decided,nh],[row.correct,row.timeout,row.resolved,old.human_trials])
            same([100*ph[i],100*pw[i]],[old.human_accuracy_pct,old.wang_accuracy_pct])
            elapsed = np.nanmean(w[:,ids,1])
            offset = ref['DT_offset_s']*1000-50
            same(elapsed,offset+row.mean_crossing_ms)
            hb,wb = wh@hc,ww@wc
            delta = 100*(wb/nw-hb/hb.sum(1,keepdims=True))
            q = np.quantile(delta,[.025,.975],axis=0)
            for alt,name in enumerate([*cats,'unresolved']):
                tables['choice_shares'].append(dict(**key,response=name,
                    role='timeout' if alt==k else 'target' if alt==i else 'rival',
                    human_count=htot[alt],wang_count=wtot[alt],human_pct=100*ph[alt],
                    wang_pct=100*pw[alt],gap_pp=100*(pw[alt]-ph[alt]),
                    lower95=q[0,alt],upper95=q[1,alt]))
            tv = .5*np.abs(pw-ph).sum()*100
            tv_draws.append(.5*abs(delta).sum(1))
            bounds = np.quantile(tv_draws[-1],[.025,.975])
            acc = 100*pw[i]
            cond = 100*wtot[i]/decided
            # Same image weights in the two task arms. Images without a choice are identifiable.
            with_choice = np.isfinite(w[:,ids,1]).any(0)
            matched = ids[with_choice]
            hm = np.nanmean(h[:,matched,0],axis=0).mean()
            wm = np.nanmean(np.where(wang[:,matched]>=0,w[:,matched,0],np.nan),axis=0).mean()
            dep = np.nanmean(h[:,ids,1])
            earliest = ref['decision_gate_ms']+ref['readout']['dwell_ms']+offset
            info = dict(**key,images_without_choice=36-len(matched),paths=nw,decided=decided,
                timeout_pct=100*un/nw,human_accuracy_pct=100*ph[i],wang_accuracy_pct=acc,
                all_gap_pp=acc-100*ph[i],resolved_accuracy_pct=cond,
                resolved_gap_pp=cond-100*ph[i],difference_due_to_denominator_pp=acc-cond,
                matched_images=len(matched),equal_image_human_pct=hm,equal_image_wang_resolved_pct=wm,
                matched_resolved_gap_pp=wm-hm,choice_tv_pp=tv,lower95=bounds[0],upper95=bounds[1],
                excess_tv_above_accuracy_gap_pp=tv-abs(acc-100*ph[i]),
                human_departure_ms=dep,wang_departure_ms=elapsed,departure_gap_ms=elapsed-dep,
                earliest_allowed_ms=earliest,floor_above_human_ms=max(0,earliest-dep),
                at_floor_pct=100*row.at_floor/decided,after_input=row.after_input,
                mean_rate_wait_ms=row.mean_wait_rate_ms,mean_gap_wait_ms=row.mean_extra_wait_gap_ms,
                mean_retry_ms=row.mean_retry_delay_ms,mean_exposure_pct=old.mean_exposure_pct)
            tables['coverage'].append(info)
            category_rows.append(info)
    frame = pd.DataFrame(category_rows)
    for level in ['all',*LEVELS]:
        group = frame if level=='all' else frame[frame.replacement_pct==level]
        key = dict(task=task,replacement_pct=level,cells=len(group))
        avg = group.drop(columns=[*KEY,'paths','decided','images_without_choice','matched_images','after_input']).mean()
        avg['lower95'],avg['upper95'] = np.quantile(
            np.stack(tv_draws)[group.index].mean(0),[.025,.975])
        tables['coverage_summary'].append(dict(**key,paths=group.paths.sum(),decisions=group.decided.sum(),
            no_choice_images=group.images_without_choice.sum(),**avg.to_dict(),
            resolved_mae_pp=abs(group.resolved_gap_pp).mean(),all_mae_pp=abs(group.all_gap_pp).mean(),
            cells_below_floor=(group.floor_above_human_ms>0).sum(),
            cells_direction_changed=(group.resolved_gap_pp*group.all_gap_pp<0).sum()))
    print(task,'checked all response counts and translated circuit times.')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError('Enable assertions for reference checks.')
    tables = defaultdict(list)
    for task in ['3class','4class']:
        analyze(args.data_dir,task,tables)
    save(tables,args.out)
