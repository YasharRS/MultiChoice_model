"""Decompose each observed difference in Brier loss. No new hypothesis tests."""
import argparse
from pathlib import Path
import numpy as np

from primary import LEVELS, individual_brier, load, save, fit


def terms(human, ch, k):
    # First average over valid responses to a specific image.
    observed = human >= 0
    n = observed.sum(0)
    q = np.stack([(ch==c).mean(0) for c in [*range(k),-1]])
    concentration = (q**2).sum(0)
    match = np.zeros(ch.shape[1])
    for option in range(k):
        match += q[option]*(human==option).sum(0)/n
    score = 1 + concentration - 2*match
    fit.same(score, np.nanmean(individual_brier(human,ch,k),axis=0))
    return concentration, match, score


def main(data_dir, archive, out):
    rows = []
    for k in (3,4):
        _, grid, _, (h,w,a), _, _ = load(data_dir, archive, k)
        complete = (w>=0).all(0) & (a>=0).all(0)
        wang, acc = terms(h,w,k), terms(h,a,k)
        for tag, idx in [('all',grid.ravel()),('fully_resolved',np.flatnonzero(complete)),
                         *[(str(level),grid[:,j].ravel()) for j,level in enumerate(LEVELS)]]:
            u,v = [np.array(value)[:,idx].mean(1) for value in (wang,acc)]
            norm, align, delta = v[0]-u[0], 2*(u[1]-v[1]), v[2]-u[2]
            fit.same(norm+align,delta)
            rows.append(dict(task=str(k)+'class',subset=tag,images=len(idx),
                wang_concentration=u[0],accumulator_concentration=v[0],
                wang_mass_on_human=u[1],accumulator_mass_on_human=v[1],
                wang_brier=u[2],accumulator_brier=v[2],uniform_brier=1-1/k,
                concentration_term=norm,agreement_term=align,advantage=delta))
    save({'choice_detail':rows},out)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,required=True)
    parser.add_argument('--accumulator',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    main(args.data_dir,args.accumulator,args.out)
