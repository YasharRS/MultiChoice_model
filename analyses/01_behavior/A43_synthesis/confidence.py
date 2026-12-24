"""Exploratory R10 confidence tests using 20 observers and 10 repeats per task.

Default verification needs only the public A40 aggregates and SciPy.
--data-dir additionally checks the source C1 reports and native paths without
exporting any observer-level or trial-level records. See confidence.md.
"""
import argparse
import csv
from math import isclose, sqrt, isfinite
from pathlib import Path
from scipy.stats import t

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / 'A40_fit' / 'files'
DEST = HERE / 'files' / 'confidence_tests.csv'
H, W = 20, 10
KEY = ('task', 'category', 'replacement_pct')


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def key(row):
    return tuple(row[k] for k in KEY)


def check(condition, detail):
    if not condition:
        raise ValueError(detail)


def compare(a, b, detail):
    check(isclose(float(a), float(b), rel_tol=1e-8, abs_tol=1e-10), detail)


def calculate():
    cells = [r for r in read(SOURCE / 'cell_intervals.csv') if r['metric'] == 'confidence']
    support = {key(r): r for r in read(SOURCE / 'fit_cells.csv')}
    check({key(r) for r in cells} == set(support) and len(cells) == len(support) == 35,
          'Expected exactly 35 distinct confidence cells')
    check(sum(r['task'] == '3class' for r in cells) == 15, 'Incorrect task size')
    result = []
    for r in cells:
        meta = support[key(r)]
        # The A40 model point estimate pools paths. For Welch, use the
        # archived mean of repeat means minus the mean of observer means.
        human = float(r['human'])
        diff = float(r['unit_mean_gap'])
        a, b = float(r['human_sem'])**2, float(r['wang_sem'])**2
        se = sqrt(a + b)
        check(isfinite(se) and se > 0, key(r))
        df = (a + b)**2 / (a*a/(H-1) + b*b/(W-1))
        stat = diff / se
        prob = 2 * t.sf(abs(stat), df)
        bound = se * t.isf(.025, df)
        sim = se * t.isf(.025 / len(cells), df)
        result.append(dict(
            **{k:r[k] for k in KEY},
            n_people=H, n_repeats=W,
            eligible_images=int(meta['C1_paths'])//W,
            human_reports=int(meta['human_confidence']),
            model_reports=int(meta['wang_confidence']), eligible_model_paths=int(meta['C1_paths']),
            human_mean=human, wang_mean=human+diff, wang_minus_human=diff,
            human_sem=sqrt(a), wang_sem=sqrt(b), se=se, welch_t=stat, df=df,
            p_raw=prob, low95=diff-bound, high95=diff+bound,
            bonf_low95=diff-sim, bonf_high95=diff+sim))
    previous = 0.
    for i,r in enumerate(sorted(result,key=lambda r:r['p_raw'])):
        previous = min(1., max(previous, (len(result)-i)*r['p_raw']))
        r['p_holm35'] = previous
        r['reject_holm35'] = int(previous < .05)
    return result


def check_source(folder, result):
    # The original A40 loader applies the DT3 screen, C1 mask and fixed
    # model readout. Compare direct SciPy tests with the aggregate method.
    import sys
    import numpy as np
    from scipy.stats import ttest_ind
    sys.path.insert(0, str(HERE.parent))
    from A40_fit import fit
    matched = {key(r): r for r in result}
    checked = set()
    for task in ('3class','4class'):
        classes, grid, _, mask, h, w, *_ = fit.data(folder,task)
        for j,cat in enumerate(classes):
            for q,level in enumerate(fit.LEVELS):
                k = task, str(cat), str(level)
                r = matched[k]
                idx = grid[j,q]
                hu, wu = h[:,idx,2], w[:,idx,2]
                check(np.isfinite(hu).sum() == r['human_reports'], k)
                check(np.isfinite(wu).sum() == r['model_reports'], k)
                check(mask[idx].sum() == r['eligible_images'], k)
                hm, wm = np.nanmean(hu,axis=1), np.nanmean(wu,axis=1)
                check(hm.size==H and wm.size==W and np.isfinite(hm).all() and np.isfinite(wm).all(), k)
                x = ttest_ind(wm,hm,equal_var=False)
                lo,hi = x.confidence_interval()
                sim_lo,sim_hi = x.confidence_interval(confidence_level=1-.05/len(result))
                for field,value in dict(human_mean=hm.mean(),wang_mean=wm.mean(),
                        welch_t=x.statistic,df=x.df,p_raw=x.pvalue,low95=lo,high95=hi,
                        bonf_low95=sim_lo,bonf_high95=sim_hi).items():
                    compare(r[field],value,(k,field))
                checked.add(k)
    check(checked == set(matched),'Incomplete source verification')
    print('Direct tests from C1 participant and repeat means verified for all 35 conditions.')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-dir',type=Path,help='Restricted DT3/C1 input directory')
    ap.add_argument('--write',action='store_true',help='Rebuild the aggregate CSV')
    opts = ap.parse_args()
    results = calculate()
    if opts.data_dir:
        check_source(opts.data_dir,results)
    if opts.write:
        with DEST.open('w',encoding='utf-8',newline='') as dest:
            writer = csv.DictWriter(dest,fieldnames=results[0],lineterminator='\n')
            writer.writeheader()
            for r in results:
                writer.writerow({k:format(v,'.12g') if isinstance(v,float) else v for k,v in r.items()})
    saved = read(DEST)
    check(len(saved)==len(results),'Incorrect number of tests')
    for x,y in zip(results,saved):
        check(key(x)==key(y) and x.keys()==y.keys(),key(x))
        for field in x.keys()-set(KEY):
            compare(x[field],y[field],(key(x),field))
    print('Verified',len(results),'Welch tests. Nominal p < .05:',
          sum(r['p_raw'] < .05 for r in results), 'Holm p < .05:',
          sum(r['reject_holm35'] for r in results))


if __name__ == '__main__':
    main()
