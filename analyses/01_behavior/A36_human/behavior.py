"""Rebuild only the human targets, confusions and timing analyses from DT3/C1.

Usage: python behavior.py --data-dir INPUT --out NEW_OUTPUT
No trial or participant records are written. The input is access-controlled.
"""
import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp

CATALOG = Path(__file__).resolve().parents[1].parent
LEVELS = (68, 74, 80, 86, 92)
SCALE = np.array([1, 1000, 1])
LABELS = ('accuracy_pct', 'departure_ms', 'confidence')
DRAW_COUNT = 10_000
SEED = 421703
FIELDS = ('subject_id', 'class_name', 'choice_class', 'noise_level', 'correct',
          'decision_time_s', 'reaction_time_s', 'confidence_0_100',
          'valid_choice', 'valid_DT', 'valid_time_pair', 'valid_C', 'vision_sample_index')


def reference(path):
    return json.loads((CATALOG / path).read_text(encoding='utf-8-sig'))['tasks']


def load(folder, task, classes):
    df = pd.read_csv(folder / f'behavioral_{task}_DT3_C1.csv', usecols=list(FIELDS),
                     encoding='utf-8-sig', float_precision='round_trip')
    assert df.subject_id.nunique() == 20 and len(df) == {'3class': 10785, '4class': 14324}[task]
    assert df[['valid_choice', 'valid_DT', 'valid_time_pair']].all().all()
    assert set(df.class_name) == set(df.choice_class) == set(classes)
    assert (df.correct == (df.choice_class == df.class_name)).all()
    assert df.valid_C.dtype == bool and df.correct.dtype == bool
    assert not df.duplicated(['subject_id', 'vision_sample_index']).any()
    assert df.decision_time_s.gt(0).all() and (df.reaction_time_s >= df.decision_time_s).all()
    df['level'] = np.rint(df.noise_level * 100).astype(int)
    assert set(df.level) == set(LEVELS)
    df['accuracy_pct'] = 100. * df.correct
    df['departure_ms'] = 1000. * df.decision_time_s
    df['click_ms'] = 1000. * df.reaction_time_s
    df['movement_ms'] = df.click_ms - df.departure_ms
    df['confidence'] = df.confidence_0_100.where(df.valid_C)
    assert df.confidence.notna().equals(df.valid_C)
    assert df.confidence.dropna().between(0, 100).all()
    assert df.valid_C.sum() == {'3class': 8350, '4class': 11117}[task]
    return df


def ci(values):
    return np.quantile(values, [.025, .975], axis=0)


def bounds(x):
    lo, hi = ci(x)
    return dict(lower95=lo, upper95=hi)


def record_values(meta, estimate, draws, sem):
    row = meta.copy()
    lo, hi = ci(draws)
    for j, label in enumerate(LABELS):
        row.update({label: estimate[j], label+'_sem': sem[j],
                    label+'_lo95': lo[j], label+'_hi95': hi[j]})
    return row


def analyze_cells(df, task, categories, W, fitted, base, out):
    """Re-pool trial denominators after each whole-person draw. C is person-weighted."""
    people = sorted(df.subject_id.unique())
    targets = {(c['category'], c['noise_percent']): c for c in fitted['cells']}
    cert = {r['noise_percent']: r for r in base['matrices']}
    estimates, draws, by_person = {}, {}, {}
    for lv in LEVELS:
        n_by_category = {}
        p_by_category = {}
        for j, category in enumerate(categories):
            cell = df[(df.level == lv) & (df.class_name == category)]
            cc = pd.crosstab(cell.subject_id, cell.choice_class).reindex(
                index=people, columns=categories, fill_value=0).to_numpy()
            assert cell.vision_sample_index.nunique() == 36
            np.testing.assert_array_equal(cc.sum(0), cert[lv]['human_counts'][j][:-1])
            count = cc.sum(1)
            means = cell.groupby('subject_id')[list(LABELS)].mean().loc[people].to_numpy()
            assert np.isfinite(means).all() and (count > 0).all()
            sem = means.std(0, ddof=1) / np.sqrt(len(people))
            est = np.average(means, axis=0, weights=count)
            est[2] = means[:, 2].mean()
            boot = W @ (means*count[:, None]) / (W @ count)[:, None]
            boot[:, 2] = W @ means[:, 2] / len(people)
            target = targets[category, lv]
            np.testing.assert_allclose(est, SCALE*target['human_accuracy_pp_D_s_C'], atol=1e-7, rtol=0)
            np.testing.assert_allclose(sem, SCALE*target['human_participant_SEM'], atol=1e-7, rtol=0)
            info = dict(task=task, category=category, replacement_pct=lv, n_people=len(people),
                        n_images=cell.vision_sample_index.nunique(), n_trials=len(cell),
                        n_correct=int(cell.correct.sum()), n_confidence=int(cell.valid_C.sum()),
                        n_c1_images=cell.loc[cell.valid_C, 'vision_sample_index'].nunique())
            out['human_cells'].append(record_values(info, est, boot, sem))
            estimates[lv, category], draws[lv, category], by_person[lv, category] = est, boot, means
            # Unconditional response fraction and fraction of errors have different denominators.
            errors = len(cell)-cc[:, j].sum()
            probs = 100*(W @ cc)/(W @ count)[:, None]
            n_by_category[category] = cc
            for col, response in enumerate(categories):
                n = int(cc[:, col].sum())
                pct = 100*n/len(cell)
                p_by_category[category, response] = (pct, probs[:, col])
                out['choices'].append(dict(task=task, replacement_pct=lv, target=category,
                    response=response, n_trials=len(cell), n_response=n, response_pct=pct,
                    error_share_pct=(100*n/errors if errors and col != j else None), **bounds(probs[:, col])))
        for a, b in combinations(categories, 2):
            p, wp = p_by_category[a, b]
            q, wq = p_by_category[b, a]
            out['asymmetry'].append(dict(task=task, replacement_pct=lv, first=a, second=b,
                first_to_second_pct=p, second_to_first_pct=q, difference_pp=p-q, **bounds(wp-wq)))
        # The observed label frequency accounts for the small DT3 imbalance.
        totals = np.stack([n_by_category[c] for c in categories], axis=1)
        for j, name in enumerate(categories):
            response = totals[:, :, j].sum(1)
            target = totals[:, j, :].sum(1)
            total = totals.sum((1, 2))
            out['response_bias'].append(dict(task=task, replacement_pct=lv, category=name,
                chosen_pct=100*response.sum()/total.sum(), presented_pct=100*target.sum()/total.sum(),
                difference_pp=100*(response-target).sum()/total.sum(),
                **bounds(100*(W @ (response-target))/(W @ total))))
        for d in (estimates, draws, by_person):
            d[lv, 'all'] = np.mean([d[lv, c] for c in categories], axis=0)
        out['level_means'].append(record_values(dict(task=task, replacement_pct=lv),
            estimates[lv, 'all'], draws[lv, 'all'], by_person[lv, 'all'].std(0, ddof=1)/np.sqrt(20)))
    for category in [*categories, 'all']:
        for j, label in enumerate(LABELS):
            x = estimates[92, category][j] - estimates[68, category][j]
            delta = draws[92, category][:, j] - draws[68, category][:, j]
            out['endpoint_changes'].append(dict(task=task, category=category, outcome=label,
                value_68=estimates[68, category][j], value_92=estimates[92, category][j],
                change_92_minus_68=x, **bounds(delta)))


def analyze_timing(df, task, W, out):
    people = sorted(df.subject_id.unique())
    ref = pd.read_csv(CATALOG/'02_timing/A08_departure/files/timing_width_summary.csv')
    for lv in ['all', *LEVELS]:
        frame = df if lv == 'all' else df[df.level == lv]
        for outcome in ('all', 'correct', 'error'):
            sub = frame if outcome == 'all' else frame[frame.correct == (outcome == 'correct')]
            grouped = sub.groupby('subject_id')
            quant = grouped.departure_ms.quantile([.1, .3, .5, .7, .9]).unstack()
            width = quant[.9]-quant[.1]
            row = dict(task=task, replacement_pct=lv, outcome=outcome, n_people=len(width),
                       n_trials=len(sub), **{f'p{int(p*100)}_ms': val for p, val in quant.mean().items()},
                       width_ms=width.mean())
            for c in ('departure_ms', 'click_ms', 'movement_ms'):
                row[c] = grouped[c].mean().mean()
            w = W[:, [people.index(v) for v in width.index]]
            denom = w.sum(1)
            row.update(bounds((w @ width.to_numpy())[denom>0]/denom[denom>0]))
            if lv == 'all' and outcome != 'all':
                a = ref[(ref.task == task) & (ref.population == 'human') & (ref.outcome == outcome)]
                np.testing.assert_allclose(width.mean(), a.width_ms.item(), atol=1e-7, rtol=0)
            out['timing'].append(row)
    # Midranks preserve ties. Compute quintiles inside each person, category and level.
    g = df.groupby(['subject_id','class_name','level']).departure_ms
    n = g.transform('size')
    assert n.min() >= 10
    df = df.assign(bin_number=1 + np.floor(5*(g.rank(method='average')-.5)/n).astype(int))
    q = df.groupby(['subject_id','class_name','level','bin_number']).agg(
        accuracy=('accuracy_pct','mean'), time=('departure_ms','mean'), trials=('correct','size'))
    assert len(q) == 20 * df.class_name.nunique() * 5 * 5
    gaps = {}
    for lv in ['all', *LEVELS]:
        z = q if lv == 'all' else q.xs(lv,level='level')
        matrix = []
        for bin_number in range(1, 6):
            temp = z.xs(bin_number,level='bin_number')
            means = temp.groupby('subject_id').mean().loc[people]
            x = means.accuracy.to_numpy()
            matrix.append(x)
            out['accuracy_by_time'].append(dict(task=task, replacement_pct=lv, quintile=bin_number,
                departure_ms=means.time.mean(), accuracy_pct=x.mean(), n_trials=int(temp.trials.sum()),
                n_people=len(x), **bounds(W @ x / len(x))))
        delta = matrix[-1]-matrix[0]
        gaps[lv] = delta
        out['timing_contrast'].append(dict(task=task, replacement_pct=lv,
             slow_minus_fast_pp=delta.mean(), **bounds(W @ delta / len(delta))))
    # This exploratory question arose after seeing the descriptive curves.
    diff = np.round(gaps[92] - gaps[68], 12)  # exclude floating-point noise at zero
    test = ttest_1samp(diff, 0.0)
    out['timing_change'].append(dict(task=task, people=len(diff), gap68_pp=gaps[68].mean(),
         gap92_pp=gaps[92].mean(), change_pp=diff.mean(), **bounds(W @ diff / len(diff)),
         t=test.statistic, df=len(diff)-1, p_raw=test.pvalue,
         positive_changes=int((diff > 0).sum()), min_leave_one_out_pp=((diff.sum()-diff)/19).min(),
         max_leave_one_out_pp=((diff.sum()-diff)/19).max()))


def main(data_dir, out):
    published = reference('01_behavior/A06_r10/files/success-results-20261122.json')
    basic = reference('01_behavior/A05_screening/files/roshan-basic-current-20261122.json')
    tables = {key: [] for key in ('human_cells','level_means','endpoint_changes','choices',
              'asymmetry','response_bias','timing','accuracy_by_time','timing_contrast','timing_change')}
    for k in (3,4):
        task = f'{k}class'
        classes = basic[task]['classes']
        df = load(data_dir, task, classes)
        W = np.random.default_rng(SEED+k).multinomial(20, np.full(20, .05), size=DRAW_COUNT)
        analyze_cells(df, task, classes, W, published[task], basic[task], tables)
        analyze_timing(df, task, W, tables)
    ranked = sorted(tables['timing_change'], key=lambda row: row['p_raw'])
    ranked[0]['p_holm_two'] = min(1., 2*ranked[0]['p_raw'])
    ranked[1]['p_holm_two'] = max(ranked[0]['p_holm_two'], ranked[1]['p_raw'])
    ref = pd.read_csv(CATALOG/'01_behavior/A01_figure3/files/contrasts.csv')
    for row in tables['endpoint_changes']:
        if row['category'] == 'all':
            j = LABELS.index(row['outcome'])
            target = ref[ref.choices == int(row['task'][0])].iloc[j].human_change
            np.testing.assert_allclose(row['change_92_minus_68'], target, atol=1e-7, rtol=0)
    out.mkdir(parents=True, exist_ok=True)
    for key, rows in tables.items():
        pd.DataFrame(rows).to_csv(out/(key+'.csv'), float_format='%.12g', index=False, lineterminator='\n')
    print('Verified 105 targets, 105 SEMs, 10 confusion matrices, 6 endpoint changes and 4 time widths.')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--data-dir', type=Path, required=True)
    cli.add_argument('--out', type=Path, required=True)
    args = cli.parse_args()
    main(args.data_dir,args.out)
