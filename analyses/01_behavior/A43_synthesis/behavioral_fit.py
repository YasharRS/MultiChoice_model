"""Compile the two paper tables from existing aggregate records. Python 3.10+."""
import argparse
import csv
import io
from collections import defaultdict
from math import isclose
from pathlib import Path
from statistics import fmean

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
F = ROOT / '01_behavior/A40_fit/files'
H = ROOT / '01_behavior/A36_human/files'
A = ROOT / '04_statistics/A44_strengths/files'
KEYS = ('task', 'category', 'replacement_pct')


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as src:
        return list(csv.DictReader(src))


def key(row):
    return tuple(row[k] for k in KEYS)


def indexed(path):
    data = rows(path)
    result = {key(r): r for r in data}
    if len(data) != len(result) or len(data) != 35:
        raise ValueError(f'Duplicate or missing condition in {path.name}')
    return result


def require(condition, diagnostic):
    if not condition:
        raise ValueError(str(diagnostic))


def close(x, y, label):
    require(isclose(float(x), float(y), abs_tol=1e-7), (label, x, y))


def conditions():
    fit = indexed(F / 'fit_cells.csv')
    coverage = indexed(F / 'coverage.csv')
    evidence = indexed(HERE / 'files/conditions.csv')
    comparator = indexed(A / 'cells.csv')
    choices = defaultdict(list)
    for r in rows(F / 'choice_shares.csv'):
        choices[key(r)].append(r)
    require(fit.keys() == evidence.keys() == coverage.keys() == comparator.keys()
            == choices.keys(), 'Inconsistent condition keys')
    welch = {}
    for r in rows(F / 'cell_intervals.csv'):
        if r['metric'] in ('accuracy_pct','departure_ms'):
            idx = key(r), r['metric']
            require(idx not in welch, idx)
            welch[idx] = r
    for task, count in [('3class',30),('4class',40)]:
        group = sorted((r for (k,m),r in welch.items() if k[0] == task),
                       key=lambda r: float(r['welch_p']))
        require(len(group)==count, task)
        last = 0
        for i,r in enumerate(group):
            last = min(1., max(last, float(r['welch_p'])*(count-i)))
            close(last, r['holm_p'], (task,i))
    out = []
    for k, r in fit.items():
        cov, ev, other = coverage[k], evidence[k], comparator[k]
        for field in r.keys() & ev.keys() - set(KEYS):
            close(r[field], ev[field], (k, field))
        close(r['timeouts'], other['wang_timeouts'], k)
        close(r['human_trials'], other['human_resolved'], k)
        close(r['decisions'], other['wang_resolved'], k)
        close(r['paths'], int(r['timeouts']) + int(r['decisions']), k)
        options = choices[k]
        names = {c for task, c, level in fit if task == k[0]}
        require(len(options) == len(names)+1 and
                {z['response'] for z in options} == names | {'unresolved'}, k)
        for src, field in [('human','human_trials'), ('wang','paths')]:
            close(sum(int(z[src+'_count']) for z in options), r[field], k)
            for z in options:
                close(100*int(z[src+'_count'])/int(r[field]), z[src+'_pct'], k)
                if z['response'] == k[1]:
                    close(z[src+'_pct'], r['accuracy_pct_'+src], k)
        tv = sum(abs(float(z['wang_pct'])-float(z['human_pct'])) for z in options)/2
        close(tv, cov['choice_tv_pp'], k)
        record = dict(r)
        for m in ('accuracy_pct','departure_ms','confidence'):
            for s in ('crossed_low','crossed_high'):
                record[m+'_'+s] = ev[m+'_'+s]
        for field in ('timeout_pct','resolved_gap_pp','choice_tv_pp',
                      'excess_tv_above_accuracy_gap_pp'):
            record[field] = cov[field]
        for field in ('lower95','upper95'):
            record['tv_fixed_'+field] = cov[field]
        for m in ('accuracy_pct','departure_ms'):
            for field in ('unit_mean_gap','welch_p','holm_p'):
                record[m+'_'+field] = welch[k,m][field]
        for field in ('wang_brier','accumulator_brier','accumulator_timeouts'):
            record[field] = other[field]
        record['accumulator_minus_wang_brier'] = other['advantage']
        close(float(other['accumulator_brier']) - float(other['wang_brier']),
              other['advantage'], k)
        out.append(record)
    for row in rows(F / 'coverage_summary.csv'):
        sub = [r for r in out if r['task'] == row['task'] and
               row['replacement_pct'] in ('all',r['replacement_pct'])]
        for field in ('choice_tv_pp','excess_tv_above_accuracy_gap_pp'):
            close(fmean(float(r[field]) for r in sub), row[field], field)
    for row in rows(F / 'fit_summary.csv'):
        sub = [r for r in out if r['task'] == row['task']]
        close(len(sub), row['cells'], 'condition count')
        close(fmean(abs(float(r[row['metric']+'_gap'])) for r in sub), row['mae'], 'MAE')
    return out


def tests():
    output = []
    def add(r, outcome, term, statistic, df1, df2, p, adjustment, adjusted,
            effect, size, estimate='', unit=''):
        output.append(dict(task=r['task'], n=r['n'], outcome=outcome, contrast=term,
                           estimate=estimate, unit=unit, test=statistic, value=r[statistic],
                           df1=df1, df2=df2, p_base=p, adjustment=adjustment,
                           p_adjusted=adjusted, effect=effect, effect_size=size))
    for r in rows(H / 'anova.csv'):
        add(r, {'D':'departure_ms','C':'confidence','accuracy':'accuracy'}[r['endpoint']],
            r['effect'].replace('noise','replacement'), 'F', r['corrected_df1'],
            r['corrected_df2'], r['p_GG'], 'GG only', '', 'partial_eta2',r['partial_eta_squared'])
    for r in rows(H / 'paired.csv'):
        add(r, 'human', r['contrast'].replace('minus68','minus 68'), 't', r['df'], '',
            r['p_raw'], 'Holm 8', r['p_Holm'], 'dz', r['Cohen_dz'], r['difference'],r['unit'])
    for r in rows(A / 'paired.csv'):
        add(r, 'brier', 'accumulator minus Wang', 't', r['df'], '', r['p_raw'],
            'Holm 4', r['p_holm4'], 'dz', r['dz'], r['advantage'], 'Brier')
    for r in rows(A / 'interaction.csv'):
        add(r, 'brier', 'model by replacement', 'F', r['gg_df1'],r['gg_df2'],
            r['p_GG'], 'Holm 4', r['p_holm4'], 'partial_eta2', r['partial_eta2'])
    for r in rows(A / 'posthoc.csv'):
        add(r, 'brier', 'accumulator minus Wang at '+r['replacement_pct']+'%', 't',
            r['df'], '', r['p_raw'], 'Holm 10', r['p_holm10'], 'dz', r['dz'],
            r['advantage'], 'Brier')
    require(len(output) == 40 and all(int(r['n'])==20 for r in output), 'test count')
    for count in (4,8,10):
        family = sorted((r for r in output if r['adjustment']=='Holm '+str(count)),
                        key=lambda r: float(r['p_base']))
        require(len(family) == count, 'Holm family')
        prev = 0
        for i, r in enumerate(family):
            prev = min(1.,max(prev,(count-i)*float(r['p_base'])))
            require(isclose(prev,float(r['p_adjusted']),rel_tol=1e-7,abs_tol=1e-15),r)
    return output


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--write',action='store_true',help='Write reviewed tables instead of verifying')
    args = ap.parse_args()
    for name, data in [('fit_conditions',conditions()), ('fit_tests',tests())]:
        dest = HERE / 'files' / (name+'.csv')
        buf = io.StringIO()
        w = csv.DictWriter(buf,fieldnames=data[0],lineterminator='\n')
        w.writeheader()
        w.writerows(data)
        if args.write:
            dest.write_text(buf.getvalue(),encoding='utf-8',newline='')
        require(dest.read_text(encoding='utf-8') == buf.getvalue(),dest.name)
        print(f'{dest.name} verified ({len(data)} rows)')


if __name__ == '__main__':
    main()
