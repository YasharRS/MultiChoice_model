"""Distributional fit of frozen R10 departure times and confidence.

No individual reports or simulation paths are exported. Run with assertions on.
"""
from collections import defaultdict
from pathlib import Path
import argparse
import json
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RELEASE = ROOT.parent/'publication/r10'
HUMAN = HERE.parent/'A36_human'
sys.path.insert(0, str(HUMAN))
from confidence import load_task, auroc2
from behavior import load as human_departures

LEVELS = [68, 74, 80, 86, 92]
KEYS = ['person', 'category', 'level']
DRAWS = 10_000


def load_frames(folder, task):
    ref = json.loads((HERE.parent/'A06_r10/files/success-results-20261122.json').read_text(
        encoding='utf-8-sig'))['tasks'][task]
    people = load_task(folder, int(task[0]))
    times = human_departures(folder, task, ref['classes'])
    np.testing.assert_array_equal(people.category, times.class_name)
    np.testing.assert_array_equal(people.level, times.level)
    np.testing.assert_array_equal(people.person, times.subject_id.astype(str))
    people['person'] = pd.factorize(people.person, sort=True)[0]
    people['time'] = times.departure_ms.to_numpy()
    with np.load(RELEASE/task/'expected.npz') as z, np.load(
            RELEASE/'reference/aggregate_reference.npz') as ref_np:
        idx = z['image_indices_0']
        rep = z['repeat' if task=='3class' else 'repeat_ids']
        classes = ref_np[task+'__classes']
        labels = ref_np[task+'__labels'][idx]
        np.testing.assert_array_equal(classes, ref['classes'])
        time = z['neural_latency_ms'] + 1000*ref['DT_offset_s']
        np.testing.assert_allclose(time, z['crossing_time_ms']-ref['latency_origin_ms']+
                                   1000*ref['DT_offset_s'], rtol=0, atol=1e-8)
        valid = z['choice'] >= 0
        mask = ref_np[task+'__confidence_C1_mask'][idx]
        score = z['confidence_fixed50']
        np.testing.assert_array_equal(np.isfinite(time), valid)
        np.testing.assert_array_equal(mask & np.isfinite(score), z['confidence_valid_C1'])
        assert not np.any(np.isfinite(score) & ~valid)
        assert valid.sum()==ref['response_paths'] and mask.sum()==ref['C1_paths']
        for r in range(10):
            np.testing.assert_array_equal(np.sort(idx[rep==r]), np.arange(len(labels)//10))
        wang = pd.DataFrame(dict(person=rep, category=classes[labels], time=time, score=score,
                                 level=ref_np[task+'__noise'][idx], correct=z['choice']==labels, c1=mask))
    return {'human': people, 'wang': wang}


def interval(x):
    valid = x[np.isfinite(x)]
    if not len(valid):
        return dict(lower95=np.nan, upper95=np.nan)
    a,b = np.quantile(valid, [.025,.975])
    return dict(lower95=a, upper95=b)


def estimate(values, weights):
    """Whole-unit bootstrap. The same draws are reused for all summaries in a task."""
    x = values.reindex(range(weights.shape[1])).to_numpy(dtype=float)
    ok = np.isfinite(x)
    den = weights[:,ok].sum(1)
    boot = np.divide(weights[:,ok]@x[ok], den, out=np.full(DRAWS,np.nan), where=den>0)
    row = dict(units=ok.sum(), sem=x[ok].std(ddof=1)/np.sqrt(ok.sum()) if ok.sum()>1 else np.nan,
               valid_draws=np.isfinite(boot).sum(), **interval(boot))
    return row,boot


def select(df,level):
    return df if level=='all' else df[df.level==level]


def time_bins(df):
    """Run intact midranks and an expected allocation under random tie order."""
    rows = []
    for (person, cat, lv), group in df.groupby(KEYS):
        n = len(group)
        assert n>=23
        ordered = group.sort_values('time')
        time = ordered.time.to_numpy()
        score = 100*ordered.correct.to_numpy()
        rank = ordered.time.rank(method='average').to_numpy()
        valid = np.floor(5*(rank-.5)/n).astype(int)
        # Every rank occupied by a tie has its tie block's mean correctness in expectation.
        expected = ordered.groupby('time').correct.transform('mean').to_numpy()*100
        assert np.isclose(expected.sum(),score.sum())
        slots = np.floor(5*(np.arange(n)+.5)/n).astype(int)
        for method,bins,accuracy in [('midrank',valid,score),('expected_ties',slots,expected)]:
            for q in range(5):
                use = bins==q
                if use.any():
                    rows.append(dict(person=person,category=cat,level=lv,method=method,
                                     quintile=q+1,accuracy_pct=accuracy[use].mean(),
                                     departure_ms=time[use].mean(),paths=use.sum()))
    return pd.DataFrame(rows)


def analyze(frame, task, pop, weights, tables):
    meta = dict(task=task,population=pop)
    resolved = frame[frame.time.notna()]
    raw = frame[frame.score.notna()]
    primary = raw[raw.c1]
    matrix = time_bins(resolved)
    contrasts = {}

    def summarize(key,values):
        stats, draws = estimate(values,weights)
        contrasts[key] = (values.mean(),draws)
        return stats

    for lv in ['all',*LEVELS]:
        cohort = select(resolved,lv)
        block = dict(**meta,replacement_pct=lv)
        for outcome in ['all','correct','error']:
            use = cohort if outcome=='all' else cohort[cohort.correct==(outcome=='correct')]
            q = use.groupby('person').time.quantile([.1,.3,.5,.7,.9]).unstack()
            width = q[.9]-q[.1]
            row = {f'p{round(k*100)}_ms':v for k,v in q.mean().items()}
            tables['timing'].append(dict(**block,outcome=outcome,paths=len(use),**row,
                width_ms=width.mean(),**summarize((f'width_{outcome}_ms',lv),width)))
        bins = select(matrix,lv)
        for method in ['midrank','expected_ties']:
            z = bins[bins.method==method]
            count = cohort.groupby(KEYS).ngroups
            assert z.paths.sum()==len(cohort)
            for b in range(1,6):
                keep = z[z.quintile==b]
                per_unit = keep.groupby('person')[['accuracy_pct','departure_ms']].mean()
                stats,_ = estimate(per_unit.accuracy_pct,weights)
                tables['quintiles'].append(dict(**block,method=method,quintile=b,paths=keep.paths.sum(),
                    defined_cells=len(keep),total_cells=count,accuracy_pct=per_unit.accuracy_pct.mean(),
                    departure_ms=per_unit.departure_ms.mean(),**stats))
            wide = z.pivot(index=KEYS,columns='quintile',values='accuracy_pct').reindex(columns=[1,5])
            delta = (wide[5]-wide[1]).dropna()
            paired = delta.groupby(level='person').mean()
            if method=='expected_ties':
                assert len(delta)==count
            tables['gaps'].append(dict(**block,method=method,paired_cells=len(delta),total_cells=count,
                slow_minus_fast_pp=paired.mean(),**summarize(('slow_fast_'+method+'_pp',lv),paired)))
        for screen,subset in [('C1',primary),('before_C1',raw)]:
            sub = select(subset,lv)
            by_unit = sub.groupby(['person','correct']).score.mean().unstack().dropna()
            gap = by_unit[True]-by_unit[False]
            eligible = sub[sub.person.isin(by_unit.index)]
            tables['confidence'].append(dict(**block,screen=screen,
                paths=len(sub),paired_correct=eligible.correct.sum(),paired_error=(~eligible.correct).sum(),
                correct_mean=by_unit[True].mean(),error_mean=by_unit[False].mean(),
                gap_points=gap.mean(),**summarize(('confidence_gap_'+screen,lv),gap)))

    columns = ['score','correct']
    conditional = primary.groupby(KEYS)[columns].apply(auroc2)
    secondary = raw.groupby(KEYS)[columns].apply(auroc2)
    for name,values in [('overall',primary.groupby('person')[columns].apply(auroc2)),
                        ('within_condition',conditional.groupby(level='person').mean()),
                        ('before_C1',raw.groupby('person')[columns].apply(auroc2)),
                        ('within_before_C1',secondary.groupby(level='person').mean())]:
        tables['auc'].append(dict(**meta,analysis=name,mean=values.mean(),
            **summarize(('AUROC2_'+name,'all'),values)))

    for (cat,lv),group in frame.groupby(['category','level']):
        kept = group[group.c1 & group.score.notna()]
        cols = (slice(None),cat,lv)
        auc = conditional.loc[cols]
        unmasked = secondary.loc[cols]
        cells = matrix[(matrix.category==cat)&(matrix.level==lv)&(matrix.method=='midrank')]
        endpoints = cells.pivot(index='person',columns='quintile',values='accuracy_pct').reindex(columns=[1,5])
        delta = (endpoints[5]-endpoints[1]).dropna()
        tables['cells'].append(dict(**meta,category=cat,replacement_pct=lv,paths=len(group),
            decisions=group.time.notna().sum(),units=weights.shape[1],paired_timing_units=len(delta),
            slow_minus_fast_pp=delta.mean(),screened=group.c1.sum(),before_C1_defined=group.score.notna().sum(),
            defined=len(kept),correct_defined=kept.correct.sum(),errors_defined=(~kept.correct).sum(),
            eligible_units=auc.count(),auc=auc.mean(),before_C1_units=unmasked.count(),
            before_C1_auc=unmasked.mean()))

    # Two endpoint contrasts use paired draws, with all cells kept together.
    for method in ['midrank','expected_ties']:
        name = 'slow_fast_'+method+'_pp'
        lo,hi = [contrasts[name,lv] for lv in (68,92)]
        contrasts[name,'92_minus_68'] = (hi[0]-lo[0],hi[1]-lo[1])
    return contrasts

def verify(t):
    def same(a,b):
        np.testing.assert_allclose(a,b,rtol=0,atol=1e-7)
    def ref(name):
        return pd.read_csv(HUMAN/'files'/(name+'.csv'))
    def human(key):
        return t[key].query('population=="human"')

    widths = pd.read_csv(ROOT/'02_timing/A08_departure/files/timing_width_summary.csv')
    auc = pd.read_csv(ROOT/'03_confidence/A09_auroc/files/confidence_AUROC2_summary.csv')
    for df in [widths,auc]:
        df['population'] = df.population.replace({'model':'wang'})
    auc['analysis'] = auc.analysis.replace({'AUROC2_overall':'overall',
        'AUROC2_condition_balanced':'within_condition','AUROC2_before_C1':'before_C1'})
    def match(df,reference,keys,fields):
        left = df.astype({k:str for k in keys}).set_index(keys)
        right = reference.astype({k:str for k in keys}).set_index(keys)
        assert left.index.is_unique and right.index.is_unique
        same(left.loc[right.index,fields],right[fields])
    keys = ['task','population','outcome']
    match(t['timing'].query('replacement_pct=="all"'),widths,keys,['width_ms'])
    match(t['auc'],auc,['task','population','analysis'],['mean'])
    keys = ['task','replacement_pct']
    match(human('timing'),ref('timing'),keys+['outcome'],
          ['p10_ms','p30_ms','p50_ms','p70_ms','p90_ms','width_ms'])
    match(human('gaps').query('method=="midrank"'),ref('timing_contrast'),keys,['slow_minus_fast_pp'])
    match(human('quintiles').query('method=="midrank"'),ref('accuracy_by_time'),
          keys+['quintile'],['accuracy_pct','departure_ms'])
    match(human('confidence').query('screen=="C1"'),ref('confidence_gap'),keys,['gap_points'])
    match(human('cells'),ref('cell_support').rename(columns={'n_people_both':'eligible_units',
          'n_c1':'defined'}),keys+['category'],['eligible_units','defined'])
    model = t['cells'].query('population=="wang"')
    g = pd.read_csv(ROOT/'05_neural/A39_wang/files/wang_cells.csv')
    match(model,g.rename(columns={'resolved':'decisions'}),keys+['category'],['decisions','paths'])
    s = t['gaps'].query('task=="3class" and population=="wang" and method=="midrank"')
    assert s[s.replacement_pct=='all'].paired_cells.item()==9
    assert s[s.replacement_pct.isin([68,74,80,86])].slow_minus_fast_pp.isna().all()
    assert t['gaps'].query('method=="expected_ties"').slow_minus_fast_pp.notna().all()
    available = model[model.paired_timing_units>0]
    sparse = available[available.task=='3class']
    assert len(sparse)==1 and sparse.category.item()=='horse' and sparse.replacement_pct.item()==92
    complete = t['gaps'].query('task=="4class" or population=="human" or method=="expected_ties"')
    assert complete.total_cells.eq(complete.paired_cells).all()


def main(data_dir,out):
    if not __debug__:
        raise RuntimeError('Assertions must be enabled.')
    tables = defaultdict(list)
    for k in [3,4]:
        task = str(k)+'class'
        rng = np.random.default_rng(40061+k)
        results = {}
        for pop,frame in load_frames(data_dir,task).items():
            n = 20 if pop=='human' else 10
            weights = rng.multinomial(n,np.full(n,1/n),size=DRAWS)
            results[pop] = analyze(frame,task,pop,weights,tables)
        for key,(h,hd) in results['human'].items():
            w,wd = results['wang'][key]
            # Three-choice Wang midranks only supply pairs on horse at 92%.
            # Retain their sparse descriptive value but skip the task contrast.
            shared = k!=3 or key[0]!='slow_fast_midrank_pp'
            delta = wd-hd if shared else np.full(DRAWS,np.nan)
            tables['differences'].append(dict(task=task,metric=key[0],replacement_pct=key[1],
                human=h,wang=w,wang_minus_human=w-h if shared else np.nan,
                valid_draws=np.isfinite(delta).sum(),**interval(delta)))
    data = {k:pd.DataFrame(v) for k,v in tables.items()}
    verify(data)
    out.mkdir(parents=True,exist_ok=True)
    for key,df in data.items():
        df.to_csv(out/('distributions_'+key+'.csv'),index=False,float_format='%.12g',lineterminator='\n')
    print('Verified A08 widths, A09 AUROC2, A36 timing and confidence, and A39 decision counts.')


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--data-dir',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    args = cli.parse_args()
    main(args.data_dir,args.out)
