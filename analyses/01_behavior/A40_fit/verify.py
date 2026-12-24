"""Cross-check A40 public aggregates and optional artwork, without human records."""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CAT = HERE.parents[1]
KEY = ['task','category','replacement_pct']
ENDPOINTS = ['accuracy_pct','departure_ms','confidence']
FIGS = ['profiles','residuals','diagnostics','choices','timing','confidence','images','participants']


def same(x,y):
    np.testing.assert_allclose(x,y,atol=1e-6,rtol=0)


def audit(src):
    def get(name):
        return pd.read_csv(src/(name+'.csv'),dtype={'replacement_pct':str})
    def grid(df):
        f = df.set_index(KEY).sort_index()
        assert len(f)==35 and f.index.is_unique
        return f
    c = grid(get('fit_cells'))
    gap = grid(get('coverage'))
    human = grid(pd.read_csv(HERE.parent/'A36_human/files/human_cells.csv',dtype={'replacement_pct':str}))
    wang = grid(pd.read_csv(CAT/'05_neural/A39_wang/files/wang_cells.csv',dtype={'replacement_pct':str}))
    for frame in [gap,human,wang]:
        assert frame.index.equals(c.index)
    same(c.human_trials,human.n_trials)
    same(c.human_confidence,human.n_confidence)
    same(c.wang_confidence/c.C1_paths*100,c.C1_coverage_pct)
    same(c.paths,c.timeouts+c.decisions)
    same(c.timeouts,wang.timeout)
    same(c.decisions,wang.resolved)
    same(c.accuracy_pct_wang,100*wang.correct/wang.paths)
    same(gap.resolved_accuracy_pct,100*wang.correct/wang.resolved)
    same(gap.all_gap_pp-gap.resolved_gap_pp,gap.difference_due_to_denominator_pp)
    same(gap.all_gap_pp,c.accuracy_pct_gap)
    same(gap.departure_gap_ms,c.departure_ms_gap)
    same(gap.timeout_pct,100*c.timeouts/c.paths)
    same([c.paths.sum(),c.human_trials.sum(),c.wang_confidence.sum(),c.human_confidence.sum()],
         [12600,25109,9451,19467])
    tab = get('choice_shares')
    tot = tab.groupby(KEY).sum(numeric_only=True)
    same(tot.human_pct,100)
    same(tot.wang_pct,100)
    same(tot.human_count,c.human_trials)
    same(tot.wang_count,c.paths)
    same(tab.gap_pp,tab.wang_pct-tab.human_pct)
    same(tab.assign(tv=abs(tab.gap_pp)/2).groupby(KEY).tv.sum(),gap.choice_tv_pp)
    assert (gap.choice_tv_pp+1e-7>=abs(gap.all_gap_pp)).all()
    s = get('fit_summary')
    raw = get('cell_intervals')
    assert len(s)==6 and len(raw)==105
    for metric in ENDPOINTS:
        sample = grid(raw[raw.metric==metric])
        same(c[metric+'_human'],human[metric])
        same(sample.human,c[metric+'_human'])
        same(sample.wang,c[metric+'_wang'])
        same(sample.wang-sample.human,c[metric+'_gap'])
        same(sample.gap,c[metric+'_gap'])
        same(sample.abs_error,abs(sample.gap))
    assert ((raw.holm_p<.05)&(raw.metric!='confidence')).sum()==3
    assert (raw.sim_lower95<=raw.gap).all() and (raw.gap<=raw.sim_upper95).all()
    changes = get('changes')
    profiles = get('profiles')
    old = pd.read_csv(HERE.parent/'A01_figure3/files/contrasts.csv')
    residual = get('residual_components')
    for z in s.itertuples():
        task,metric = z.task,z.metric
        def subset(df):
            return df[(df.task==task)&(df.metric==metric)]
        q = subset(raw)
        assert len(q)==z.cells
        same(q.gap.mean(),z.bias)
        same(abs(q.gap).mean(),z.mae)
        same(np.mean(q.gap**2),z.rmse**2)
        same(z.mae/z.margin,z.mae_margin_ratio)
        same(subset(residual).squared_error_pct.sum(),100)
        same((subset(residual).rms**2).sum(),z.rmse**2)
        f = subset(profiles)
        same(q.groupby('replacement_pct').gap.mean(),f.gap)
        same(f.mae_categories-abs(f.gap),f.cancellation)
        b = subset(get('benchmarks'))
        same(b[b.predictor=='wang'].mae,z.mae)
        a = subset(changes).query('category=="all"').iloc[0]
        same(f.gap.iloc[-1]-f.gap.iloc[0],a.gap_change)
        v = old[old.choices==int(task[0])].iloc[ENDPOINTS.index(metric)]
        same([a.gap_change,a.lower95,a.upper95,z.mae],
             [v.change_wang_minus_human,v.lower95,v.upper95,v.table2_equal_cell_MAE])
    cfg = get('configuration').set_index('task')
    repeat = get('sensitivity')
    assert len(repeat)==20
    assert cfg.formal_task_acceptance.tolist()==[False,True]
    for name in ('3class','4class'):
        task = c.loc[name]
        units = repeat[repeat.task==name]
        same([units.decisions.sum(),units.C1_defined.sum()],[task.decisions.sum(),task.wang_confidence.sum()])
        same(100*units.C1_defined/units.C1_paths,units.coverage_pct)
        same((units.coverage_pct<95).sum(),int(name=='3class'))
        for x in get('coverage_summary').query('task==@name').itertuples():
            g = gap.loc[name]
            if x.replacement_pct!='all':
                g = g.xs(x.replacement_pct,level='replacement_pct')
            same([x.choice_tv_pp,x.resolved_gap_pp,x.all_gap_pp],
                 [g.choice_tv_pp.mean(),g.resolved_gap_pp.mean(),g.all_gap_pp.mean()])
    im = get('images_ranks')
    ims = get('images_sensitivity').query('screen=="primary"').set_index(['task','endpoint'])
    for row in im.itertuples():
        x = get('images_cells').query('task==@row.task and endpoint==@row.endpoint')
        same(x.matched_images.sum(),row.matched_images)
        same(ims.loc[(row.task,row.endpoint),row.analysis+'_spearman'],row.spearman)
    bri = get('images_choices')
    obs = grid(bri[bri.category!='all'])
    same(obs.trials,c.human_trials)
    same(obs.wang_omission_pct,gap.timeout_pct)
    assert (obs.human_others_brier<obs.wang_brier).all()
    for task in ['3class','4class']:
        same(obs.loc[task].wang_brier.mean(),get('images_choice_intervals').query(
            'task==@task and measure=="wang_brier"').estimate.item())
    dist = get('distributions_cells')
    same(grid(dist[dist.population=='human']).defined,c.human_confidence)
    same(grid(dist[dist.population=='wang']).defined,c.wang_confidence)
    tm = get('distributions_timing')
    same(tm.p90_ms-tm.p10_ms,tm.width_ms)
    conf = get('distributions_confidence')
    same(conf.correct_mean-conf.error_mean,conf.gap_points)
    dif = get('distributions_differences')
    dif = dif[dif.valid_draws>0]
    same(dif.wang-dif.human,dif.wang_minus_human)
    same(get('distributions_auc')['mean'].between(0,1).all(),True)
    pairs = get('distributions_gaps')
    assert (pairs.paired_cells<=pairs.total_cells).all()
    quint = get('distributions_quintiles')
    assert (quint.defined_cells<=quint.total_cells).all()
    for name in ['participants_profiles','participants_cells']:
        x = get(name)
        same(x.wang_mae-x.lopo_mae,x.difference)
        same(x.wang_lower_count+x.lopo_lower_count+x.tied_count,20)
    x = get('participants_images')
    same(x.wang_rho-x.lopo_rho,x.difference)
    same(x.wang_higher_count+x.lopo_higher_count+x.tied_count,20)
    print('Verified the 35-condition grid, fit, margins, choices, timing, confidence, images and observers.')


def artwork(src):
    import pymupdf as pdf
    for name in FIGS+['fit']:
        with pdf.open(src/(name+'.pdf')) as doc:
            assert len(doc)==(8 if name=='fit' else 1)
            for page in doc:
                assert not page.get_images()
                for ref,*_ in page.get_fonts(full=True):
                    font,_,_,raw = doc.extract_font(ref)
                    assert 'Arial' in font and raw
                if name!='fit':
                    np.testing.assert_allclose(np.array(page.rect[2:])*25.4/72,[173.8,164],atol=.01)
                    sizes = {round(span['size'],1) for b in page.get_text('dict')['blocks']
                             for line in b['lines'] for span in line['spans']}
                    assert {8,9,10.5}<=sizes and min(sizes)>=7
                    assert '<text' in (src/(name+'.svg')).read_text(encoding='utf-8')
    print('Verified eight vector figures, editable SVG text and embedded Arial in all nine PDFs.')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=HERE/'files')
    parser.add_argument('--artwork',action='store_true')
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('Enable assertions for public checks.')
    audit(args.source)
    if args.artwork:
        artwork(args.source)
