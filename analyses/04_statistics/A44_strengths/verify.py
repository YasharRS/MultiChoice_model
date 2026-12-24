"""Offline checks using only aggregate outputs and the existing repository."""
import argparse
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
from scipy.stats import t, f

from primary import HERE, A17, DRAWS, METRICS, NAMES, LEVELS, fit
from classical import holm

FIGS = ['primary_effects','choice_patterns','condition_grid','competition',
        'comparators','prediction']


def audit(src):
    if not __debug__:
        raise RuntimeError('Enable Python assertions.')
    def read(name):
        return pd.read_csv(src / (name+'.csv'))
    ref = pd.read_csv(A17/'comparison.csv')
    cells = read('cells')
    assert len(cells)==35 and not cells.duplicated(['task','category','replacement_pct']).any()
    assert cells.human_resolved.sum() == 25109
    fit.same(cells.accumulator_brier - cells.wang_brier,cells.advantage)
    d = read('primary')
    assert len(d)==6 and (d.draws==DRAWS).all() and (d.valid_draws==DRAWS).all()
    fit.same(d.accumulator_error-d.wang_error,d.advantage)
    assert (d.bonf_low<=d.low95).all() and (d.bonf_high>=d.high95).all()
    assert (d.low95<d.high95).all()
    assert (d.direction == np.where(d.bonf_low>0,'Wang',
                                np.where(d.bonf_high<0,'Accumulator','Uncertain'))).all()
    winners = d[d.direction=='Wang']
    assert set(zip(winners.task,winners.metric))=={('3class','brier'),('4class','width_ms')}
    for frame in [read('brier_checks'),read('timing_checks')]:
        human = frame.human if 'human' in frame else 0
        fit.same(abs(frame.accumulator-human)-abs(frame.wang-human),frame.advantage)
    detail = read('choice_detail')
    fit.same(detail.advantage,detail.concentration_term+detail.agreement_term)
    for model in ['wang','accumulator']:
        fit.same(1+detail[model+'_concentration']-2*detail[model+'_mass_on_human'],detail[model+'_brier'])
    paired, inter, post = read('paired'),read('interaction'),read('posthoc')
    assert (len(paired),len(inter),len(post))==(2,2,10)
    for frame in [paired,post]:
        fit.same(frame.accumulator-frame.wang,frame.advantage)
        fit.same(frame.advantage/frame.sd_difference,frame.dz)
        fit.same(frame.dz*np.sqrt(frame.n),frame.t)
        np.testing.assert_allclose(2*t.sf(abs(frame.t),frame.df),frame.p_raw,rtol=1e-7)
    fit.same(inter.partial_eta2,inter.F/(inter.F+19))
    fit.same(inter.gg_df1,inter.df1*inter.epsilon_GG)
    fit.same(inter.gg_df2,inter.df2*inter.epsilon_GG)
    np.testing.assert_allclose(f.sf(inter.F,inter.gg_df1,inter.gg_df2),inter.p_GG,rtol=1e-7)
    np.testing.assert_allclose(holm(np.r_[paired.p_raw,inter.p_GG]),
                               np.r_[paired.p_holm4,inter.p_holm4],rtol=1e-7)
    np.testing.assert_allclose(holm(post.p_raw),post.p_holm10,rtol=1e-7)
    assert (paired.wang_lower==20).all() and (post.passes_both==(post.p_holm10<.05)).all()
    assert (post.interaction_pass==post.task.map(inter.set_index('task').reject_holm4)).all()
    for k in (3,4):
        task = str(k)+'class'
        old = ref[ref.k==k].set_index('model').loc[NAMES]
        cond = cells[cells.task==task]
        result = d[d.task==task].set_index('metric').loc[METRICS]
        fit.same(result[['human','wang','accumulator']].values,
                 old[['image_Brier','D_hard_minus_easy_ms','correct_width_ms']].values.T)
        for name in ['wang','accumulator']:
            fit.same(cond[name+'_resolved']+cond[name+'_timeouts'],360)
            fit.same(cond[name+'_brier'].mean(),result.loc['brier',name])
        for name in ['human','wang','accumulator']:
            m = cond.groupby('replacement_pct')[name+'_time_ms'].mean()
            fit.same(m.loc[92]-m.loc[68],result.loc['slowing_ms',name])
        pc = post[post.task==task]
        fit.same(pc.advantage.mean(),paired[paired.task==task].advantage.iloc[0])
        assert set(pc[pc.passes_both].replacement_pct)==(set(LEVELS) if k==3 else {86,92})
        records = detail[detail.task==task].set_index('subset')
        fit.same(records.loc['all'].advantage,result.loc['brier','advantage'])
        fit.same(records.loc[LEVELS.astype(str)].advantage,cond.groupby('replacement_pct').advantage.mean())
    print('Verified A17 reproduction, all 35 cells, six primary intervals, both pairs of tests and ten follow-ups.')
    neural = read('neural')
    trace = read('neural_trace')
    assert len(neural)==4 and len(trace)==144
    for row in neural.itertuples():
        m = trace[(trace.task==row.task)&(trace.contrast==row.contrast)].sort_values('time_ms')
        fit.same(m.time_ms,np.arange(36)+66.7)
        fit.same(m.change_pp,m.concordance_pct-row.start_pct)
        fit.same(m.iloc[-1].concordance_pct,row.end_pct)
        fit.same(100*(row.end_positive+.5*row.end_tied)/row.pairs,row.end_pct)
    for file,flags in [('behavior.py',['--check','--out']),('predict.py',['--verify'])]:
        subprocess.run([sys.executable,'-B',str(HERE/file),*flags,str(src)],check=True)


def artwork(src):
    import pymupdf as pdf
    for name in FIGS+['strengths']:
        with pdf.open(src/(name+'.pdf')) as doc:
            assert len(doc)==(6 if name=='strengths' else 1)
            for page in doc:
                assert not page.get_images() and page.get_fonts(full=True)
                for ref,*_ in page.get_fonts(full=True):
                    font,_,_,raw = doc.extract_font(ref)
                    assert 'Arial' in font and raw
                if name!='strengths':
                    np.testing.assert_allclose(np.array(page.rect[2:])*25.4/72,[173.8,164],atol=.01)
                    sizes = {round(span['size'],1) for block in page.get_text('dict')['blocks']
                             for line in block['lines'] for span in line['spans']}
                    assert {8,9,10.5}<=sizes and min(sizes)>=7
                    text = (src/(name+'.svg')).read_text(encoding='utf-8')
                    assert '<text' in text and '<image' not in text
    print('Verified six native-size figures, editable SVG text and embedded Arial in all seven PDFs.')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=HERE/'files')
    parser.add_argument('--artwork',action='store_true')
    args = parser.parse_args()
    audit(args.source)
    if args.artwork:
        artwork(args.source)
