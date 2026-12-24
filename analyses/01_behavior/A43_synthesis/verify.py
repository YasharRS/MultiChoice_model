"""Check the synthesis against published aggregate inputs without human trial records."""
import argparse
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from integrate import HERE, METRICS, TASKS, check, data, main as integrate

FIGS = ['behavior','stages','formation','resolution','intervals']


def audit(src):
    if not __debug__:
        raise RuntimeError('Enable assertions.')
    with tempfile.TemporaryDirectory() as work:
        integrate(Path(work))
        for path in Path(work).glob('*.csv'):
            pd.testing.assert_frame_equal(pd.read_csv(path),pd.read_csv(src/path.name),atol=1e-7,rtol=0)
    def table(key):
        return pd.read_csv(src/(key+'.csv'))
    cells = table('conditions')
    # The seven pointwise examples in the supplement were selected after inspection.
    count = []
    for m in METRICS:
        # Select nonzero intervals directly so endpoints at zero remain inconclusive.
        examples = cells[(cells[m+'_crossed_low'] > 0) | (cells[m+'_crossed_high'] < 0)]
        assert examples[m+'_half_stable'].all() and (examples[m+'_local_same_sign'] == 11).all()
        count.append(len(examples))
    assert count == [1, 3, 3]
    s = table('adjacent_steps')
    b = table('direction_support')
    assert len(s)==108 and len(b)==36
    assert not s.duplicated(['task','category','metric','start_pct']).any()
    assert not b.duplicated(['task','category','metric']).any()
    assert s[s.category=='all'].same_direction.sum()==24
    assert s[s.category!='all'].same_direction.sum()==79 and s.wang_tie.sum()==1
    for (task,category),rows in s.groupby(['task','category']):
        sub = cells[cells.task==task]
        if category!='all':
            sub = sub[sub.category==category]
        agg = sub.groupby('replacement_pct').mean(numeric_only=True)
        group = b[(b.task==task)&(b.category==category)]
        for metric in METRICS:
            r = rows[rows.metric==metric].sort_values('start_pct')
            assert len(r)==4
            check(r.start_pct,[68,74,80,86])
            check(r.end_pct,[74,80,86,92])
            check(np.diff(agg[metric+'_human']),r.human_step)
            check(np.diff(agg[metric+'_wang']),r.wang_step)
            check(r.difference,r.wang_step-r.human_step)
            check((r.human_step*r.wang_step>1e-8),r.same_direction)
            check(abs(r.wang_step)<1e-9,r.wang_tie)
            assert (r.both_expected_pct<=r.same_direction_pct+1e-8).all()
        for row in group.itertuples():
            r = rows if row.metric=='all' else rows[rows.metric==row.metric]
            assert row.steps==len(r) and row.observed_matches==r.same_direction.sum()
            assert row.valid_draws==r.valid_draws.min()
            assert 0<=row.low<=row.median<=row.high<=len(r)
            assert 0<=row.all_expected_pct<=row.all_match_pct<=100
            if row.valid_draws==5000:
                check(row.mean_matches,r.same_direction_pct.sum()/100)
    both = b[(b.category=='all')&(b.metric=='all')].sort_values('task')
    check(both.valid_draws,[5000,4998])
    check(both.all_match_pct*both.valid_draws/100,[920,3030])
    check(both['median'],[11,12])
    e = table('endpoints')
    assert len(e)==6
    check(e.change_gap,e.wang_change-e.human_change)
    keep = e[e.crossed_lo*e.crossed_hi>0]
    assert set(zip(keep.task,keep.metric))=={('3class','departure_ms'),('3class','confidence')}
    assert (e.mae<e.reference).all() and (e.other_categories_mae<e.reference).all()
    assert (e.condition_rho>e.centered_image_rho).all()
    sig = table('signals')
    check(sig.change,sig.mean92-sig.mean68)
    assert (sig.upper95<0).all()
    z = table('decision_account').set_index('task')
    check(z.decisions+z.timeouts,z.paths)
    check(z.rate_fail+z.gap_fail+z.dwell_fail,z.timeouts)
    check(z.wrong*z.three_way_pct/100,z.three_way_errors)
    check(z.wrong*z.split_pct/100,z.split_errors)
    assert z.loc['3class','reader_min_pct']>z.loc['4class','reader_max_pct']
    assert z.loc['3class','delay16_7_three_way_pct']<z.loc['4class','delay16_7_three_way_pct']
    config = data(40,'configuration').set_index('task')
    assert config.loc[TASKS,'formal_task_acceptance'].tolist()==[False,True]
    check(table('distributions').wang_minus_human,table('distributions').wang-table('distributions').human)
    print('Verified 35 conditions, 24 mean steps, 84 category steps, uncertainty and decision records.')


def artwork(src):
    import pymupdf as pdf
    for name in FIGS+['synthesis']:
        with pdf.open(src/(name+'.pdf')) as doc:
            assert len(doc)==(5 if name=='synthesis' else 1)
            for page in doc:
                assert not page.get_images()
                for ref,*_ in page.get_fonts(full=True):
                    font,_,_,raw = doc.extract_font(ref)
                    assert 'Arial' in font and raw
                if name!='synthesis':
                    np.testing.assert_allclose(np.array(page.rect[2:])*25.4/72,[173.8,164],atol=.01)
                    sizes = {round(span['size'],1) for b in page.get_text('dict')['blocks']
                             for line in b['lines'] for span in line['spans']}
                    assert {8,9,10.5}<=sizes and min(sizes)>=7
                    assert '<text' in (src/(name+'.svg')).read_text(encoding='utf-8')
    print('Verified five vector figures, editable SVG text and embedded Arial in all six PDFs.')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=HERE/'files')
    parser.add_argument('--artwork',action='store_true')
    args = parser.parse_args()
    audit(args.source)
    if args.artwork:
        artwork(args.source)
