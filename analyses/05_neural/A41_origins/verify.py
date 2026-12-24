"""Verify the A41 package offline using only public aggregates and artwork."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
KEY = ['task','category','replacement_pct']
ROUTES = ['all_match','from_input','from_pool','native_only']
FIGS = ['routes','histories','alternatives','conditions','balance','distribution','timing','confidence']


def same(a,b):
    np.testing.assert_allclose(a,b,atol=1e-7,rtol=0)


def read(file):
    return pd.read_csv(file,dtype={'replacement_pct':str})


def audit(src):
    if not __debug__:
        raise RuntimeError('Enable assertions.')
    def table(key):
        return read(src/(key+'.csv'))
    def grid(data):
        z = data[data.category!='all'].set_index(KEY).sort_index()
        assert z.index.is_unique and len(z)==35 and z.index.equals(g.index)
        return z
    g = table('integrated_cells').set_index(KEY).sort_index()
    assert len(g)==35 and g.index.is_unique
    refs = grid(read(HERE.parents[1]/'01_behavior/A40_fit/files/fit_cells.csv'))
    same(g[refs.columns],refs)
    assert g.human_trials.sum()==25109
    for path,label in [('A37_vision/vision_cells','full_target_share_pct'),
                       ('A38_transfer/transfer_cells','early_target_minus_best'),
                       ('A39_wang/reader_cells','dwell_short')]:
        part,name = path.split('/')
        same(g[label],grid(read(HERE.parent/part/'files'/(name+'.csv')))[label])
    same(g.paths,360)
    same(g.decisions+g.timeouts,g.paths)
    same(g.never_rate+g.rate_no_gap+g.dwell_short,g.timeouts)
    same((g.decisions-g.errors)*100/360,g.accuracy_pct_wang)
    same(g[ROUTES].sum(axis=1),g.errors)
    rows = grid(table('origins_cells'))
    same(rows[ROUTES],g[ROUTES])
    same(rows.gap_pp,g.accuracy_pct_gap)
    seq = table('sequences')
    label = np.select([seq.pool50!='chosen',seq.integrated!='chosen',seq.counts!='chosen'],
                      ['native_only','from_pool','from_input'],'all_match')
    assert (label==seq.route).all()
    same(seq.groupby(KEY+['route']).paths.sum().unstack(fill_value=0)[ROUTES],g[ROUTES])
    split = seq[(seq.counts=='target')&(seq.integrated=='chosen')]
    for key,subset in [('count_target_input_chosen',split),('split_post_target',split[split.after100=='target']),
                       ('errors_post_target',seq[seq.after100=='target'])]:
        same(subset.groupby(KEY).paths.sum().reindex(g.index,fill_value=0),g[key])
    by_rival = table('rivals').groupby(KEY)
    for col in ['errors','all_match','count_target_input_chosen']:
        same(by_rival[col].sum(),g[col])
    checks = table('checkpoints').query('outcome=="error"')
    same(grid(checks[checks.cutoff=='choice']).all_chosen,g.all_match)
    same(grid(checks[checks.cutoff=='101.7']).all_chosen,rows.early_all_match)
    w = table('window_check')
    same(w[ROUTES].sum(axis=1),w.paths)
    same(w[w.window_ms==w.task.map({'3class':20,'4class':195})].native_only,0)
    for task,total in [('3class',[5400,3339,1914,147]),('4class',[7200,6003,941,256])]:
        def subset(name):
            z = table(name)
            z = z[z.task==task]
            if 'category' in z:
                z = z[z.category=='all']
            return z[z.replacement_pct=='all'] if 'replacement_pct' in z else z
        summary = subset('origins_summary').iloc[0]
        cols = ['paths','correct','errors','timeouts']
        same(summary[cols].to_numpy(float),total)
        same(rows.loc[task,cols+ROUTES].sum().to_numpy(float),summary[cols+ROUTES].to_numpy(float))
        obs = subset('object_checks').set_index('measure')
        same(100*summary.all_match/summary.errors,obs.loc['all_match','estimate_pct'])
        hist = subset('rival_history').set_index('group')
        same(hist.paths.sum(),summary.errors)
        same(hist.target_plus100.sum(),summary.errors_post_target)
        follow = subset('followup').query('lag_ms==100').set_index('group')
        same(follow.pool_target,hist.loc[follow.index,'target_plus100'])
        same(follow.loc['count_target','pool_target'],follow.loc['count_target','pool_and_new_target'])
        pair = subset('overlap').set_index('measure').loc['pool_target_pct']
        same(pair.difference,follow.loc['count_target','common_target_pct']-follow.loc['count_chosen','common_target_pct'])
        high = subset('confidence_paths').query('screen=="C1" and group=="high80_error"').iloc[0]
        same(high.paths,high.input_choice_chosen)
        same(high.target_plus100,high.target_input_and_plus100)
        assert (g.loc[task].brier_choice>g.loc[task].brier_native).sum()==(15 if task=='3class' else 16)
    steps = ['count_gap','delivery','coverage','cutoff','pool_change','window_change','hard_choice']
    same(g[steps].sum(axis=1),g.accuracy_pct_gap)
    shares = grid(table('target_shares'))
    same(np.diff(shares.loc[:,'human':'wang'],axis=1),g[steps])
    same(g.weighting+g.correct_against_error-g.rival_loss-g.timeout_loss,g.accuracy_pct_gap)
    same(-grid(table('human_balance'))[ROUTES].sum(axis=1),g.rival_loss)
    for key in ['scores_changes','scores_readout']:
        d = table(key)
        same(d.delta_brier,d.delta_concentration-d.delta_alignment+d.get('delta_omission_cost',0))
    z = table('scores_readout')
    same(grid(z[z.earlier=='pools']).delta_brier,g.brier_native-g.brier_pools)
    same(grid(z[z.earlier=='native']).delta_brier,g.brier_choice-g.brier_native)
    s = table('scores_stages')
    same(s.brier,s.uniform_brier+s.concentration-s.alignment+s.omission_cost)
    same(g.minimum_mae_ms+g.excess_late_ms+g.early_ms,g.departure_ms_gap.abs())
    t = grid(table('timeparts_cells'))
    same(t.floor_ms+t.rate_ms+t.extra_gap_ms+t.retry_ms,t.wang_ms)
    same(t.human_reweight_ms+t.wang_pre_offset_reweight_ms+t.wang_post_offset_reweight_ms,
         t.matched_gap_ms-t.gap_ms)
    same(g.confidence_mixture+g.confidence_correct_scores+g.confidence_error_scores,g.confidence_gap)
    d = table('confidence_cells')
    same(d.mixture+d.correct_scores+d.error_scores,d.gap)
    print('Verified 35 conditions, 12,600 paths, both histories, score changes and behavioral identities.')


def artwork(src):
    import pymupdf as pdf
    for name in FIGS+['origins']:
        with pdf.open(src/(name+'.pdf')) as doc:
            assert len(doc)==(8 if name=='origins' else 1)
            for page in doc:
                assert not page.get_images()
                for ref,*_ in page.get_fonts(full=True):
                    font,_,_,raw = doc.extract_font(ref)
                    assert 'Arial' in font and raw
                if name!='origins':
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
    audit(args.source)
    if args.artwork:
        artwork(args.source)
