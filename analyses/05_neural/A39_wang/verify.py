"""Audit published A39 tables and artwork without access to native path arrays."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
KEY = ['task','category','replacement_pct']
FIGS = ['competition','conditions','formation','readout','repeats','postchoice','persistence']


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
        index = data.set_index(KEY).sort_index()
        assert index.index.is_unique and len(index)==35
        return index
    cells = grid(table('wang_cells'))
    ref = grid(read(HERE.parent/'A38_transfer/files/transfer_cells.csv'))
    reader = grid(table('reader_cells'))
    for df in [ref,reader]:
        assert df.index.equals(cells.index)
        for key in ['paths','resolved','timeout','median_crossing_ms']:
            same(df[key],cells[key])
    same(100*cells.correct/360,ref.wang_accuracy_pct)
    same(cells.paths,360)
    same(cells.images,36)
    same(cells.correct+cells.error,cells.resolved)
    same(cells.resolved+cells.timeout,cells.paths)
    same(cells.early_target+cells.early_rival+cells.early_tie,cells.paths)
    same(cells.target_hz-cells.strongest_hz,cells.gap_hz)
    same(cells.target_share-cells.strongest_share,cells.margin)
    assert (cells.strongest_hz>=cells.mean_rival_hz).all()
    assert (cells.span_at_least_50<=cells.span_at_least_25).all()
    assert (cells.span_at_least_25<=cells.span_at_least_10).all()
    assert (cells.span_at_least_10<=cells.match_at_choice).all()
    same(reader.never_rate+reader.rate_no_gap+reader.dwell_short,cells.timeout)
    same(reader.first_leader_changed,reader.rival_to_target+reader.target_to_rival+reader.rival_to_rival)
    same(reader.initial_run_failed,reader.resolved_after_retry+reader.dwell_short)
    same(reader.initial_run_failed,reader.filter(regex='^break_').sum(axis=1))
    same(table('reader_controls').controls_pass,1)
    ctrl = table('controls')
    same(ctrl.paths,200)
    same(ctrl[(ctrl.control=='preferred')&(ctrl.time_ms>=101.7)].preferred_leads,200)
    opt = table('options').groupby(KEY).sum(numeric_only=True)
    same(opt.choices,cells.resolved)
    same(opt.early_leads,cells.paths-cells.early_tie)
    same(opt.lead_then_chosen,cells.match_early)
    chain = table('transitions').groupby(KEY).sum(numeric_only=True)
    for key in ['paths','correct','error','timeout']:
        same(chain[key],cells[key])
    same(chain.choice_matches_pool,cells.match_early)
    same(100*chain.choice_matches_input/cells.resolved,ref.early_match_pct)
    assert (table('object_changes').lower95<=table('object_changes').upper95).all()
    windows = table('alignment')
    same(windows.follows_input+windows.follows_pool+windows.follows_other,windows.input_pool_differ)
    trace = table('repeats_trace')
    for df in [trace,table('repeats_cells')]:
        same(df.concordant+df.tied+df.discordant,df.pairs)
        same(100*(df.concordant+df.tied*.5)/df.pairs,df.concordance_pct)
    counts = table('repeats_coverage')
    same(counts.pairs,counts.both_unresolved+counts.one_unresolved+counts.both_resolved)
    same(counts.same_choice+counts.different_choices,counts.both_resolved)
    same(counts.timing_pairs+counts.same_choice_time_ties,counts.same_choice)
    timing = table('reader_timing')
    same(timing.still_open+timing.decided,timing.paths)
    same(timing.correct+timing.error,timing.decided)
    assert (timing.rate_reached>=timing.joint_reached).all() and (timing.joint_reached>=timing.decided).all()
    counts = table('retention')
    same(counts.strong_offset,counts.same_both+counts.different_both+counts.lost)
    same(counts.strong_end,counts.same_both+counts.different_both+counts.gained)
    assert (counts.same_all_samples<=counts.same_both).all()
    err = table('error_input')
    same(err.target_leads+err.choice_leads+err.other_leads+err.ties,err.paths)
    follow = table('followup')
    for task,n,q,agree,changes,inputs in [('3class',5400,5253,1869,333,318),
                                          ('4class',7200,6944,885,421,421)]:
        def task_rows(key):
            df = table(key)
            return df[df.task==task]
        def overall(key):
            df = task_rows(key)
            return df[df.replacement_pct=='all']
        summary = overall('summary').iloc[0]
        same([summary.paths,summary.resolved],[n,q])
        same([summary.correct,summary.error,summary.timeout],cells.loc[task][['correct','error','timeout']].sum())
        rule = task_rows('reader_rules').iloc[0]
        assert rule.verified_paths==n
        w = overall('alignment')
        same(w[(w.window_ms==rule.window_ms)&(w.time=='crossing')].pool_matches,q)
        same(w[(w.window_ms==50)&(w.time=='101.7')].pool_matches,summary.match_early)
        same(w[(w.window_ms==50)&(w.time=='crossing')].pool_matches,summary.match_at_choice)
        last = overall('persistence')
        last = last[(last.time_ms==2999.9)&(last.outcome=='all')].iloc[0]
        same(last.gap_above_10hz,summary.final_gap_over10)
        same(last.choice_leads,summary.match_last)
        g = overall('followup')
        same(g.paths.sum(),q)
        same(g.choice_leads_at_choice.sum(),summary.match_at_choice)
        same(g.choice_leads_plus100.sum(),summary.match_plus100)
        errors = g[g.outcome=='error'].iloc[0]
        same([errors.choice_leads_at_choice,errors.chosen_then_target,
              errors.chosen_then_target_new_target_input],[agree,changes,inputs])
        breakouts = overall('error_input')
        for t in [50,100]:
            s = breakouts[breakouts.delay_ms==t]
            same(s.paths.sum(),agree)
            if t==100:
                same(s.target_leads.sum(),changes)
                same(s[s.input_leader=='target'].target_leads,inputs)
        a = overall('aligned')
        both = a[a.outcome=='all']
        same(both.paths,q)
        same(both[both.relative_ms==0].choice_leads_pct,100*summary.match_at_choice/q)
        same(both[both.relative_ms==100].choice_leads_pct,100*summary.match_plus100/q)
        o = overall('onset')
        same(o[(o.outcome=='all')&(o.time_ms==101.7)].margin,summary.margin)
        pr = overall('presentation')
        same(pr.pending+pr.decided,n)
        same(pr[pr.time_ms<=101.7].decided,0)
        same(pr.iloc[-1].decided,q-overall('reader_summary').after_input.item())
        same(overall('runs').query('min_samples == 5').changed,summary.switched)
        results = task_rows('outcomes')
        same(results.percent,100*results.leads/results.paths)
        subsets = overall('reader_outcomes')
        same(subsets[subsets.subset.isin(['correct','error','timeout'])].paths.sum(),n)
    print('Verified 35 conditions, 12,600 paths, reader, timing, repeat pairs and post-choice counts.')


def artwork(src):
    import pymupdf as pdf
    for name in FIGS+['wang']:
        with pdf.open(src/(name+'.pdf')) as doc:
            assert len(doc)==(7 if name=='wang' else 1)
            for page in doc:
                assert not page.get_images()
                for ref,*_ in page.get_fonts(full=True):
                    font,_,_,raw = doc.extract_font(ref)
                    assert 'Arial' in font and raw
                if name!='wang':
                    np.testing.assert_allclose(np.array(page.rect[2:])*25.4/72,[173.8,164],atol=.01)
                    sizes = {round(span['size'],1) for b in page.get_text('dict')['blocks']
                             for line in b['lines'] for span in line['spans']}
                    assert {8,9,10.5}<=sizes and min(sizes)>=7
                    assert '<text' in (src/(name+'.svg')).read_text(encoding='utf-8')
    print('Verified seven vector figures, editable SVG text and embedded Arial in all eight PDFs.')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=HERE/'files')
    parser.add_argument('--artwork',action='store_true')
    args = parser.parse_args()
    audit(args.source)
    if args.artwork:
        artwork(args.source)
