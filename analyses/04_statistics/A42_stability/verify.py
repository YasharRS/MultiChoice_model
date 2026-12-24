"""Audit A42 using only public tables and optional vector artwork."""
import argparse
from math import comb
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
KEY = ['task','category','replacement_pct']
METRICS = ['accuracy_pct','departure_ms','confidence']
FIGS = ['repeat_range','sampling','sign_map','visual','readout','local_map','selection','mappings','histories','layers']


def same(x,y):
    np.testing.assert_allclose(x,y,atol=1e-7,rtol=0)


def audit(src):
    if not __debug__:
        raise RuntimeError('Enable assertions.')
    def table(name):
        return pd.read_csv(src/(name+'.csv'),dtype={'replacement_pct':str})
    def indexed(q):
        a = q.set_index(KEY).sort_index()
        assert len(a)==35 and a.index.is_unique
        return a
    root = HERE.parents[1]
    def ref(name):
        return indexed(pd.read_csv(root/name,dtype={'replacement_pct':str}))
    fit = ref('01_behavior/A40_fit/files/fit_cells.csv')
    errors = ref('05_neural/A41_origins/files/origins_cells.csv')
    grid = indexed(table('stability_cells'))
    assert fit.index.equals(grid.index) and not grid.isna().any().any()
    assert fit.paths.sum()==12600 and fit.human_trials.sum()==25109
    sample = table('sampling_summary')
    assert len(sample)==42 and (sample.draws==5000).all()
    same(sample.mean_mae,sample.mean_profile_mae+sample.absolute_value_effect)
    same(sample.mean_profile_shift,sample.mean_profile_mae-sample.mae)
    joint = table('sampling_joint')
    same(joint.within_both_pct+joint.accuracy_only_pct+joint.departure_only_pct+joint.neither_pct,100)
    same(joint.within_both,joint.fixed_objects_within_both-joint.lost_vs_people_repeats+joint.gained_vs_people_repeats)
    same(joint.within_both/joint.valid*100,joint.within_both_pct)
    r = table('repeats_summary')
    same(r.subsets,[comb(10,k) for k in r.repeats])
    same(r.below_margin,r.subsets)
    same(r.undefined_cells,0)
    same(r.groupby(['task','metric']).subsets.sum(),1023)
    changes = table('readout_cells')
    summaries = table('readout_summary')
    assert len(changes)==35*38 and len(summaries)==76
    assert not changes.duplicated(KEY+['name']).any()
    assert (summaries.groupby('task').size()==38).all()
    first = indexed(changes[changes.scope=='reference'])
    for col in ['timeouts','errors','all_match','count_target_input_chosen']:
        same(first[col],errors[col])
    for q in [changes,summaries]:
        same(q.changed,q.switched+q.lost+q.gained)
        same(q.paths,q.common+q.gained+q.timeouts)
        same(q.before_input,0)
    k = ['task','name']
    details = summaries.set_index(k).sort_index()
    same(details.changed,changes.groupby(k).changed.sum())
    same(details.brier,changes.groupby(k).brier.mean())
    same(details.all_match_pct,100*details.all_match/details.errors)
    same(details.split_pct,100*details.count_target_input_chosen/details.errors)
    new = table('joint_changes')
    same(new.changed,new.any_single+new.joint_only-new.only_single)
    check = table('readout_checks')
    assert check.batches.sum()==110 and check.comparisons.sum()==30324 and check.mismatches.sum()==0
    support = table('readout_support')
    same(support.original,support.common+support.lost)
    same(support.current,support.common+support.gained)
    same(support.net_shift,support.paired_change+support.lost_effect+support.gained_effect)
    assert (support.common>0).all()
    summary = table('stability_summary')
    for m in METRICS:
        col = m+'_gap'
        same(first[m],fit[m+'_wang'])
        same(grid[col],fit[col])
        same(changes.groupby(k)[col].apply(lambda v:abs(v).mean()),details[m+'_mae'])
        same(changes.groupby(k)[col].mean(),details[m+'_bias'])
        same(grid[m+'_local_max_shift'],changes.query('scope=="local"').groupby(KEY)[m+'_shift'].apply(lambda v:abs(v).max()))
        if m!='accuracy_pct':
            z = support[support.metric==m].set_index(KEY+['name']).sort_index()
            same(z.net_shift,changes.set_index(KEY+['name']).sort_index()[m+'_shift'])
        z = indexed(table('sampling_cells').query('metric==@m'))
        same(z.gap,fit[col])
        counts = summary[summary.metric==m].set_index('task').sort_index()
        same(counts.crossed_interval_excludes_zero,(z.crossed_lo95*z.crossed_hi95>0).groupby(level='task').sum())
        same(counts.half_stable,grid[m+'_half_stable'].groupby(level='task').sum())
        same(counts.local_stable,(grid[m+'_local_same_sign']==11).groupby(level='task').sum())
    same(summary.largest_people+summary.largest_repeats+summary.largest_objects,summary.conditions)
    same(summary[['half_stable','nine_stable','local_stable','local_and_half']].sum(),[92,104,91,83])
    assert (details.departure_ms_trend_gap<0).all()
    assert (details[['accuracy_pct_margin_ratio','departure_ms_margin_ratio']]<1).all().all()
    d = table('visual_sweep')
    same(d[d.parameter=='gain'].changed,0)
    baseline = indexed(d.query('horizon=="crossing" and parameter=="baseline" and category!="all"'))
    same(grid.input_match_pct,baseline.match_pct)
    same(100*errors.all_match/errors.errors,baseline.all_three_error_pct)
    same(100*errors.count_target_input_chosen/errors.errors,baseline.split_error_pct)
    for task in ['3class','4class']:
        br = table('repeats_brier').query('task==@task')
        same(br.mean_excess_vs_full,br.brier_mean-br.full_brier)
        same(br.corrected_mean.iloc[1:],br.corrected_mean.iloc[-1])
        same(br.full_brier,details.loc[(task,'original'),'brier'])
        s = table('mappings').query('task==@task')
        same(s[s.metric=='confidence'].auroc2,details.loc[(task,'original'),'auroc2'])
        same(s[s.metric=='departure_ms'].trend_gap,details.loc[(task,'original'),'departure_ms_trend_gap'])
    layer = table('layer_checks')
    assert len(layer)==184 and layer.published.sum()==128
    old = layer[layer.published]
    assert (old.raw_same_sign==old.omissions).sum()==91
    assert (old.adjusted_same_sign==old.omissions).sum()==48
    print('Verified A40 and A41 references, 35 conditions, 105 comparisons and 76 reader settings.')


def artwork(src):
    import pymupdf as pdf
    for name in FIGS+['stability']:
        with pdf.open(src/(name+'.pdf')) as doc:
            assert len(doc)==(10 if name=='stability' else 1)
            for page in doc:
                assert not page.get_images()
                for ref,*_ in page.get_fonts(full=True):
                    font,_,_,raw = doc.extract_font(ref)
                    assert 'Arial' in font and raw
                if name!='stability':
                    np.testing.assert_allclose(np.array(page.rect[2:])*25.4/72,[173.8,164],atol=.01)
                    sizes = {round(span['size'],1) for b in page.get_text('dict')['blocks']
                             for line in b['lines'] for span in line['spans']}
                    assert {8,9,10.5}<=sizes and min(sizes)>=7
                    assert '<text' in (src/(name+'.svg')).read_text(encoding='utf-8')
    print('Verified ten vector figures, editable SVG text and embedded Arial in all eleven PDFs.')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=HERE/'files')
    parser.add_argument('--artwork',action='store_true')
    args = parser.parse_args()
    audit(args.source)
    if args.artwork:
        artwork(args.source)
