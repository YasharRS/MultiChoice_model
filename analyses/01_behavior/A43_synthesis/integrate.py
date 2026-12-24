"""Reconcile A36 through A42 without copying raw observations or refitting R10."""
import argparse
from functools import lru_cache
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CAT = HERE.parents[1]
SOURCES = {i:next(CAT.glob(f'*/A{i}_*'))/'files' for i in range(36,43)}
METRICS = ['accuracy_pct','departure_ms','confidence']
KEY = ['task','category','replacement_pct']
TASKS = ['3class','4class']


def check(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=1e-6)


@lru_cache(None)
def data(stage,name):
    return pd.read_csv(SOURCES[stage]/(name+'.csv'),dtype={'replacement_pct':str})


def one(task,stage,source,**selector):
    a = data(stage,source)
    use = a.task==task
    for key,value in selector.items():
        use &= a[key]==value
    assert use.sum()==1,(task,stage,source,selector,use.sum())
    return a[use].iloc[0]


def grid(stage,name):
    d = data(stage,name).set_index(KEY).sort_index()
    assert d.index.is_unique and len(d)==35
    return d


def conditions():
    h,v,q,n,r,f,o,s = [grid(*p) for p in [(36,'human_cells'),(37,'vision_cells'),
        (38,'transfer_cells'),(39,'wang_cells'),(39,'reader_cells'),(40,'fit_cells'),
        (41,'origins_cells'),(42,'stability_cells')]]
    for a in [h,v,q,n,r,o,s]:
        assert a.index.equals(f.index)
    assert f.human_trials.sum()==25109 and f.paths.sum()==12600
    check(h.n_trials,f.human_trials)
    check(h.n_confidence,f.human_confidence)
    check(h.n_images,f.images)
    check(f.paths,360)
    check(f.decisions,f.paths-f.timeouts)
    for m in METRICS:
        check(h[m],f[m+'_human'])
        check(f[m+'_wang']-h[m],s[m+'_gap'])
    for counts in [n.timeout,q.timeout,v.timeout_count,r.timeout,o.timeouts,s.timeouts]:
        check(f.timeouts,counts)
    check(n.error,o.errors)
    check(100*n.correct/n.paths,f.accuracy_pct_wang)
    check(o.all_match+o.from_input+o.from_pool+o.native_only,n.error)
    check(r.never_rate+r.rate_no_gap+r.dwell_short,f.timeouts)
    keep = ['human_trials','human_confidence','paths','decisions','timeouts','wang_confidence']
    z = f[keep].copy()
    z['conv3_active_bin5_pct'] = v.active5_pct
    z['first35_expected_events'] = q.early_total_events
    z['first35_input_margin'] = q.early_target_minus_best
    z['pool_margin_101_7_pp'] = 100*n.margin
    z['input_choice_match_pct'] = q.choice_match_pct
    z['decisions_at_floor'] = r.at_floor
    z['error_paths'] = o.errors
    z['all_match_errors'] = o.all_match
    z['count_target_input_rival_errors'] = o.count_target_input_chosen
    for m in METRICS:
        for suffix in ['_human','_wang','_gap']:
            z[m+suffix] = f[m+suffix]
        for suffix in ['_crossed_low','_crossed_high','_half_stable','_local_same_sign']:
            z[m+suffix] = s[m+suffix]
    return z.reset_index()


def fit(task,cells,out):
    d = cells[cells.task==task]
    g = d.groupby('replacement_pct').mean(numeric_only=True).sort_index()
    for m in METRICS:
        raw = one(task,36,'endpoint_changes',category='all',outcome=m)
        fx = one(task,40,'fit_summary',metric=m)
        diff = one(task,40,'changes',metric=m,category='all')
        alt = one(task,40,'benchmarks',metric=m,predictor='other_categories')
        im = one(task,40,'images_ranks',endpoint=m,analysis='centered')
        samp = one(task,42,'sampling_summary',metric=m,scheme='crossed')
        observer = one(task,40,'participants_profiles',metric=m.split('_')[0],
                       support='available',analysis='centered')
        probe = one(task,41,'../contributions/summary',endpoint=m,run='main',block='Wang')
        human,model = g[m+'_human'],g[m+'_wang']
        check(human.iloc[[0,-1]],[raw.value_68,raw.value_92])
        check(model.iloc[-1]-model.iloc[0],diff.wang_change)
        check(diff.human_change,raw.change_92_minus_68)
        check(samp.change,diff.wang_change-diff.human_change)
        check(abs(d[m+'_gap']).mean(),fx.mae)
        check([human.mean(),model.mean(),fx.mae],[fx.human,fx.wang,samp.mae])
        assert (np.diff(human)*np.diff(model)>0).all()
        out['endpoints'].append(dict(task=task,metric=m,unit=fx.unit,role=fx.role,
            human_mean=fx.human,wang_mean=fx.wang,bias=fx.bias,mae=fx.mae,reference=fx.margin,
            fixed_upper95=fx.upper_one_sided95,other_categories_mae=alt.mae,
            human_change=diff.human_change,human_participant_lo=raw.lower95,human_participant_hi=raw.upper95,
            wang_change=diff.wang_change,change_gap=diff.gap_change,fixed_lo=diff.lower95,fixed_hi=diff.upper95,
            crossed_lo=samp.change_lo95,crossed_hi=samp.change_hi95,change_draws=samp.change_valid,
            condition_rho=fx.spearman,centered_image_rho=im.spearman,matched_images=im.matched_images,
            centered_image_lo=im.lower95,centered_image_hi=im.upper95))
        out['additional_comparisons'].append(dict(task=task,metric=m,unit=fx.unit,
            profile_excess_mae=observer.difference,profile_lo=observer.lower95,profile_hi=observer.upper95,
            observers_with_lower_peer_mae=observer.lopo_lower_count,probe_images=probe.images,
            baseline_rmse=probe.base_rmse,all_early_rmse=probe.full_rmse,
            mse_gain_pct=probe.full_gain,probe_lo=probe.full_lo,probe_hi=probe.full_hi,
            wang_increment_pct=probe.unique_gain,increment_lo=probe.lo95,increment_hi=probe.hi95))
        for level,h in human.items():
            p = one(task,40,'profiles',metric=m,replacement_pct=level)
            check([h,model.loc[level]],[p.human,p.wang])
            out['profiles'].append(dict(task=task,metric=m,unit=fx.unit,replacement_pct=int(level),
                human=p.human,wang=p.wang,wang_minus_human=p.gap,cell_mae=p.mae_categories))
    for measure in ['width_correct_ms','width_error_ms','confidence_gap_C1',
                    'confidence_gap_before_C1','AUROC2_within_condition','AUROC2_within_before_C1']:
        stat = one(task,40,'distributions_differences',metric=measure,replacement_pct='all')
        check(stat.wang-stat.human,stat.wang_minus_human)
        out['distributions'].append(stat.to_dict())


def circuit(task,d,out):
    both = dict(category='all',replacement_pct='all')
    def record(stage,source,**kw):
        return one(task,stage,source,**kw)
    for stage,name,query,label,unit,scale in [
        (37,'object_changes',dict(subset='all',measure='active5_pct'),'all_conv3_bin5','pp',1),
        (37,'object_changes',dict(subset='selected',measure='active5_pct'),'selected_conv3_bin5','pp',1),
        (38,'paired_changes',dict(window='first35',measure='total_events'),'input_total','events',1),
        (38,'paired_changes',dict(window='first35',measure='target_minus_best'),'input_margin','events',1),
        (39,'object_changes',dict(metric='margin'),'wang_margin','pp',100)]:
        v = record(stage,name,**query)
        num = int(v['n_objects' if stage==37 else 'objects'])
        if stage==37:
            assert v.negative==num
        check(v.mean92-v.mean68,v.change)
        row = dict(task=task,stage=stage,measure=label,unit=unit,objects=num)
        out['signals'].append(dict(**row,**{key:scale*v[key] for key in ['mean68','mean92','change','lower95','upper95']}))
    exposure = record(38,'exposure_summary',**both)
    criteria = record(39,'reader_summary',**both)
    z = record(41,'origins_summary',**both)
    shifts = record(41,'timeparts_summary',replacement_pct='92_minus_68')
    time = record(41,'timeparts_summary',replacement_pct='all')
    check(d.all_match_errors.sum(),z.all_match)
    check(d.decisions_at_floor.sum(),criteria.at_floor)
    check(d.decisions.sum(),exposure.resolved)
    check(d.error_paths.sum(),z.errors)
    check(shifts.rate_ms+shifts.extra_gap_ms+shifts.retry_ms,shifts.wang_ms)
    check(shifts.wang_ms,record(40,'changes',metric='departure_ms',category='all').wang_change)
    cov = record(40,'coverage_summary',replacement_pct='92')
    orig = record(42,'readout_summary',name='original')
    check([orig.errors,orig.all_match,orig.count_target_input_chosen],[z.errors,z.all_match,z.count_target_input_chosen])
    delay = record(42,'visual_sweep',horizon='crossing',parameter='delay_ms',value=16.7,**both)
    subsets = data(42,'readout_summary')
    subsets = subsets[(subsets.task==task)&(subsets.scope!='reference')]
    assert len(subsets)==37
    profile = dict(task=task,paths=z.paths,decisions=exposure.resolved,wrong=z.errors,timeouts=z.timeouts,
          gate_decisions=criteria.at_floor,rate_fail=criteria.never_rate,gap_fail=criteria.rate_no_gap,
          dwell_fail=criteria.dwell_short,minimum_departure_ms=time.floor_ms,floor_mae_ms=time.minimum_mae_ms,
          rate_change_ms=shifts.rate_ms,gap_change_ms=shifts.extra_gap_ms,retry_change_ms=shifts.retry_ms,
          accuracy_gap92_all_pp=cov.all_gap_pp,accuracy_gap92_resolved_pp=cov.resolved_gap_pp,
          early_input_match_pct=exposure.early_match_pct,crossing_input_match_pct=exposure.choice_match_pct,
          exposure_pct=exposure.mean_exposure_pct,three_way_errors=z.all_match,three_way_pct=orig.all_match_pct,
          split_errors=z.count_target_input_chosen,split_pct=orig.split_pct,delay16_7_three_way_pct=delay.all_three_error_pct,
          reader_min_pct=subsets.all_match_pct.min(),reader_max_pct=subsets.all_match_pct.max())
    for population in ['human','wang']:
        r = record(38,'rival_association',population=population,through_ms=101.7,adjustment='centered',
                   target='all',rival='all')
        profile[population+'_rival_r'] = r.r
        conf = record(40,'distributions_confidence',population=population,screen='C1',replacement_pct='all')
        profile[population+'_correct_confidence'] = conf.correct_mean
        profile[population+'_error_confidence'] = conf.error_mean
        check(conf.correct_mean-conf.error_mean,record(40,'distributions_differences',
              metric='confidence_gap_C1',replacement_pct='all')[population])
    for scheme in ['people_repeats','crossed']:
        profile[scheme+'_both_inside_pct'] = record(42,'sampling_joint',scheme=scheme).within_both_pct
    out['decision_account'].append(profile)


def main(out):
    if not __debug__:
        raise RuntimeError('Enable assertions.')
    z = conditions()
    tables = defaultdict(list)
    tables['conditions'] = z.to_dict('records')
    for task in TASKS:
        fit(task,z,tables)
        circuit(task,z[z.task==task],tables)
    out.mkdir(parents=True,exist_ok=True)
    for name,rows in tables.items():
        pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False,lineterminator='\n',float_format='%.12g')
    print('Reconciled A36–A42 across 35 cells and both fitted tasks.')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    main(parser.parse_args().out)
