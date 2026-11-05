from copy import deepcopy
from pathlib import Path
import pytest
from tools.assemble_incumbent_repeat_compare import paired_unions,anchors_pass
from tools.review_incumbent_repeat_compare_nominal import verify_prior_nominal,SCHEMA
from tools import review_incumbent_repeat_compare_nominal as nominal
from tools.incumbent_repeat_compare_sources import verify
from behavioral.research import incumbent_precision_plan as precision
from behavioral.research.incumbent_repeat_compare_plan import DATA_PHASE
from test_incumbent_repeat_compare import setup_compare


def rows(plan,phase,ref):
    result=[]
    for b in plan['batches']:
        if b['phase']!=phase:continue
        for slot,item in enumerate(b['items']):
            if item is None:continue
            result.append(dict(item,setting=b['setting'],candidate=b['setting']['id'],batch=b['index'],slot=slot,
                native_seed=2026110201,physical_native_path=dict(ref=ref,version=1,batch=b['index'],slot=slot,seed=2026110201)))
    return result


def union_fixture():
    _,_,one,_=setup_compare(1);_,_,two,_=setup_compare(2)
    base=one['static_plan']['base_plan'];var=precision.extend(base,1.5,one['static_plan']['current_input_anchor'])
    settings=dict(zip(('a1','a1p5'),one['candidates']))
    originals={'a1':rows(base,'class_shared_coupling_actual_native_R1','owner/a1r0'),
        'a1p5':rows(var,precision.DATA_PHASE,'owner/varr0')}
    additional={c:{} for c in settings}
    for r,p in ((1,one),(2,two)):
        allrows=rows(p,DATA_PHASE,'owner/paired-r'+str(r))
        for c,s in settings.items():additional[c][r]=[v for v in allrows if v['candidate']==s['id']]
    reference=deepcopy(originals['a1']+additional['a1'][1]+additional['a1'][2])
    return originals,additional,reference,settings


def test_two_condition_union_counts4320_paths_and_reuses_only1440_R0():
    originals,additional,reference,settings=union_fixture()
    unions,proof=paired_unions(originals,additional,reference,settings)
    assert {c:len(v) for c,v in unions.items()}=={'a1':2160,'a1p5':2160}
    assert proof['actual_native_paths']==4320 and proof['reused_R0_paths']==1440 and proof['new_R1_R2_paths']==2880
    assert proof['paired_case_streams'] and proof['distinct_seed_slot_clusters']==20
    assert not proof['final_R10_confirmation'] and not proof['technical_replays_count_as_extra_repeats']


def test_one_physical_path_cannot_be_relabelled_as_both_conditions():
    originals,additional,reference,settings=union_fixture()
    first={r['index']:r for r in originals['a1']}
    for row in originals['a1p5']:
        src=first[row['index']];row['batch']=src['batch'];row['physical_native_path']=deepcopy(src['physical_native_path'])
    with pytest.raises(ValueError,match='relabelled'):paired_unions(originals,additional,reference,settings)


def test_three_actual_anchors_are_mandatory_and_not_extra_trials():
    def proof():return dict(status='verified',checks=dict(passed=True,checks=dict(count=True,raster=True)),technical_anchor_not_a_scored_new_trial=True)
    p=dict(fixed_parent_anchor=proof(),current_input_anchor=proof(),variance_input_anchor=proof(),parallel=dict(status='verified'),old_anchor=dict(status='verified'))
    anchors_pass(p)
    for name in ('fixed_parent_anchor','current_input_anchor','variance_input_anchor'):
        bad=deepcopy(p);bad[name]['checks']['checks']['raster']=False
        with pytest.raises(ValueError):anchors_pass(bad)
        bad=deepcopy(p);bad[name]['technical_anchor_not_a_scored_new_trial']=False
        with pytest.raises(ValueError):anchors_pass(bad)


def fake_nominal(monkeypatch):
    point=dict(id='var',mapping_sha256='head',gain=8.,circuit=dict(sensory_event_scale=1.5))
    reg=dict(schema=SCHEMA,task='4class',context='source_0',repeats=[1,2],amplitudes=[1.,1.5],
        observer_fitting=False,held_human_outcomes_used=False,variance_parent_measurement='score',
        variance_native_bank='bank',independent_variance_review='review')
    score=dict(schema='goal34_incumbent_precision_actual_native_ownTRAIN_objective_v1',status='valid',task='4class',context='source_0',parameters={'sensory_event_scale':1.5},
        native_bank='bank',held_human_outcomes_read=False,parameter_key='key')
    review=dict(schema='independent_incumbent_precision_actual_TRAIN_review_v34',status='verified',native_bank='bank',records=[dict(result='score',status='valid',choice_feasible=True)])
    job=dict(job='job',kernel_slug='owner/job',incumbent_precision_design=dict(amplitude=1.5),decision_readout=dict(threshold_hz=20.))
    entry=dict(task='4class',parameter_key='key',parameters={'sensory_event_scale':1.5},readout_eligible=True,
        native_paths=720,native_repeats_per_image=1,job='job',candidate=point)
    bank=dict(schema='verified_incumbent_precision_full_noisy_R1_v34',status='verified',collector_source_sha256={},
        candidates=[entry],jobs_manifest='manifest',terminal_state='terminal',design='design',
        jobs=[dict(job='job',status='verified',parallel=dict(status='verified'))])
    values=dict(score=score,bank=bank,review=review,manifest=dict(jobs=[job]),
        terminal=dict(jobs={'job':dict(status='COMPLETE',version_number=1,ref='owner/job')}),
        design=dict(jobs={'job':job['incumbent_precision_design']}))
    monkeypatch.setattr(nominal,'SOURCE_CONTRACT',());monkeypatch.setattr(nominal,'bound',lambda p:values[p])
    return reg,score,review,job,point


def test_prior_nominal_reuse_rejects_wrong_point_policy_or_unqualified_review(monkeypatch):
    reg,score,review,job,point=fake_nominal(monkeypatch)
    wrong=deepcopy(point);wrong['circuit']['sensory_event_scale']=2.5
    with pytest.raises(ValueError,match='setting differs'):verify_prior_nominal(reg,expected_setting=wrong)
    with pytest.raises(ValueError,match='readout differs'):verify_prior_nominal(reg,expected_setting=point,policy=dict(threshold_hz=15.))
    review['records'][0]['choice_feasible']=False
    with pytest.raises(ValueError,match='independent valid choice review'):verify_prior_nominal(reg)
    review['records'][0]['choice_feasible']=True;score['parameters']['sensory_event_scale']=2.5
    with pytest.raises(ValueError,match='qualified actual a1.5'):verify_prior_nominal(reg)


def test_comparative_collector_is_derived_and_numerical_child_unchanged():
    proof=verify(Path(__file__).resolve().parents[1])
    assert proof['scientific_collector_available'] and proof['numerical_child_AST_unchanged']
    from tools.collect_incumbent_repeat_compare import NATIVE_SOURCES
    assert 'tools/review_incumbent_repeat_compare_nominal.py' in NATIVE_SOURCES
