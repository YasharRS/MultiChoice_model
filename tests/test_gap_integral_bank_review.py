"""Independent synthetic checks of extension provenance and selection plumbing.

Fixtures replace verified native I/O only. No real human observations, fitted
parameters, neuronal runs or remote resources are consumed by these tests.
"""
import ast
import copy
import inspect
from pathlib import Path

import numpy as np
import pytest

from behavioral.pilot.common import read,write,sha
from behavioral.research.gap_integral_readout import configurations
from tools import build_gap_integral_human_bank as builder
from tools import gap_integral_human_bank_data as loader
from tools import fit_gap_integral_humans as fitter
from tools import fit_frozen_case_humans as old_fitter
from tools import review_gap_integral_humans as reviewer
from tools import review_frozen_case_humans as old_reviewer
from tools.build_frozen_case_human_bank import FIELDS
from tools.fit_sustained_readout_humans import control_report


ROOT=Path(__file__).resolve().parents[1]


def hypothesis(path):
    value=dict(schema='registered_gap_integral_readout_hypothesis_v1',
        status='registered_no_new_human_fit_started',configs=configurations(),
        code_sha256=sha(ROOT/'behavioral/research/gap_integral_readout.py'),
        human_outcomes_used_for_config_values=False,independent_final_test=False)
    write(path,value)
    return value


def models():
    return ['reference']+[case+'__p'+str(i) for case in ('original','physical_initial','trained') for i in range(5)]


def metadata(names):
    components={};views=[]
    for name in names:
        case='reference' if name=='reference' else name.split('__')[0]
        setting=dict(id=name,gain=8.,window_ms=1000.,evidence_case='causal-kernel')
        components[name]=dict(snn_case=case,snn_case_identity=dict(task='3class',weight_hash=name),
                              setting=setting,proof=case,proof_sha256='synthetic-'+case)
        for i in range(1 if name=='reference' else 33):
            views.append(dict(id=name+'__old'+str(i),readout_id='old'+str(i),physical_candidate=name,
                snn_case='historical_reference' if name=='reference' else case,setting=setting,
                rule='legacy_threshold_gate' if i==0 else 'gated_sustained_same_winner',threshold_hz=20.,
                dwell_ms=0. if i==0 else 50.,margin_hz=0.,gate_fraction=.75,
                **({'baseline_component':'reference'} if name=='reference' else {})))
    assert len(views)==496
    return components,views


def outcomes(nviews,nrows):
    return dict(choice=np.zeros((nviews,nrows),np.int16),tie=np.zeros((nviews,nrows),bool),
        timeout=np.zeros((nviews,nrows),bool),neural_latency_ms=np.full((nviews,nrows),100.,np.float64),
        confidence_rate_gap_hz=np.full((nviews,nrows),10.,np.float64))


@pytest.fixture
def bank(tmp_path,monkeypatch):
    names=models();components,views=metadata(names)
    rows=[]
    for i in range(20):
        rows.append(dict(source_id='background-'+str(i),noise_level=0.,label=-1,control='background',repeat=0,slot=i))
    for i in range(20):
        rows.append(dict(source_id='preferred-'+str(i),noise_level=0.,label=i%3,control='preferred',preferred=i%3,repeat=0,slot=i))
    for label in range(3):
        for source in range(10):
            for noise in (.68,.74,.8,.86,.92):
                rows.append(dict(source_id=f'{label}/{source}',noise_level=noise,label=label,repeat=0,slot=source))
    physical={name:copy.deepcopy(rows) for name in names};rows_path=tmp_path/'rows.json';write(rows_path,physical)
    a=outcomes(496,len(rows));a['choice'][:,:20]=-1;a['timeout'][:,:20]=True
    a['neural_latency_ms'][:,:20]=np.nan;a['confidence_rate_gap_hz'][:,:20]=np.nan
    a['choice'][:,20:]=np.array([r['label'] for r in rows[20:]])
    # Preserve one old diagnostic tie clock; the new rule may not imitate it.
    a['tie'][0,0]=True;a['timeout'][0,0]=False;a['neural_latency_ms'][0,0]=75.
    base_npz=tmp_path/'base.npz';np.savez(base_npz,**a)
    base=dict(schema='matched_frozen_SNN_Wang_human_bank_v1',status='derived',task='3class',models=names,
        components=components,views=views,rows_per_model=len(rows),cohort_sha256='synthetic-cohort',
        physical_rows=str(rows_path),physical_rows_sha256=sha(rows_path),outcomes=str(base_npz),outcomes_sha256=sha(base_npz),
        gated_algorithm_sha256='gated-algorithm',legacy_readout_sha256='legacy',native_readout_sha256=sha(ROOT/'decision/readout.py'))
    base_path=tmp_path/'base.json';write(base_path,base)
    replay_npz=tmp_path/'replay.npz';np.savez(replay_npz,**a)
    replay=dict(base,outcomes=str(replay_npz),outcomes_sha256=sha(replay_npz))
    replay_path=tmp_path/'replay.json';write(replay_path,replay)
    combined={field:np.concatenate([a[field],np.repeat(a[field][1:2],384,axis=0)],axis=0) for field in FIELDS}
    npz=tmp_path/'all.npz';np.savez(npz,**combined)
    hyp=tmp_path/'hypothesis.json';hypothesis(hyp)
    m=dict(schema='gap_integral_extended_human_bank_v1',status='derived',task='3class',
        base_bank=str(base_path),base_bank_sha256=sha(base_path),base_view_count=496,added_view_count=384,added_views_per_model=24,
        models=names,components=components,views=views+builder.added_specs(base),rows_per_model=len(rows),
        physical_rows=str(rows_path),physical_rows_sha256=sha(rows_path),outcomes=str(npz),outcomes_sha256=sha(npz),
        cohort_sha256='synthetic-cohort',code_sha256=sha(ROOT/'tools/build_gap_integral_human_bank.py'),
        readout_code_sha256=sha(ROOT/'behavioral/research/gap_integral_readout.py'),hypothesis=str(hyp),hypothesis_sha256=sha(hyp),
        native_readout_sha256=sha(ROOT/'decision/readout.py'),base_loader_sha256=sha(ROOT/'tools/frozen_case_human_bank_data.py'),
        neural_repeats_per_image=1,new_neural_trials=0,views_are_not_neural_repetitions=True,human_outcomes_used=False,
        human_fit_accepted=False,goal_complete=False,base_replay=dict(manifest=str(replay_path),manifest_sha256=sha(replay_path),
            original_models_replayed=16,original_policy_views_replayed=496,physical_rows_exact=True,new_neural_trials=0,
            new_optimized_calibrations=0,max_absolute_errors={field:0. for field in FIELDS}))
    m=copy.deepcopy(m) # Mutating extended metadata must not mutate mocked base.
    path=tmp_path/'manifest.json';write(path,m)
    human=[dict(synthetic_only=True)];native={i:[dict(preserved_old_view=i)] for i in range(496)}
    monkeypatch.setattr(loader,'load_base',lambda *_:(base,human,native,None,dict(native_repeats_per_image=1)))
    return dict(path=path,manifest=m,base=base,arrays=combined,human=human,native=native,replay=replay,
                replay_path=replay_path,physical=physical)


def rewrite(bank):
    np.savez(bank['manifest']['outcomes'],**bank['arrays'])
    bank['manifest']['outcomes_sha256']=sha(bank['manifest']['outcomes'])
    write(bank['path'],bank['manifest'])


def test_loader_preserves_every_old_view_dtype_and_control_gate(bank,tmp_path):
    m,h,n,controls,coverage=loader.load_bank(bank['path'],tmp_path)
    assert h is bank['human'] and n is bank['native']
    assert [n[v] for v in range(496)]==[[dict(preserved_old_view=v)] for v in range(496)]
    assert len(n)==coverage['readout_views']==880 and coverage['gap_integral_views']==384
    assert coverage['native_repeats_per_image']==1
    expected=control_report(bank['physical']['reference'],bank['arrays'],m['views'],3)
    assert controls==expected # Includes identical background and preferred gates.
    assert all(c['background_crossings']==0 for c in controls[496:])
    assert all(c['controls_eligible'] for c in controls[496:])
    assert n[496][0]['snn_case']=='historical_reference'
    assert n[496][0]['readout_rule']=='gap_integral_same_winner'
    assert n[496][0]['readout_area_hz_s']==.5 and n[496][0]['readout_dwell_ms']==50.
    assert n[496][0]['snn_case_identity']==bank['base']['components']['reference']['snn_case_identity']
    assert not m['human_fit_accepted'] and not m['goal_complete'] and m['new_neural_trials']==0


@pytest.mark.parametrize('field,value',[('choice',1),('tie',True),('timeout',True),
    ('neural_latency_ms',101.),('confidence_rate_gap_hz',11.)])
def test_any_original496_outcome_mutation_is_rejected(bank,tmp_path,field,value):
    bank['arrays'][field][495,40]=value;rewrite(bank)
    with pytest.raises(ValueError):loader.load_bank(bank['path'],tmp_path)


@pytest.mark.parametrize('field,value',[('neural_latency_ms',0.),('neural_latency_ms',np.inf),
                                      ('confidence_rate_gap_hz',0.),('confidence_rate_gap_hz',np.inf)])
def test_new_missing_decisions_cannot_carry_fabricated_neural_values(bank,tmp_path,field,value):
    # New view background rows are timeouts with both neural values missing.
    bank['arrays'][field][496,0]=value;rewrite(bank)
    with pytest.raises(ValueError,match='require missing'):loader.load_bank(bank['path'],tmp_path)


@pytest.mark.parametrize('change',('area','snn_identity','weight_binding','repeats','human_used','neural_trials'))
def test_changed_extension_identity_and_scope_rejected(bank,tmp_path,change):
    m=bank['manifest']
    if change=='area':m['views'][-1]['area_hz_s']=3.
    elif change=='snn_identity':m['views'][-1]['snn_case']='original'
    elif change=='weight_binding':m['components']['trained__p4']['snn_case_identity']['weight_hash']='different'
    elif change=='repeats':m['neural_repeats_per_image']=24
    elif change=='human_used':m['human_outcomes_used']=True
    elif change=='neural_trials':m['new_neural_trials']=1
    write(bank['path'],m)
    with pytest.raises(ValueError):loader.load_bank(bank['path'],tmp_path)


def test_replay_payload_digest_is_verified_even_when_arrays_differ_only_within_tolerance(bank,tmp_path):
    path=bank['replay']['outcomes']
    with np.load(path,allow_pickle=False) as f:a={field:f[field].copy() for field in FIELDS}
    a['neural_latency_ms'][0,40]+=1e-12
    np.savez(path,**a)
    with pytest.raises(ValueError,match='replay outcome'):loader.load_bank(bank['path'],tmp_path)


@pytest.mark.parametrize('field,source,dtype',[('choice',np.array([-1,0,3],np.int64),np.int16),
    ('neural_latency_ms',np.array([np.nan,50.,125.],np.float32),np.float64),
    ('tie',np.array([False,True]),np.bool_)])
def test_allowed_width_alignment_is_value_lossless(field,source,dtype):
    converted=builder.lossless_cast(field,source,dtype)
    assert converted.dtype==np.dtype(dtype)
    np.testing.assert_array_equal(converted.astype(source.dtype),source)


@pytest.mark.parametrize('field,source,dtype',[('choice',np.array([32768],np.int64),np.int16),
    ('choice',np.array([1.]),np.int16),('tie',np.array([1],np.int16),np.bool_),
    ('neural_latency_ms',np.array([np.inf]),np.float64),
    ('neural_latency_ms',np.array([2**53+1],np.int64),np.float64)])
def test_narrowing_type_confusion_and_rounding_rejected(field,source,dtype):
    with pytest.raises(ValueError):builder.lossless_cast(field,source,dtype)


def test_new_hypothesis_is_exactly_registered_before_derivation(tmp_path):
    path=tmp_path/'hypothesis.json';value=hypothesis(path)
    assert builder.check_hypothesis(path)==value
    for field,bad in [('configs',configurations()[:-1]),('code_sha256','different'),
                     ('human_outcomes_used_for_config_values',True),('independent_final_test',True)]:
        write(path,dict(value,**{field:bad}))
        with pytest.raises(ValueError):builder.check_hypothesis(path)


def normalized_function(module,name):
    node=ast.parse(inspect.getsource(getattr(module,name)))
    # Documentation can truthfully describe the added policy; execution must
    # preserve TRAIN partitions, refinement/acceptance and calibration logic.
    class Strings(ast.NodeTransformer):
        def visit_Constant(self,n):
            if isinstance(n.value,str):n.value='<text>'
            return n
    return ast.dump(Strings().visit(node),include_attributes=False)


def test_nested_selection_and_observer_review_remain_identical_to_parent():
    for name in ('slim','mean_scores','best_record','physical_shortlist','inner_splits','choose_inner'):
        assert normalized_function(fitter,name)==normalized_function(old_fitter,name),name
    for name in ('check_calibration','check_selection','source_predictions','curves','pattern_report'):
        assert normalized_function(reviewer,name)==normalized_function(old_reviewer,name),name
    assert fitter.CONFIDENCE==old_fitter.CONFIDENCE
    assert fitter.TIE_TOLERANCE==old_fitter.TIE_TOLERANCE==.001


def test_new_derivation_has_no_human_trial_loader_optimizer_or_neural_executor():
    tree=ast.parse(inspect.getsource(builder))
    calls=[n.func.id if isinstance(n.func,ast.Name) else n.func.attr
           for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,(ast.Name,ast.Attribute))]
    assert not {'load_rows','fit','run_native','simulate','submit','push','Popen','read_csv'}&set(calls)
    assert set(inspect.signature(builder.derive).parameters)=={'base_bank','hypothesis','output','seconds'}
    # The loader may load human observations only through its preserved base
    # loader, while pure view derivation receives neither humans nor targets.
    assert 'human_root' not in inspect.signature(builder.derive).parameters


def test_runtime_derivation_preserves_prefix_and_source_slots_without_human_or_neural_calls(tmp_path,monkeypatch):
    """Exercise the real extension assembler with tiny, explicitly fake I/O.

    The numerical rule already has independent tick-level tests. Here each
    source has two observed slots and eighteen padding slots: transport must
    retain exact paths/order, discard padding, and append precisely384views.
    """
    import behavioral.pilot.cohort as cohort
    import behavioral.research.fast_observation as observation
    names=models();components,views=metadata(names);physical={};jobs={};batches={}
    for index,name in enumerate(names):
        part=components[name];case=part['snn_case'];items=[];rows=[]
        for slot in range(2):
            item=dict(source_id=f'image-{slot}',noise_level=.68,label=slot,repeat=0)
            items.append(item);rows.append(dict(item,batch=index,slot=slot))
        batch=dict(index=index,items=items+[None]*18,setting=part['setting'],phase='screen')
        jobs.setdefault(case,dict(native_plan=dict(batches=[])))['native_plan']['batches'].append(batch)
        batches[index]=batch;physical[name]=rows
    rows_path=tmp_path/'rows.json';write(rows_path,physical)
    original=outcomes(496,2);original['choice'][:]=np.array([0,1])
    archive=tmp_path/'base.npz';np.savez(archive,**original)
    base=dict(task='3class',models=names,components=components,views=views,rows_per_model=2,
              physical_rows=str(rows_path),physical_rows_sha256=sha(rows_path),outcomes=str(archive),cohort_sha256='fake-cohort')
    base_path=tmp_path/'base.json';write(base_path,base)
    hyp=tmp_path/'hypothesis.json';hypothesis(hyp)
    activity=tmp_path/'activity.npz'
    np.savez_compressed(activity,pool_counts=np.zeros((20,3,30000),np.uint8),time_ms=np.arange(30000)*.1)
    class Inventory:
        def json(self,name):
            index=int(name.split('/')[2].split('_')[1])
            return dict(batches[index],artifacts={'activity.npz':'synthetic-activity-binding'})
        def bound(self,name,digest):
            assert name.endswith('/activity.npz') and digest=='synthetic-activity-binding'
            return activity
    source_calls=[];rule_calls=[];base_replay_calls=[]
    def checked(path,task):
        assert task=='3class';source_calls.append(path)
        return jobs[path],{},Inventory(),dict(proof=path,proof_sha256='synthetic-'+path)
    def readout(ordered,clock,configs,*,stimulus_on_ms):
        assert ordered=='fake-ordered' and len(clock)==30000
        assert configs==configurations() and stimulus_on_ms==50.
        rule_calls.append(True);values=outcomes(24,20)
        values['choice'][:]=np.arange(20)%3
        return values
    def replay(base,output,seconds):
        base_replay_calls.append(True);assert seconds==900
        return dict(new_neural_trials=0,new_optimized_calibrations=0)
    def forbidden(*a,**kw):raise AssertionError('Human loading, fitting or neural simulation forbidden')
    monkeypatch.setattr(cohort,'load_rows',forbidden)
    monkeypatch.setattr(observation,'fit',forbidden)
    monkeypatch.setattr(builder,'checked_source',checked)
    monkeypatch.setattr(builder,'replay_base',replay)
    monkeypatch.setattr(builder,'causal_rates',lambda counts:'fake-rates')
    monkeypatch.setattr(builder,'population_order',lambda rates:'fake-ordered')
    monkeypatch.setattr(builder,'evaluate_integral',readout)
    result=builder.derive(base_path,hyp,tmp_path/'derived')
    assert len(base_replay_calls)==1 and len(source_calls)==4 and len(rule_calls)==16
    assert result['new_neural_trials']==0 and result['human_outcomes_used'] is False
    assert result['neural_repeats_per_image']==1 and len(result['views'])==880
    assert result['views'][:496]==views and result['models']==names
    assert read(result['physical_rows'])==physical
    with np.load(result['outcomes'],allow_pickle=False) as f:
        for field in FIELDS:
            assert f[field].shape==(880,2) and f[field].dtype==original[field].dtype
            np.testing.assert_array_equal(f[field][:496],original[field])
        np.testing.assert_array_equal(f['choice'][496:],np.tile([0,1],(384,1)))
    # A source label changes without altering its native slot. The assembler
    # must reject it rather than silently relabel a retained native trajectory.
    batches[0]['items'][0]['label']=2
    with pytest.raises(ValueError,match='alignment'):
        builder.derive(base_path,hyp,tmp_path/'misaligned')
