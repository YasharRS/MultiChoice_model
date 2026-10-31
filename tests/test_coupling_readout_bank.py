import copy
import pytest
from tools.build_coupling_readout_bank import assert_matched,readout_specs,matched_views
from tools.collect_robust_wang import controlled_coupling_scope
from tools.prepare_coupling_ablation import candidates


def test_matched_stimuli_do_not_confuse_native_batch_or_candidate_with_repeats():
    a=[dict(phase='intrinsic_search',source_id='cow/a',noise_level=.68,repeat=0,slot=3,label=0,batch=2)]
    b=[dict(a[0],batch=14)]
    assert len(assert_matched({'a':a,'b':b}))==1
    for field,value in [('slot',4),('label',1),('noise_level',.74),('repeat',1)]:
        with pytest.raises(ValueError):assert_matched({'a':a,'b':[dict(b[0],**{field:value})]})
    with pytest.raises(ValueError):assert_matched({'a':a+a})


def test_coupling_scope_comes_from_actual_circuit_values_not_worker_template_labels():
    job=dict(controlled_coupling=True,recurrent_fitting=False,new_unique_intrinsic_parameter_points=0,
        native_plan=dict(candidates=candidates('3class')))
    assert controlled_coupling_scope(job)['intrinsic_optimization_performed'] is False
    bad=copy.deepcopy(job);bad['native_plan']['candidates'][1]['circuit']['tau_nmda_ms']=150.
    with pytest.raises(ValueError):controlled_coupling_scope(bad)
    with pytest.raises(ValueError):controlled_coupling_scope(dict(job,recurrent_fitting=True))


def test_same_registered_readout_families_are_retained_for_all_input_candidates():
    for task,h in [('3class',20.),('4class',30.)]:
        specs=readout_specs(task)
        assert len(specs)==13 and len({s['id'] for s in specs})==13
        assert specs[0]['threshold_hz']==h and specs[0]['gate_fraction']==.75
        assert {s['dwell_ms'] for s in specs[1:]}=={50.,100.}


def test_physical_candidates_have_unique_view_ids_and_bind_actual_mapping_identity():
    specs=readout_specs('3class');rows={name:[dict(setting=dict(id=name,mapping_sha256='locked-'+name))] for name in ('a','b')}
    views=matched_views(['a','b'],rows,specs)
    assert len({v['id'] for v in views})==26
    assert all(v['setting']['mapping_sha256']=='locked-'+v['physical_candidate'] for v in views)
    rows['a'].append(dict(setting=dict(id='a',mapping_sha256='changed')))
    with pytest.raises(ValueError):matched_views(['a','b'],rows,specs)
