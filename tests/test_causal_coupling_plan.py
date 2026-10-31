from types import SimpleNamespace
import ast,copy
import pytest
from decision.extended import ExtendedCircuit
from tools.prepare_causal_coupling import candidates,offline_execute
from tools.build_human_pilot import notebook_code
from tools.collect_robust_wang import controlled_coupling_scope


def test_registered_causal_comparison_uses_the_two_train_nominees_without_circuit_changes():
    names=['reference-global-temporal','new-balanced','new-memory']
    capsule=SimpleNamespace(cases={n:{} for n in names},locked_selection=dict(schema='locked_causal_train_selection_v1',
        test_used_for_selection=False,human_outcomes_used=False,selection={'3class':{n:{} for n in names}}))
    c=candidates(capsule,'3class')
    assert [r['evidence_case'] for r in c]==names and [r['id'] for r in c]==['coupling-0','coupling-1','coupling-2']
    assert all(ExtendedCircuit.from_dict(r['circuit'])==ExtendedCircuit() and r['gain']==8. and r['window_ms']==1000. for r in c)
    job=dict(controlled_coupling=True,controlled_coupling_design='causal_train_v1',recurrent_fitting=False,new_unique_intrinsic_parameter_points=0,native_plan=dict(candidates=c))
    assert controlled_coupling_scope(job)['global_gain_contrast_duration_fixed']
    wrong=copy.deepcopy(job);wrong['native_plan']['candidates'][1]['gain']=16.
    with pytest.raises(ValueError):controlled_coupling_scope(wrong)
    capsule.locked_selection['test_used_for_selection']=True
    with pytest.raises(ValueError):candidates(capsule,'3class')


def test_offline_bootstrap_checks_actual_gpu_and_runtime_before_network_independent_install():
    _,code=notebook_code();new=offline_execute(code);ast.parse(new)
    assert '--no-index' in new and '--find-links' in new and 'CODE / "wheelhouse"' in new
    assert new.index('_driver=subprocess.run')<new.index('"-m", "pip"')
    assert 'torch.cuda.is_available' not in new
    assert 'No actual NVIDIA GPU; no CPU fallback' in new and 'JOB["offline_environment"]["python_versions"]' in new
