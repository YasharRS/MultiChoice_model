"""Thin observer adapter mocks; recursive boundary has separate RAM coverage."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools import monitor_exploratory_intrinsic_wang_budget_runtime as monitor


def test_original_exploratory_plan_and_numerical_admission_are_reused_exactly():
    assert monitor.load_plan is monitor._pipeline.load_plan
    assert monitor.ADMISSION_SCRIPT==monitor._pipeline.ADMISSION_SCRIPT
    assert 'head_noninferiority_qualified=False' in monitor.ADMISSION_SCRIPT
    assert 'from tools import exploratory_intrinsic_wang' in monitor.ADMISSION_SCRIPT
    assert monitor._pipeline.MODE=='exploratory_verified_R3_fixed_head'


def test_reference_key_alias_is_only_in_resolver_transport_and_never_changes_plan(monkeypatch):
    captured={}
    expected={str(monitor.PIPELINE_SOURCE):monitor.PIPELINE_SHA256,str(monitor.RESOLVER_SOURCE):monitor.RESOLVER_SHA256,str(Path(monitor.__file__).resolve()):'a'*64}
    monkeypatch.setattr(monitor,'sha',lambda path:expected[str(Path(path).resolve())])
    class Resolver:
        def __call__(self,args,jobs):
            captured['jobs']=jobs
            self.last_resolution=dict(operational_storage_snapshot_boundaries=[dict(exact='typed inventories')])
            return {'immutable_preparation':'original_sha'}
    def clone(code,namespace,name):
        assert code is monitor._resolver.bindings.__code__
        assert namespace['source_paths'] is monitor.source_paths
        return Resolver()
    monkeypatch.setattr(monitor,'FunctionType',clone)
    reference=dict(path='C:/RAM/working.json',sha256='b'*64)
    jobs=[dict(working_reference=reference,deployment=dict(path='C:/RAM/deployment.json',sha256='c'*64))]
    before=deepcopy(jobs)
    result=monitor.bindings(SimpleNamespace(),jobs)
    assert result=={'immutable_preparation':'original_sha'} and jobs==before
    assert captured['jobs'][0]['bridge_lock'] is reference and captured['jobs'][0]['working_reference'] is reference
    assert monitor.bindings.last_resolution['transport_alias_only']
    assert monitor.bindings.last_resolution['exploratory_numerical_admission_unchanged']


@pytest.mark.parametrize('path',[monitor.PIPELINE_SOURCE,monitor.RESOLVER_SOURCE])
def test_changed_pipeline_or_resolver_rejects_before_any_action(monkeypatch,path):
    expected={str(monitor.PIPELINE_SOURCE):monitor.PIPELINE_SHA256,str(monitor.RESOLVER_SOURCE):monitor.RESOLVER_SHA256}
    monkeypatch.setattr(monitor,'sha',lambda value:'changed' if Path(value)==path else expected[str(value)])
    with pytest.raises(ValueError,match='Sealed exploratory'):
        monitor.bindings(SimpleNamespace(),[])


def test_run_changes_only_private_observer_binding_callback(monkeypatch):
    observed=[]
    monkeypatch.setattr(monitor._pipeline,'bindings',lambda *args:None)
    monkeypatch.setattr(monitor._pipeline,'run',lambda args:observed.append((args,monitor._pipeline.bindings)) or dict(mock_only=True))
    args=SimpleNamespace(no_actual_plan=True)
    assert monitor.run(args)==dict(mock_only=True)
    assert observed==[(args,monitor.bindings)]


def test_source_closure_contains_both_sealed_engines_and_all_budget_helpers():
    paths=monitor.source_paths(monitor.ROOT.parent/'Multichoice_goal38_approved_c119e37')
    assert all(path.is_file() for path in paths)
    assert {Path(monitor.__file__).resolve(),monitor.PIPELINE_SOURCE,monitor.RESOLVER_SOURCE,monitor._resolver.BUDGET_SOURCE}<=set(paths)
