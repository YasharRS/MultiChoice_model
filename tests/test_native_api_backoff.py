import json
from pathlib import Path
from types import ModuleType,SimpleNamespace
import sys
import pytest
from tools.native_api_backoff import Gate,retry_seconds,install
from tools.monitor_native_wang_backoff_runtime import guarded_arguments,GATE_SOURCE


@pytest.fixture
def gate(tmp_path):
    time=[100.]
    def sleep(seconds):time[0]+=seconds
    return Gate(tmp_path/'gate.json',interval=1.5,clock=lambda:time[0],sleep=sleep)


def test_pacing_and_server_cooldown_share_one_state(gate):
    gate.reserve();assert gate.read()['api_calls']==1
    gate.postpone(10);gate.reserve()
    assert gate.clock()==110 and gate.read()['api_calls']==2
    gate.reserve();assert gate.clock()==111.5
    second=Gate(gate.path,clock=gate.clock,sleep=gate.sleep)
    second.postpone(30);assert gate.delay()==30
    gate.postpone(1);assert gate.delay()==30


@pytest.mark.parametrize('delay',[None,-1,True,86401])
def test_bad_delay_never_writes(gate,delay):
    with pytest.raises(ValueError):gate.postpone(delay)
    assert not gate.path.exists()


def test_only_the_exact_API_observe_command_is_wrapped(tmp_path):
    old=['python.exe','-B','-m','tools.deploy_wang_accuracy_dt','observe','with spaces/deployment.json']
    new=guarded_arguments(old,tmp_path/'gate.json')
    assert new[-2:]==old[-2:] and str(GATE_SOURCE) in new and '--' in new
    for other in [['python.exe','-B','fit.py'],old[:4]+['submit','deployment.json']]:
        assert guarded_arguments(other,tmp_path/'gate.json')==other


@pytest.fixture
def sdk(monkeypatch):
    parent=ModuleType('kagglesdk');child=ModuleType('kagglesdk.kaggle_http_client')
    child.KaggleHttpClient=type('KaggleHttpClient',(),{'call':lambda *a,**k:None})
    parent.kaggle_http_client=child
    monkeypatch.setitem(sys.modules,'kagglesdk',parent)
    monkeypatch.setitem(sys.modules,'kagglesdk.kaggle_http_client',child)
    return child


def test_HTTP429_is_rethrown_and_blocks_future_calls(gate,monkeypatch,sdk):
    failure=RuntimeError('rate limited')
    failure.response=SimpleNamespace(status_code=429,headers={'Retry-After':'17'})
    observed=[]
    def original(client,*args,**kwargs):observed.append((args,kwargs));raise failure
    monkeypatch.setattr(sdk.KaggleHttpClient,'call',original)
    install(gate);secret_object=object()
    with pytest.raises(RuntimeError) as caught:sdk.KaggleHttpClient.call(object(),'service','method',secret_object)
    assert caught.value is failure and observed[0][0][-1] is secret_object
    assert gate.delay()==17 and gate.read()['http429_count']==1
    assert 'service' not in gate.path.read_text() and 'secret' not in gate.path.read_text()


def test_success_and_other_errors_are_unchanged(gate,monkeypatch,sdk):
    sentinel=object()
    monkeypatch.setattr(sdk.KaggleHttpClient,'call',lambda *a,**k:sentinel)
    install(gate);assert sdk.KaggleHttpClient.call(object(),'s','m') is sentinel
    assert gate.delay()==0


@pytest.mark.parametrize('header,expected',[('5',5),('0',0),('-2',0),(None,60),('invalid',60)])
def test_retry_after_parsing(header,expected):assert retry_seconds(header,0)==expected
