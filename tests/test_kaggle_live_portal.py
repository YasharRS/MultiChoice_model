from unittest.mock import Mock
from tools import kaggle_live_portal as service
import pytest


def test_start_reuses_the_running_autonomous_portal(tmp_path,monkeypatch):
    monkeypatch.setattr(service,"ROOT",tmp_path/"repo")
    monkeypatch.setattr(service,"status",lambda port:dict(running=True,service="kaggle_parallel_live",automatic=True))
    spawn=Mock();monkeypatch.setattr(service.subprocess,"Popen",spawn)
    assert service.start()["automatic"] is True
    spawn.assert_not_called()


def test_occupied_unrelated_port_is_never_replaced(tmp_path,monkeypatch):
    monkeypatch.setattr(service,"ROOT",tmp_path/"repo")
    monkeypatch.setattr(service,"status",lambda port:dict(running=True,service="other"))
    spawn=Mock();monkeypatch.setattr(service.subprocess,"Popen",spawn)
    with pytest.raises(RuntimeError,match="different portal"):service.start()
    spawn.assert_not_called()


def test_start_launches_a_detached_source_backed_server_once(tmp_path,monkeypatch):
    root=tmp_path/"repo";root.mkdir()
    monkeypatch.setattr(service,"ROOT",root)
    results=iter([dict(running=False),dict(running=True,service="kaggle_parallel_live",automatic=True)])
    monkeypatch.setattr(service,"status",lambda port:next(results))
    child=Mock(pid=987);spawn=Mock(return_value=child)
    monkeypatch.setattr(service.subprocess,"Popen",spawn)
    assert service.start()["pid"]==987
    args=spawn.call_args.args[0]
    assert "tools.kaggle_research_portal" in args and "--interval" in args and "--parallel" in args
    assert spawn.call_args.kwargs["stdin"]==service.subprocess.DEVNULL
    assert spawn.call_count==1
