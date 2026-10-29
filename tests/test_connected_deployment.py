"""Connected deployments must never silently launch an empty class population."""
import ast
import pytest

from tools.build_connected_wang_jobs import notebook_sources
from tools.kaggle_parallel_vision import preflight_one, submit_one


def test_connected_bootstrap_uses_full_spiking_bridge_and_preserves_output_reserve():
    bootstrap,execute=notebook_sources()
    ast.parse(bootstrap);ast.parse(execute)
    assert 'WORKING / "connected_outputs"' in bootstrap
    assert "from bridge.runner import run_connected" in execute
    assert 'stim_off_ms=550' in execute
    assert 'validation_evidence/timed' in execute
    assert 'DEADLINE-295' in execute
    assert 'connected_wang_outputs.zip' in execute
    assert "run_pilot" not in execute


def test_known_empty_population_is_rejected_before_any_sdk_or_account_access(tmp_path):
    job=dict(stage="vision_wang_bridge",scientific_preflight=dict(eligible=False,missing_classes=["cow"]))
    for function in (preflight_one,submit_one):
        with pytest.raises(RuntimeError,match="Scientific preflight stop"):
            function(job,{},tmp_path/"state.json")
