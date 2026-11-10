"""Runtime-only repair must not change scoring, Ax or scientific registration."""
import pytest
from tools import run_goal37_recurrence_runtime as runtime


@pytest.mark.parametrize("module,original,expected", [
    (runtime.BUILDER, "numerical", "cpu_validation"),
    ("score_goal37_recurrence_point", "numerical", "numerical"),
    ("review_goal37_recurrence_point", "numerical", "numerical"),
    ("goal37_recurrence_optimizer", "ax", "ax"),
    ("run_goal37_recurrence_native", "api", "api"),
])
def test_only_preparation_uses_existing_neural_CPU_environment(monkeypatch, module, original, expected):
    obj = object.__new__(runtime.RuntimeLoop)
    obj.runtime_registration = "test-only"
    monkeypatch.setattr(runtime, "validate", lambda path: {})
    monkeypatch.setattr(runtime, "environment", lambda: runtime.EXPECTED)
    monkeypatch.setattr(runtime.retained.Loop, "step", lambda self, key, program, args, **kw: (program, kw))
    program, options = obj.step("step", module, [], interpreter=original, outputs=[])
    assert program == module and options["interpreter"] == expected


def test_wrong_preparation_interpreter_fails_closed(monkeypatch):
    obj = object.__new__(runtime.RuntimeLoop)
    obj.runtime_registration = "test-only"
    monkeypatch.setattr(runtime, "validate", lambda path: {})
    with pytest.raises(ValueError, match="interpreter contract"):
        obj.step("step", runtime.BUILDER, [], interpreter="ax")
