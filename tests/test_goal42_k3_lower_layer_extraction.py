import ast

import pytest

from tools import build_goal42_k3_lower_layer_extraction as builder
from tools import review_goal42_k3_lower_layer_extraction as reviewer


def test_worker_holds_all_forwards_after_five_until_the_exact_gate():
    worker = builder.worker_source()
    main = next(node for node in ast.parse(worker).body if isinstance(node, ast.Try))
    replay = next(node for node in main.body if isinstance(node, ast.For)
                  and ast.unparse(node.iter) == "FIXTURE['rows']")
    assert ast.unparse(replay.body[0].test) == "report['forwards_completed'] >= 5"
    assert ast.unparse(replay.body[0].body[0].value.args[0]) == "report['canary_passed']"
    gate = next(node for node in replay.body if isinstance(node, ast.If)
                and ast.unparse(node.test) == "report['forwards_completed'] == 5")
    lines = [ast.unparse(node) for node in gate.body]
    assert lines.index("gate_tmp.replace(gate)") < lines.index("report['canary_passed'] = True")
    assert "get_task('3class')" in ast.unparse(main)
    assert "report['forwards_completed'] == 420" in ast.unparse(main)


def gate_fixture():
    indexes = [60, 226, 367, 88, 204]
    expected = [dict(index=i, expected_conv3={"regional_sum": f"r{i}", "global_sum": f"g{i}"}) for i in indexes]
    rows = [dict(index=i, exact_conv3=True, observed_conv3=fixture["expected_conv3"].copy())
            for i, fixture in zip(indexes, expected, strict=True)]
    job = dict(kernel_slug="account/run", fixture_sha256="fixture")
    fixture = dict(rows=expected, gate_indices=indexes)
    report = dict(rows=rows, runtime={}, canary_passed=True, canary_gate_sha256="hash", elapsed_seconds=11.)
    gate = dict(status="verified_exact_cuda_canary", ref="account/run", version_number=1, fixture_sha256="fixture",
                forwards_completed=5, indices=indexes, rows=rows, runtime={}, elapsed_seconds=3.)
    return gate, report, fixture, job


def test_independent_gate_rejects_a_failed_or_missing_parity_row():
    gate, report, fixture, job = gate_fixture()
    reviewer.review_gate(gate, report, fixture, "hash", job)
    gate["rows"][3]["exact_conv3"] = False
    with pytest.raises(ValueError, match="five-image parity"):
        reviewer.review_gate(gate, report, fixture, "hash", job)


def test_independent_gate_rejects_changed_conv3_digest_or_gate_after_final_report():
    gate, report, fixture, job = gate_fixture()
    gate["rows"][1]["observed_conv3"]["regional_sum"] = "unexpected"
    with pytest.raises(ValueError, match="five-image parity"):
        reviewer.review_gate(gate, report, fixture, "hash", job)
    gate, report, fixture, job = gate_fixture()
    gate["elapsed_seconds"] = report["elapsed_seconds"] + 1.
    with pytest.raises(ValueError, match="five-image parity"):
        reviewer.review_gate(gate, report, fixture, "hash", job)
