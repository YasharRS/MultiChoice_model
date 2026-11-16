"""Read-only account inventory from the official CLI, without guessed versions."""
import csv
from datetime import datetime
import io
from types import SimpleNamespace

import pytest

from tools import kaggle_portal_cli as cli


FIELDS = ["ref", "title", "author", "lastRunTime", "totalVotes"]
STAMP = "2026-11-11 17:20:00+00:00"


def inventory_csv(rows, fields=FIELDS):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(fields)
    writer.writerows(rows)
    return stream.getvalue()


def read(monkeypatch, output):
    calls = []
    monkeypatch.setattr(cli, "_invoke", lambda *args: calls.append(args) or output)
    value = cli.read_inventory("account", "isolated-profile")
    assert calls == [("inventory", "account", "isolated-profile")]
    datetime.fromisoformat(value["checked_at"])
    assert value["source"] == "official_kaggle_cli_inventory"
    assert value["scope"] == "recent_owned_notebooks"
    return value


def test_inventory_command_is_fixed_bounded_and_uses_private_child_environment(monkeypatch):
    environment = {"KAGGLE_API_TOKEN": "assigned-credential", "KAGGLE_CONFIG_DIR": "assigned-directory"}
    calls = []
    monkeypatch.setattr(cli, "isolated_environment", lambda account, profile: environment)
    monkeypatch.setattr(cli.subprocess, "run", lambda args, **kwargs: calls.append((args, kwargs)) or
                        SimpleNamespace(returncode=0, stdout="Not found\n", stderr=""))
    assert cli._invoke("inventory", "account", "profile") == "Not found\n"
    args, options = calls[0]
    assert args == [cli.sys.executable, "-B", "-c", cli._CLI_BOOTSTRAP,
                    "kernels", "list", "--mine", "--sort-by", "dateRun", "--page-size", "10", "--csv"]
    assert options["env"] is environment and options["shell"] is False
    assert options["timeout"] == 20 and options["capture_output"] is True
    assert options["cwd"] == cli._ROOT


@pytest.mark.parametrize("command,ref", [("push", None), ("delete", None), ("inventory", "account/run")])
def test_inventory_whitelist_cannot_be_used_for_other_commands(monkeypatch, command, ref):
    monkeypatch.setattr(cli, "isolated_environment", lambda *args: pytest.fail("Credentials must not be read"))
    with pytest.raises(ValueError, match="Only portal"):
        cli._invoke(command, "account", "profile", ref)


def test_inventory_handles_cli_notices_quoted_multiline_titles_and_no_exact_version(monkeypatch):
    output = "Warning: CLI is newer than server\nNext Page Token = opaque-page-token\n" + inventory_csv([
        ["account/run", "Choice, model\nprogress", "display author", STAMP, "7"],
        ["ACCOUNT/new-run", "Other", "display author", "None", "0"],
    ])
    result = read(monkeypatch, output)
    assert result["status"] == "available" and result["limit"] == 10 and result["sort_by"] == "dateRun"
    assert result["kernels"] == [
        dict(ref="account/run", title="Choice, model progress", last_run_time=STAMP, version=None),
        dict(ref="ACCOUNT/new-run", title="Other", last_run_time=None, version=None),
    ]
    assert "opaque-page-token" not in repr(result)
    assert all("status" not in row for row in result["kernels"])


def test_inventory_skips_kaggle_private_placeholder_without_losing_owned_notebooks(monkeypatch):
    result = read(monkeypatch, inventory_csv([
        ["account/first", "First", "account", STAMP, 0],
        ["", "[Private Notebook]", "", "2010-04-01 00:00:00", 0],
        ["account/second", "Second", "account", STAMP, 0],
    ]))
    assert result["status"] == "available"
    assert [row["ref"] for row in result["kernels"]] == ["account/first", "account/second"]


@pytest.mark.parametrize("output", ["Not found\n", "Warning: no notebooks\nNot found\n", inventory_csv([])])
def test_empty_inventory_is_a_successful_read(monkeypatch, output):
    result = read(monkeypatch, output)
    assert result["status"] == "available" and result["kernels"] == []


@pytest.mark.parametrize("rows", [
    [["another/run", "Wrong account", "another", STAMP, 0]],
    [["", "[Private Notebook]", "", STAMP, 0]],
    [["account/../../outside", "Invalid ref", "account", STAMP, 0]],
    [["https://www.kaggle.com/code/account/run", "URL ref", "account", STAMP, 0]],
    [["account/run", "Wrong date", "account", "not a date", 0]],
    [["account/run", "Invalid date", "account", "2026-99-11 17:20:00+00:00", 0]],
    [["account/run", "Date only", "account", "2026-11-11", 0]],
    [["account/run", "Short row", "account", STAMP]],
    [["account/run", "Extra cell", "account", STAMP, 0, "extra"]],
    [["account/run", "First", "account", STAMP, 0], ["ACCOUNT/RUN", "Duplicate", "account", STAMP, 0]],
])
def test_inventory_rejects_untrusted_rows_without_publishing_partial_results(monkeypatch, rows):
    result = read(monkeypatch, inventory_csv(rows))
    assert result["status"] == "unavailable" and result["kernels"] == []
    assert result["error"]


@pytest.mark.parametrize("output", [
    "", "Next Page Token = only-notice", "Warning: only-notice",
    "ref,title,ref,lastRunTime\naccount/run,Title,account/run," + STAMP,
    "ref,title\naccount/run,Title",
    'ref,title,lastRunTime\naccount/run,"unterminated,' + STAMP,
])
def test_inventory_rejects_incomplete_csv_and_ambiguous_columns(monkeypatch, output):
    result = read(monkeypatch, output)
    assert result["status"] == "unavailable" and result["kernels"] == []


@pytest.mark.parametrize("count,expected", [(10, "available"), (11, "unavailable")])
def test_inventory_enforces_limit_even_if_cli_returns_more(monkeypatch, count, expected):
    result = read(monkeypatch, inventory_csv([
        ["account/run-" + str(i), "Notebook", "account", STAMP, 0] for i in range(count)
    ]))
    assert result["status"] == expected
    assert len(result["kernels"]) == (10 if expected == "available" else 0)


def test_inventory_sanitizes_selected_titles_and_discards_unselected_metadata(monkeypatch):
    result = read(monkeypatch, inventory_csv([
        ["account/run", "Notebook token=KGAT_do_not_publish " + "x" * 400,
         "ignored author credential", STAMP, "ignored votes credential"],
    ]))
    title = result["kernels"][0]["title"]
    assert len(title) <= 300 and "KGAT_do_not_publish" not in title
    assert "ignored author credential" not in repr(result)
    assert "ignored votes credential" not in repr(result)


def test_failed_cli_inventory_redacts_assigned_credential(monkeypatch):
    secret = "assigned-private-value"
    monkeypatch.setattr(cli, "isolated_environment", lambda *args: {"KAGGLE_API_TOKEN": secret})
    monkeypatch.setattr(cli.subprocess, "run", lambda *args, **kwargs:
                        SimpleNamespace(returncode=1, stdout="", stderr="Cannot authenticate: " + secret))
    result = cli.read_inventory("account", "profile")
    assert result["status"] == "unavailable" and result["kernels"] == []
    assert secret not in repr(result)
    assert "credential omitted" in result["error"]
