"""Read current Kaggle notebook status and quota in the terminal."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import os
from pathlib import Path
import sys
import time

from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from tools.kaggle_account_quota import account_profiles
from tools.kaggle_live_sources import ACTIVE, OfficialSources
from tools.kaggle_parallel_monitor import entries
from tools.kaggle_parallel_vision import registered_profiles, safe_message


ROOT = Path(__file__).resolve().parents[1]
RECENT_PER_ACCOUNT = 3
POLL_STEP = 0.5
PROFILE_REFRESH = 5.0
INITIAL_WAIT = 60.0
STATUS_COLORS = {
    "RUNNING": "bold bright_green",
    "QUEUED": "bold bright_cyan",
    "CANCEL_REQUESTED": "yellow",
    "ERROR": "bold bright_red",
    "READ ERROR": "bold yellow",
    "STALE": "yellow",
    "WAITING": "dim",
    "CANCEL_ACKNOWLEDGED": "dim",
    "COMPLETE": "bright_green",
}
STATUS_LABEL = {
    "CANCEL_REQUESTED": "CANCELLING",
    "CANCEL_ACKNOWLEDGED": "CANCELLED",
    "ERROR": "FAILED",
}
OVERVIEW_ORDER = ("RUNNING", "QUEUED", "CANCEL_REQUESTED", "READ ERROR", "STALE", "ERROR")
VIEWS = ("Overview", "Recent runs", "Accounts")


@dataclass(frozen=True)
class RunRow:
    ref: str
    status: str
    checked: int | None
    detail: str
    last_run: str = ""


def age_seconds(stamp, now):
    try:
        return max(0, int((now - datetime.fromisoformat(stamp)).total_seconds()))
    except (TypeError, ValueError):
        return None


def time_label(seconds):
    if seconds is None:
        return "—"
    if seconds < 60:
        return f"{seconds}s ago"
    if seconds < 3600:
        return f"{seconds // 60}m ago"
    if seconds < 86400:
        return f"{seconds // 3600}h ago"
    return f"{seconds // 86400}d ago"


def error_text(value):
    message = " ".join(safe_message(value.get("error") or "Unknown read error").split())
    if "does not match assigned account" in message:
        return "Credential does not match this account"
    return message


def alert_text(message, width):
    line = Text(message, style="yellow", no_wrap=True, overflow="ellipsis")
    line.truncate(width, overflow="ellipsis")
    return line


def page_slice(items, page, size):
    if size is None:
        return items, 0, 1
    count = max(1, (len(items) + size - 1) // size)
    page %= count
    return items[page * size:(page + 1) * size], page, count


def load_assignments():
    profiles = registered_profiles()
    assignments = account_profiles(profiles)
    for profile in profiles:
        if profile not in assignments.values():
            assignments[profile] = profile
    return assignments


class Dashboard:
    def __init__(self, assignments=None, root=ROOT):
        self.follow_profiles = assignments is None
        self.assignments = load_assignments() if self.follow_profiles else dict(assignments)
        self.profile_error = ""
        self.profiles_due = time.monotonic() + PROFILE_REFRESH
        self.root = root
        self.source = OfficialSources()
        self.manifest_jobs = {}
        self.manifest_error = ""
        self.manifests_due = 0.0
        self.tracked = {}
        self.recently_finished = {}
        self.last_good = {kind: {} for kind in ("inventory", "quota", "status")}

    def update(self):
        tick = time.monotonic()
        if self.follow_profiles and tick >= self.profiles_due:
            self.profiles_due = tick + PROFILE_REFRESH
            try:
                assignments = load_assignments()
                if assignments != self.assignments:
                    self.assignments = assignments
                    self.manifests_due = 0.0
                    for jobs in (self.manifest_jobs, self.tracked):
                        for ref, job in list(jobs.items()):
                            if assignments.get(job["account"]) != job["profile"]:
                                del jobs[ref]
                    self.recently_finished = {
                        ref: expires for ref, expires in self.recently_finished.items()
                        if ref.split("/", 1)[0] in assignments
                    }
                    for kind, values in self.last_good.items():
                        for key in list(values):
                            owner = key.split("/", 1)[0] if kind == "status" else key
                            if owner not in assignments:
                                del values[key]
                self.profile_error = ""
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
                self.profile_error = safe_message(type(exc).__name__)
        if tick >= self.manifests_due:
            self.manifests_due = tick + 60
            try:
                _, selected = entries(self.root)
                self.manifest_jobs = {
                    entry["job"]["kernel_slug"]: entry["job"] for entry in selected
                    if entry["saved"].get("version_number")
                    and self.assignments.get(entry["job"]["account"]) == entry["job"]["profile"]
                }
                self.manifest_error = ""
            except ValueError as exc:
                self.manifest_error = safe_message(exc)
        self.recently_finished = {
            ref: expires for ref, expires in self.recently_finished.items() if tick < expires
        }
        jobs = {**self.manifest_jobs, **self.tracked}
        snapshot = self.source.snapshot(self.assignments, jobs.values())
        for kind, last_good in self.last_good.items():
            # A removed account may still have a completed read in the source cache.
            snapshot[kind] = {
                key: value for key, value in snapshot[kind].items()
                if (key.split("/", 1)[0] if kind == "status" else key) in self.assignments
            }
            last_good.update(
                (key, value) for key, value in snapshot[kind].items()
                if value.get("status") == "available"
            )
        for ref, value in snapshot["status"].items():
            if value.get("status") != "available":
                continue
            if value.get("latest_status") in ACTIVE:
                self.recently_finished.pop(ref, None)
                owner = value["account"]
                self.tracked[ref] = dict(account=owner, profile=self.assignments[owner], kernel_slug=ref)
            elif self.tracked.pop(ref, None) is not None:
                self.recently_finished[ref] = tick + 120
        return snapshot

    def visible_refs(self):
        refs = dict.fromkeys((*self.manifest_jobs, *self.tracked, *self.recently_finished))
        for inventory in self.last_good["inventory"].values():
            for kernel in inventory.get("kernels", [])[:RECENT_PER_ACCOUNT]:
                refs.setdefault(kernel["ref"], None)
        return refs

    def account_rows(self, snapshot):
        rows = []
        for owner in self.assignments:
            inventory = snapshot["inventory"].get(owner, {})
            quota = snapshot["quota"].get(owner, {})
            saved_inventory = self.last_good["inventory"].get(owner, {})
            saved_quota = self.last_good["quota"].get(owner, {})
            errors = {
                label: error_text(value) for label, value in (("Inventory", inventory), ("Quota", quota))
                if value.get("status") == "unavailable"
            }
            note = (
                next(iter(errors.values())) if len(set(errors.values())) == 1
                else " | ".join(f"{label}: {error}" for label, error in errors.items())
            )
            notebooks = str(len(saved_inventory["kernels"])) if saved_inventory else "—"
            remaining = saved_quota.get("remaining_hours")
            quota_label = f"{remaining:.2f} h" if remaining is not None else "—"
            if inventory.get("status") == "unavailable" and saved_inventory:
                notebooks += " saved"
            if quota.get("status") == "unavailable":
                quota_label = f"{quota_label} saved" if remaining is not None else "—"
            health = "Read error" if errors else "OK" if inventory and quota else "Checking"
            rows.append((owner, health, notebooks, quota_label, note))
        return rows

    def run_rows(self, snapshot, now):
        inventory = {
            row["ref"]: row.get("last_run_time") or ""
            for source in self.last_good["inventory"].values()
            for row in source.get("kernels", ())
        }
        rows = []
        for ref in self.visible_refs():
            status = snapshot["status"].get(ref, {})
            last_good = self.last_good["status"].get(ref, {})
            checked = age_seconds(last_good.get("checked_at"), now)
            name, detail = "WAITING", ""
            if status.get("status") == "unavailable":
                name, detail = "READ ERROR", error_text(status)
                if last_good:
                    previous = last_good["latest_status"]
                    detail = f"Last {STATUS_LABEL.get(previous, previous)} · {detail}"
            elif last_good:
                name = last_good["latest_status"]
                if checked is not None and checked >= 65:
                    name, detail = "STALE", f"Last {STATUS_LABEL.get(name, name)}"
            rows.append(RunRow(ref, name, checked, detail, inventory.get(ref, "")))
        return rows

    def render(self, snapshot, *, view=None, page=0, width=80, height=None, timed_out=False):
        rows = self.run_rows(snapshot, datetime.now(timezone.utc))
        accounts = self.account_rows(snapshot)
        counts = Counter(row.status for row in rows)
        last_check = min((row.checked for row in rows if row.checked is not None), default=None)
        problems = [row for row in accounts if row[1] == "Read error"]
        summary = Text.assemble(
            (f"{counts['RUNNING']} running", "bold bright_green"),
            "    ",
            (f"{counts['QUEUED']} queued", "bold bright_cyan"),
            "    ",
            (f"{counts['COMPLETE']} complete", "green"),
            "    ",
            (f"{counts['ERROR']} failed", "bold bright_red" if counts["ERROR"] else "dim"),
        )
        summary.no_wrap = True
        summary.overflow = "ellipsis"
        update = f"Last successful status check {time_label(last_check)}" if last_check is not None else "Waiting for a successful status check"
        if snapshot["pending"]:
            update += "  ·  Refreshing"
        header = Panel(
            Group(summary, Text(update, style="dim", no_wrap=True, overflow="ellipsis")),
            title="Kaggle Live Dashboard", title_align="left", border_style="bright_cyan",
        )

        notices = []
        if self.profile_error:
            notices.append(alert_text(f"Account list: {self.profile_error} · Keeping the last readable list; retrying automatically", width))
        if problems:
            first = problems[0]
            other = f" (+{len(problems) - 1} more)" if len(problems) > 1 else ""
            notices.append(alert_text(f"Account issue: {first[0]}{other} · {first[4]}", width))
        if self.manifest_error:
            notices.append(alert_text(f"Project list: {self.manifest_error}", width))
        if timed_out:
            notices.append(alert_text("Some initial reads are still pending.", width))

        order = {status: idx for idx, status in enumerate(OVERVIEW_ORDER)}
        overview = sorted(
            (row for row in rows if row.status in ACTIVE or row.status in {"READ ERROR", "STALE"}
             or row.ref in self.recently_finished),
            key=lambda row: (order.get(row.status, len(order)), row.ref),
        )
        recent = sorted(rows, key=lambda row: (row.ref in self.recently_finished, row.last_run, row.ref), reverse=True)
        if snapshot["pending"] and (not rows or all(row.status == "WAITING" for row in rows)):
            empty = "Checking Kaggle for live runs…"
        elif counts["WAITING"]:
            empty = f"No active runs confirmed · {counts['WAITING']} awaiting a status check"
        elif not rows:
            empty = "No notebooks found in the monitored set"
        else:
            empty = "No active runs found in the monitored set"

        if view is None:
            return Group(header, *notices, run_table("Live activity", overview, empty),
                         run_table("Recent runs", recent, "No notebook status to display"),
                         account_table(accounts))

        navigation = Text("  ").join(
            Text(f" {i + 1} {name} ", style="bold black on bright_cyan" if i == view else "dim")
            for i, name in enumerate(VIEWS)
        )
        size = max(1, height - len(notices) - 11) if height is not None else None
        if view == 2:
            visible, current, pages = page_slice(accounts, page, size)
            body = account_table(visible)
        else:
            visible, current, pages = page_slice(overview if view == 0 else recent, page, size)
            body = run_table("Live activity" if view == 0 else "Recent runs", visible,
                             empty if view == 0 else "No notebook status to display")
        shortcuts = f"Page {current + 1}/{pages}  ·  Tab next / P previous  ·  Q quit" if pages > 1 else "Q or Ctrl+C quit"
        source = f"Auto update · {len(self.assignments)} accounts · Accounts 5s / Status 30s / GPU quota 120s"
        return Group(header, navigation, *notices, body,
                     Text(source, style="dim", no_wrap=True, overflow="ellipsis"),
                     Text(shortcuts, style="dim", no_wrap=True, overflow="ellipsis"))


def run_table(title, rows, empty):
    if not rows:
        return Panel(Text(empty, style="dim"), title=title, title_align="left", border_style="grey50")
    table = Table(box=None, header_style="bold dim", pad_edge=False, expand=True)
    table.add_column("Status", width=11, no_wrap=True)
    table.add_column("Account", width=13, no_wrap=True)
    table.add_column("Notebook", ratio=4, no_wrap=True, overflow="ellipsis")
    table.add_column("Checked", width=8, no_wrap=True, justify="right")
    if any(row.detail for row in rows):
        table.add_column("Detail", min_width=12, ratio=2, no_wrap=True, overflow="ellipsis")
    for row in rows:
        owner, slug = row.ref.split("/", 1)
        cells = [
            Text(STATUS_LABEL.get(row.status, row.status), style=STATUS_COLORS.get(row.status, "")),
            Text(owner, overflow="ellipsis"),
            Text(slug, style=f"link https://www.kaggle.com/code/{row.ref}"),
            time_label(row.checked),
        ]
        if len(table.columns) == 5:
            cells.append(Text(row.detail, style="yellow"))
        table.add_row(*cells)
    return Panel(table, title=title, title_align="left", border_style="grey50")


def account_table(rows):
    table = Table(box=None, header_style="bold dim", pad_edge=False, expand=True)
    table.add_column("Account", width=14, no_wrap=True, overflow="ellipsis")
    table.add_column("Health", width=10, no_wrap=True)
    table.add_column("Notebooks", width=9, justify="right", no_wrap=True)
    table.add_column("GPU left", width=13, justify="right", no_wrap=True)
    table.add_column("Detail", ratio=1, no_wrap=True, overflow="ellipsis")
    for owner, health, notebooks, quota, detail in rows:
        color = {"OK": "green", "Checking": "dim", "Read error": "yellow"}[health]
        table.add_row(Text(owner), Text(health, style=color), notebooks, quota, Text(detail, style=color))
    return Panel(table, title="Kagitch accounts · Kaggle GPU allowance", title_align="left", border_style="grey50")


def dashboard_console(plain):
    interactive = not plain and sys.stdin.isatty() and sys.stdout.isatty()
    options = dict(safe_box=True, highlight=False, no_color=not interactive)
    if interactive and os.name == "nt":
        # Windows console handles remain interactive when the caller inherited TERM=dumb.
        # Give Rich the dashboard's terminal settings without changing the parent environment.
        environment = os.environ.copy()
        if environment.get("TERM", "").lower() in {"dumb", "unknown"}:
            environment.pop("TERM")
        return Console(force_terminal=True, force_interactive=True, _environ=environment, **options)
    return Console(force_terminal=None if interactive else False, **options)


def live_view(dashboard, console):
    page = 0
    view = 0
    if os.name == "nt":
        import msvcrt

    with Live(console=console, screen=not console.legacy_windows, auto_refresh=False,
              vertical_overflow="crop") as live:
        while True:
            if os.name == "nt" and msvcrt.kbhit():
                key = msvcrt.getwch().lower()
                if key == "q":
                    return
                if key == "\t":
                    page += 1
                elif key == "p":
                    page -= 1
                elif key in ("1", "2", "3"):
                    view, page = int(key) - 1, 0
            state = dashboard.update()
            live.update(dashboard.render(state, view=view, page=page,
                                         width=console.width, height=console.height), refresh=True)
            time.sleep(POLL_STEP)


def plain_view(dashboard, console, once):
    deadline = time.monotonic() + INITIAL_WAIT
    previous = None
    show_partial_at = deadline
    while True:
        state = dashboard.update()
        timed_out = time.monotonic() >= deadline
        if once:
            if not state["pending"] or timed_out:
                console.print(dashboard.render(state, width=console.width, timed_out=timed_out and bool(state["pending"])))
                return
        elif not state["pending"] or time.monotonic() >= show_partial_at:
            # Check times, poll counters and heartbeat updates do not change the dashboard's content.
            rows = dashboard.run_rows(state, datetime.now(timezone.utc))
            content = (
                tuple(sorted((row.ref, row.status, row.detail, row.last_run) for row in rows)),
                dashboard.account_rows(state),
                dashboard.manifest_error,
                dashboard.profile_error,
            )
            if content != previous:
                console.print(dashboard.render(state, width=console.width))
                previous = content
            show_partial_at = time.monotonic() + 30
        time.sleep(POLL_STEP)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true", help="Print one refreshed snapshot and exit")
    parser.add_argument("--plain", action="store_true", help="Disable the full-screen dashboard and colors")
    args = parser.parse_args(argv)
    console = dashboard_console(args.plain)
    try:
        dashboard = Dashboard()
        if not dashboard.assignments:
            dashboard.source.close()
            raise ValueError("No Kagitch compute profiles are registered")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        console.print(Text("Kagitch profile read error: " + safe_message(exc), style="red"))
        return 1

    try:
        if args.once or args.plain:
            plain_view(dashboard, console, args.once)
        elif not console.is_terminal or console.is_dumb_terminal:
            plain_view(dashboard, console, once=True)
        else:
            live_view(dashboard, console)
    except KeyboardInterrupt:
        pass
    finally:
        dashboard.source.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

