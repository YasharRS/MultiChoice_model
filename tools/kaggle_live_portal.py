"""Start or inspect the independent live portal; no terminal viewer or GPT loop."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.kaggle_parallel_vision import state_lock


def status(port=8767):
    try:
        with urlopen(f"http://127.0.0.1:{port}/api/status", timeout=3) as response:
            value = json.load(response)
        monitor = value.get("monitor", {})
        return dict(running=True, url=f"http://127.0.0.1:{port}/?view=live",
                    service=monitor.get("service"), automatic=monitor.get("automatic", False),
                    health=monitor.get("state"), updated_at=value.get("updated_at"),
                    last_remote_success_at=monitor.get("last_remote_success_at"))
    except (URLError, TimeoutError, OSError, ValueError):
        return dict(running=False, url=f"http://127.0.0.1:{port}/?view=live")


def start(port=8767):
    work = ROOT.parent / "work/kaggle_live_portal"
    work.mkdir(parents=True, exist_ok=True)
    with state_lock(work / "launcher.json"):
        current = status(port)
        if current["running"]:
            if current.get("service") != "kaggle_parallel_live":
                raise RuntimeError("The port already serves a different portal; no duplicate was started")
            return current
        figures = ROOT.parent / "work/experiment_tree_panel_20261110/dist"
        directory = figures if figures.is_dir() else ROOT / "tools/research_portal_assets"
        command = [sys.executable, "-B", "-X", "utf8", "-m", "tools.kaggle_research_portal",
                   "--directory", str(directory), "--cache", str(work / "status.json"),
                   "--port", str(port), "--interval", "15", "--parallel"]
        options = dict(cwd=ROOT, stdin=subprocess.DEVNULL)
        if os.name == "nt":
            options["creationflags"] = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            options["start_new_session"] = True
        with (work / "stdout.log").open("ab") as out, (work / "stderr.log").open("ab") as err:
            child = subprocess.Popen(command, stdout=out, stderr=err, **options)
        deadline = time.monotonic() + 25
        while time.monotonic() < deadline:
            current = status(port)
            if current.get("service") == "kaggle_parallel_live":
                return dict(current, pid=child.pid)
            if child.poll() is not None:
                raise RuntimeError("Portal stopped during startup; see work/kaggle_live_portal/stderr.log")
            time.sleep(.5)
        raise RuntimeError("Portal startup is still pending; use the status command to inspect it")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", choices=("start", "status"), default="start")
    parser.add_argument("--port", type=int, default=8767)
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("Port must be between 1 and 65535")
    print(json.dumps(start(args.port) if args.action == "start" else status(args.port)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
