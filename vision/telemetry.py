"""Best-effort read-only nvidia-smi measurements; no Torch/numeric imports."""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import threading


SCHEMA = "vision_gpu_telemetry_v1"


def gpu_sample(ref, version_number, *, runner=subprocess.run, now=None):
    if not isinstance(ref, str) or not re.fullmatch(r"[A-Za-z0-9_-]+/[A-Za-z0-9_-]+", ref):
        raise ValueError("A canonical notebook ref is required")
    if isinstance(version_number, bool) or not isinstance(version_number, int) or version_number < 1:
        raise ValueError("A positive submitted version is required")
    now = datetime.now(timezone.utc) if now is None else now
    if not isinstance(now, datetime) or now.tzinfo is None:
        raise ValueError("Measurement time must be timezone aware")
    sample = dict(schema=SCHEMA, ref=ref, version_number=version_number,
                  source="notebook_nvidia_smi", measured_at=now.astimezone(timezone.utc).isoformat(), gpus=[])
    try:
        response = runner(["nvidia-smi", "--query-gpu=index,name,utilization.gpu,memory.used,memory.total",
                           "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True, timeout=2)
        rows = list(csv.reader(response.stdout.splitlines()))
        if not rows or len(rows) > 8:
            raise ValueError("Missing or excessive GPU rows")
        for row in rows:
            if len(row) != 5:
                raise ValueError("Unexpected GPU fields")
            index, name, usage, used, total = [value.strip() for value in row]
            index, usage, used, total = int(index), int(usage), int(used), int(total)
            if index < 0 or not name or not 0 <= usage <= 100 or not 0 <= used <= total or total <= 0:
                raise ValueError("Invalid GPU measurement")
            sample["gpus"].append(dict(index=index, name=name[:80], utilization_percent=usage,
                                        memory_used_bytes=used * 1024**2, memory_total_bytes=total * 1024**2))
        if len({row["index"] for row in sample["gpus"]}) != len(sample["gpus"]):
            raise ValueError("Duplicate GPU index")
    except Exception as exc:
        sample.update(gpus=[], status="unavailable", reason="nvidia-smi unavailable: " + type(exc).__name__)
    return sample


class GPUMonitor:
    """Daemon sampling never changes extraction or prevents its completion."""
    def __init__(self, ref, version_number, directory, interval_seconds=10):
        if interval_seconds < 1:
            raise ValueError("GPU sampling interval must be at least one second")
        self.ref, self.version = ref, version_number
        self.directory = Path(directory)
        self.interval = interval_seconds
        self.stopped = threading.Event()
        self.thread = None

    def _loop(self):
        while not self.stopped.is_set():
            sample = gpu_sample(self.ref, self.version)
            text = json.dumps(sample, separators=(",", ":"), allow_nan=False)
            try:
                self.directory.mkdir(parents=True, exist_ok=True)
                temporary = self.directory / "gpu_latest.json.tmp"
                temporary.write_text(text + "\n", encoding="utf-8")
                os.replace(temporary, self.directory / "gpu_latest.json")
                with (self.directory / "gpu_samples.jsonl").open("a", encoding="utf-8") as history:
                    history.write(text + "\n")
            except OSError:
                # Sampling must never fail the frozen feature extraction.
                pass
            print("VISION_GPU " + text, flush=True)
            self.stopped.wait(self.interval)

    def start(self):
        if self.thread is not None:
            raise RuntimeError("GPU monitor already started")
        self.thread = threading.Thread(target=self._loop, daemon=True, name="vision-gpu-telemetry")
        self.thread.start()
        return self

    def stop(self):
        self.stopped.set()
        if self.thread is not None:
            self.thread.join(timeout=3)
