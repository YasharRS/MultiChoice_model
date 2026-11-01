"""One OS-held slot for multi-GB visual readout fits/replays.

Small human-observation fits can still use the separate two-CPU limiter. An
old lock file is harmless: ownership is released by the OS when a process ends.
"""
from contextlib import contextmanager
from pathlib import Path
import sys,time
from tools.kaggle_parallel_vision import state_lock


@contextmanager
def reserve(root, *, timeout=5400, on_wait=None):
    deadline=time.monotonic()+timeout;root=Path(root);root.mkdir(parents=True,exist_ok=True)
    while True:
        lock=state_lock(root/'memory_owner.json')
        try:
            lock.__enter__()
        except RuntimeError:
            if time.monotonic()>=deadline:raise TimeoutError('Visual memory slot is occupied; no extra heavy worker started')
            if on_wait:on_wait()
            time.sleep(.25)
        else:break
    try:
        yield
    finally:
        lock.__exit__(*sys.exc_info())
