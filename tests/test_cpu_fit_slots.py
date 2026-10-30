"""Independent fitting processes cannot exceed two slots; finished owners release them."""
import subprocess,sys
from pathlib import Path
import pytest
from tools.cpu_fit_slots import reserve


def test_two_live_processes_reserve_both_slots_and_release_them(tmp_path):
    root=Path(__file__).resolve().parents[1]
    code="import sys;from tools.cpu_fit_slots import reserve;\nwith reserve(sys.argv[1],timeout=3):\n print('ready',flush=True);sys.stdin.read(1)\n"
    workers=[]
    try:
        for _ in range(2):
            p=subprocess.Popen([sys.executable,'-u','-c',code,str(tmp_path)],cwd=root,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
            workers.append(p);assert p.stdout.readline().strip()=='ready'
        with pytest.raises(TimeoutError):
            with reserve(tmp_path,timeout=.05):raise AssertionError('A third fit must not start')
    finally:
        for p in workers:p.communicate('x',timeout=5)
    assert all(p.returncode==0 for p in workers)
    with reserve(tmp_path,timeout=.1):pass
