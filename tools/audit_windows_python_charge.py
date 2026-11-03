"""Read-only numerical bookkeeping check of Windows venv launcher CPU time."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from tools.run_native_conditional_critic import child_cpu, bind

CHILD = "import os,time,json; a=time.process_time(); v=sum(i*i for i in range(2000000)); print(json.dumps(dict(pid=os.getpid(),ppid=os.getppid(),body_CPU_seconds=time.process_time()-a,checksum=v)))"


def run(output):
    if output.exists():
        raise FileExistsError('Preserve every accounting audit')
    output.mkdir()
    cpu, tick = time.process_time(), time.monotonic()
    records = []
    for kind, executable in (('venv_launcher', sys.executable), ('base_interpreter', sys._base_executable)):
        process = subprocess.Popen([executable, '-c', CHILD], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        stdout, stderr = process.communicate()
        if process.returncode != 0:
            raise RuntimeError(stderr)
        actual = json.loads(stdout)
        records.append(dict(kind=kind, executable=executable, launcher_pid=process.pid, actual_worker=actual,
                            handle_charge=child_cpu(process), actual_PID_matches_handle=actual['pid'] == process.pid))
    result = dict(schema='Windows_python_CPU_handle_scope_audit_v29', status='measured', records=records,
                  source=bind(__file__), frozen_charge_source=bind(Path(__file__).with_name('run_native_conditional_critic.py')),
                  process_seconds=time.process_time()-cpu, wall_seconds=time.monotonic()-tick,
                  new_fits=0, new_native_paths=0, old_fits_repeated=False)
    (output/'report.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    a = parser.parse_args()
    print(json.dumps(run(a.output.resolve())))
