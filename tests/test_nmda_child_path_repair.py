from pathlib import Path
import os
import subprocess
import sys
import sysconfig

from tools.repair_nmda_nominal_child_path import bootstrap


def test_bootstrap_propagates_only_immutable_code_root_to_children():
    code=bootstrap()
    assert "os.environ['PYTHONPATH']=str(code)" in code
    assert code.index("os.environ['PYTHONPATH']=str(code)") < code.index('worker.run_stage(')


def test_child_from_unrelated_cwd_without_editable_fallback_needs_capsule_path(tmp_path):
    root=Path(__file__).resolve().parents[1]
    env=dict(os.environ);env.pop('PYTHONPATH',None)
    # -S ignores site/.pth editable-install fallbacks. Add only the actual
    # dependency directory, so success requires the explicitly exported root.
    child="import sys;sys.path.append(sys.argv[1]);import behavioral.research.nmda_charge_nominal as n;from pathlib import Path;assert Path(n.__file__).is_relative_to(Path(sys.argv[2]));print('CHILD_CAPSULE_IMPORT_PASS')"
    command=[sys.executable,'-S','-c',child,sysconfig.get_paths()['purelib'],str(root)]
    without=subprocess.run(command,cwd=tmp_path,env=env,capture_output=True,text=True,timeout=60)
    assert without.returncode!=0 and "No module named 'behavioral'" in without.stderr
    env['PYTHONPATH']=str(root)
    with_path=subprocess.run(command,cwd=tmp_path,env=env,capture_output=True,text=True,timeout=60)
    assert with_path.returncode==0,with_path.stderr
    assert 'CHILD_CAPSULE_IMPORT_PASS' in with_path.stdout
