"""Finite native monitor/scorer with new-family ownership, no submissions."""
from pathlib import Path
from tools.class_shared_coupling_source import replace_once


def derive(root):
    s=(Path(root)/'tools/monitor_goal33_ax_native.py').read_text(encoding='utf-8')
    for old,new in (
        ('goal33_actual_native_ownTRAIN_point_objective_v1','goal33_class_shared_actual_native_ownTRAIN_objective_v33'),
        ('registered_goal33_Ax_native_execution_v1','registered_goal33_class_shared_native_execution_v33'),
        ('finite_goal33_Ax_native_controller_v1','finite_goal33_class_shared_native_controller_v33'),
        ('goal33_Ax_verified_native_tell_handoff_v1','goal33_class_shared_Ax_verified_native_tell_handoff_v33'),
        ('goal33_ax_native_controller.json','class_shared_coupling_native_controller.json'),
        ("job['joint_intrinsic_design']","job['class_shared_coupling_design']"),
        ('tools/score_goal33_native_point.py','tools/score_class_shared_coupling.py'),
        ('tools/collect_joint_intrinsic_images.py','tools/collect_class_shared_coupling.py')):
        s=s.replace(old,new)
    s=replace_once(s,"unit_point=job['class_shared_coupling_design']['unit_point']",
        "parameters=job['class_shared_coupling_design']['parameters']")
    s=replace_once(s,"result.get('unit_point') != item['unit_point']", "result.get('parameters') != item['parameters']")
    s=replace_once(s,"cache['identity']['registration'] != reg['analysis_registration']",
        "cache['identity']['registration'] != analysis['prior_Ax_objective']")
    s=replace_once(s,"def read(path):\n    return json.loads(Path(path).read_text(encoding='utf-8-sig'))",
        "def read(path):\n    for attempt in range(20):\n        try:return json.loads(Path(path).read_text(encoding='utf-8-sig'))\n"
        "        except PermissionError:\n            if attempt==19:raise\n            time.sleep(.05)")
    return s.encode('utf-8')


def verify(root):
    path=Path(root)/'tools/monitor_class_shared_coupling.py'
    if path.read_bytes()!=derive(root):raise ValueError('Undeclared finite-controller acceptance/ownership change')
    return dict(status='verified_finite_monitor_scoring_and_backup_hooks',native_submissions=False,
        acquisition=False,local_fitters=2,actual_native_J_required=True,
        source_and_version_and_private_scope_unchanged=True,atomic_read_retry_seconds=.95)
