"""Derive a unique finite controller; retain all journal/reconciliation rules."""
import ast
from pathlib import Path


def derive(root):
    raw=(Path(root)/'tools/run_native_aware_stage.py').read_text(encoding='utf-8-sig')
    substitutions=(
        ('tools.verify_native_aware_submission','tools.verify_bounded_time_scale_submission'),
        ('tools/verify_native_aware_submission.py','tools/verify_bounded_time_scale_submission.py'),
        ('tools/collect_native_aware_coupling.py','tools/collect_bounded_time_scale.py'),
        ('tools/run_native_aware_stage.py','tools/run_bounded_time_scale_stage.py'),
        ('tools/preflight_native_aware_jobs.py','tools/preflight_bounded_time_scale_jobs.py'),
        ('tools/native_aware_inventory.py','tools/bounded_time_scale_inventory.py'),
        ('tools/native_aware_collector_source.py','tools/bounded_time_scale_collector_source.py'),
        ('tools/native_aware_source.py','tools/bounded_time_scale_source.py'),
        ('tools/build_native_aware_jobs.py','tools/build_bounded_time_scale_jobs.py'),
        ('finite_bounded_native_aware_link_stage_v29','finite_qualified_head_Wang_time_scale_stage_v29'),
    )
    result=raw
    for a,b in substitutions:result=result.replace(a,b)
    old_run=next(n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef) and n.name=='run')
    new_run=next(n for n in ast.parse(result).body if isinstance(n,ast.FunctionDef) and n.name=='run')
    reverse=ast.get_source_segment(result,new_run)
    for a,b in reversed(substitutions):reverse=reverse.replace(b,a)
    if ast.dump(ast.parse(reverse).body[0],include_attributes=False)!=ast.dump(old_run,include_attributes=False):
        raise ValueError('A submission, liveness, watchdog or preservation rule changed')
    result=result.replace("proof['native_data_paths'] != 810","proof['native_data_paths'] != 1620")
    result=result.replace("spec = job['native_aware_registration']","spec = job['time_scale_registration']")
    assignment=next(n for n in ast.parse(result).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='SOURCE_NAMES' for t in n.targets))
    names=ast.literal_eval(assignment.value)
    names=tuple(dict.fromkeys((*names,
        'tools/time_scale_controller_source.py','tools/time_scale_submission_source.py',
        'behavioral/research/bounded_time_scale_plan.py','behavioral/research/bounded_time_scale_gpu.py',
        'behavioral/research/bounded_time_scale_native_validation.py','behavioral/research/bounded_time_scale_validation.py')))
    result=result.replace(ast.get_source_segment(result,assignment),'SOURCE_NAMES = '+repr(names))
    ast.parse(result)
    return result.encode('utf-8')


if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]
    with (root/'tools/run_bounded_time_scale_stage.py').open('xb') as stream:stream.write(derive(root))
