"""Derive paired-input repeat worker/validator without changing native child."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.class_shared_coupling_source import replace_once
from tools.incumbent_repeat_sources import verify as verify_static
from tools.joint_intrinsic_source import _function


def worker(root):
    s=(Path(root)/'behavioral/research/incumbent_repeat_gpu.py').read_text(encoding='utf-8')
    for suffix in ('input','plan'):
        s=s.replace('behavioral.research.incumbent_repeat_'+suffix,'behavioral.research.incumbent_repeat_compare_'+suffix)
    s=s.replace('two_gpu_incumbent_repeat_confirmation_v34','two_gpu_incumbent_repeat_compare_v34')
    s=s.replace('fixed_incumbent_additional_repeat_v34','fixed_incumbent_paired_precision_repeat_v34')
    s=replace_once(s,'from behavioral.research.incumbent_repeat_compare_input import verify_current_anchor',
        'from behavioral.research.incumbent_repeat_compare_input import verify_current_anchor,verify_variance_anchor\n'
        'from behavioral.research.incumbent_repeat_compare_plan import VARIANCE_ANCHOR_PHASE')
    s=replace_once(s,"    write(Path(folder)/'batch.json',metadata);return metadata",
        "    if batch['phase']==VARIANCE_ANCHOR_PHASE:\n"
        "        proof=verify_variance_anchor(raw,e,gain,job)\n"
        "        path=Path(folder)/'variance_R0_verification.json';write(path,proof)\n"
        "        metadata['artifacts'][path.name]=dict(bytes=path.stat().st_size,sha256=sha(path))\n"
        "    write(Path(folder)/'batch.json',metadata);return metadata")
    return s.encode()


def validation(root):
    s=(Path(root)/'behavioral/research/incumbent_repeat_validation.py').read_text(encoding='utf-8')
    for suffix in ('gpu','plan'):
        s=s.replace('behavioral.research.incumbent_repeat_'+suffix,'behavioral.research.incumbent_repeat_compare_'+suffix)
    s=replace_once(s,"len(streams)==plan['coverage']['noisy_images']",
        "len(streams)==plan['coverage']['noisy_images']*len(plan['candidates'])")
    s=replace_once(s,'native_repeats_per_image=1,','native_repeats_per_image_per_condition=1,native_conditions_per_image=2,')
    return s.encode()


def verify(root):
    root=Path(root);verify_static(root)
    for name,fn in (
        ('behavioral/research/incumbent_repeat_compare_gpu.py',worker),
        ('behavioral/research/incumbent_repeat_compare_validation.py',validation)):
        if (root/name).read_bytes()!=fn(root):raise ValueError('Undeclared comparative adapter change: '+name)
    old=(root/'behavioral/research/incumbent_repeat_gpu.py').read_text(encoding='utf-8');new=worker(root).decode()
    for name in ('worker_environment','validate_counts','verify_old_anchor','merge_worker_results','physical_device','child'):
        if _function(old,name)!=_function(new,name):raise ValueError('Frozen numerical child changed: '+name)
    return dict(status='verified_paired_precision_repeat_input_hooks_only',numerical_child_AST_unchanged=True,
        execution_ready=False,remaining='New comparative collector/preflight/builder/registration still required')


def materialize(root):
    root=Path(root)
    for name,fn in (
        ('behavioral/research/incumbent_repeat_compare_gpu.py',worker),
        ('behavioral/research/incumbent_repeat_compare_validation.py',validation)):
        path=root/name;raw=fn(root)
        if path.exists() and path.read_bytes()!=raw:raise ValueError('Preserve existing different comparative adapter')
        if not path.exists():path.write_bytes(raw)
    return verify(root)


if __name__=='__main__':print(materialize(ROOT))
