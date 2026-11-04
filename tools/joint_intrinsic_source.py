"""Retain frozen native stepping and device proofs; audit new R1 scope separately."""
import ast
from pathlib import Path


def derive(root):
    text=(Path(root)/'behavioral/research/protected_kinetic_image_gpu.py').read_text(encoding='utf-8')
    return text.replace('behavioral.research.protected_kinetic_image_plan','behavioral.research.joint_intrinsic_image_plan').replace(
        'two_gpu_exact_protected_kinetic_image_v30','two_gpu_six_intrinsic_full_noisy_v30').replace(
        'exact_protected_kinetic_runtime_v30','six_intrinsic_native_runtime_v30') .encode('utf-8')


def derive_validation(root):
    verify_retained_implementation(root)
    return (Path(root)/'behavioral/research/joint_intrinsic_image_validation.py').read_bytes()


def derive_collector(root):
    # Collection has new explicit registration/capsule/R1 ownership. Its source
    # is registered and tested as new code; byte identity to the old collector
    # would incorrectly retain its R3/single-task acceptance assumptions.
    verify_retained_implementation(root)
    return (Path(root)/'tools/collect_joint_intrinsic_images.py').read_bytes()


def _function(text,name):
    tree=ast.parse(text)
    node=next(n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name==name)
    return ast.dump(node,include_attributes=False)


def verify_retained_implementation(root):
    root=Path(root)
    if (root/'behavioral/research/joint_intrinsic_image_gpu.py').read_bytes()!=derive(root):
        raise ValueError('Full native stepping/device executor differs from frozen derivation')
    old=(root/'behavioral/research/protected_kinetic_image_validation.py').read_text(encoding='utf-8')
    new=(root/'behavioral/research/joint_intrinsic_image_validation.py').read_text(encoding='utf-8')
    for name in ('verify_old_anchor','verify_parallel'):
        if _function(old,name)!=_function(new,name):
            raise ValueError('Retained physical/CPU-CUDA/default/concurrency proof changed: '+name)
    return dict(native_worker='byte_exact_derived',retained_device_proofs='AST_exact',
                new_scope_checks='R1 fullcoverage and per-batch collector independently tested')
