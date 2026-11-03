"""Derive a connector-only native runner while retaining all neuronal checks."""
import ast
from pathlib import Path


def derive(root, source, edits):
    raw = (Path(root) / source).read_text(encoding='utf-8-sig')
    result = raw
    for old, new in edits:
        if old not in result:
            raise ValueError('Retained source shape changed: ' + old)
        result = result.replace(old, new)
    reverse = result
    for old, new in reversed(edits):
        reverse = reverse.replace(new, old)
    def functions(text):
        return {n.name: ast.dump(n, include_attributes=False)
                for n in ast.parse(text).body if isinstance(n, ast.FunctionDef)}
    if functions(raw) != functions(reverse):
        raise ValueError('Undeclared stepping/validation/collection change')
    return result.encode('utf-8')


def worker(root):
    return derive(root, 'behavioral/research/nmda_charge_image_gpu.py', (
        ('bridge.nmda_charge_capsule', 'bridge.class_mix_capsule'),
        ('behavioral.research.nmda_charge_image_plan', 'behavioral.research.class_mix_image_plan'),
        ("BACKEND='two_gpu_NMDA_area75_frozen_input_v29'", "BACKEND='two_gpu_fixed_Wang_class_mix_R3_v29'"),
        ("job.get('recurrent_fitting') is not True", "job.get('recurrent_fitting') is not False"),
        ('recurrent_fitting=True', 'recurrent_fitting=False'),
    ))


def validation(root):
    return derive(root, 'behavioral/research/nmda_charge_image_validation.py', (
        ('behavioral.research.nmda_charge_image_gpu', 'behavioral.research.class_mix_image_gpu'),
        ('behavioral.research.nmda_charge_image_plan', 'behavioral.research.class_mix_image_plan'),
    ))


def collector(root):
    return derive(root, 'tools/collect_nmda_charge_images.py', (
        ('bridge.nmda_charge_capsule', 'bridge.class_mix_capsule'),
        ('behavioral.research.nmda_charge_image_plan', 'behavioral.research.class_mix_image_plan'),
        ('behavioral.research.nmda_charge_image_validation', 'behavioral.research.class_mix_image_validation'),
        ('tools.build_nmda_charge_image_jobs', 'tools.build_class_mix_image_jobs'),
        ("len(manifest['jobs'])==4", "len(manifest['jobs'])==2"),
        ('Four registered task/factorial arms required', 'Two disjoint registered K4 connector shards required'),
        ("job['nmda_image_design']", "job['class_mix_design']"),
        ("('evidence_inputs/','human_evidence/','coupling_evidence/')",
         "('evidence_inputs/','human_evidence/','coupling_evidence/','class_mix_evidence/')"),
        ('connector_weights_changed=False', 'connector_weights_changed=True'),
        ('verified_NMDA_area_fixed_image_factorial_R3_v29', 'verified_class_mix_fixed_Wang_source0_R3_v29'),
    ))


def controller(root):
    return derive(root, 'tools/monitor_nmda_charge_images.py', (
        ('image_controller.json', 'class_mix_controller.json'),
        ('image_controller_logs', 'class_mix_controller_logs'),
        ('finite_NMDA_charge_image_controller_v29', 'finite_class_mix_image_controller_v29'),
        ('tools/collect_nmda_charge_images.py', 'tools/collect_class_mix_images.py'),
        ('image_bank_verified', 'class_mix_bank_verified'),
    ))


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    for function, target in (
        (worker, 'behavioral/research/class_mix_image_gpu.py'),
        (validation, 'behavioral/research/class_mix_image_validation.py'),
        (collector, 'tools/collect_class_mix_images.py'),
        (controller, 'tools/monitor_class_mix_images.py'),
    ):
        with (root / target).open('xb') as stream:
            stream.write(function(root))
