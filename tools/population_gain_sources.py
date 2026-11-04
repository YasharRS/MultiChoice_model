"""Narrow native adapters; retain the complete reviewed physical verifier."""
from pathlib import Path
from tools.recurrence_image_sources import edited


def worker(root):
    raw = (Path(root) / 'behavioral/research/synaptic_image_gpu.py').read_text(encoding='utf-8')
    return edited(raw, [
        ('behavioral.research.synaptic_image_plan', 'behavioral.research.population_gain_plan', 2),
        ("BACKEND='two_gpu_sensory_precision_frozen_input_v30'", "BACKEND='two_gpu_population_common_gain_frozen_input_v30'", 1),
        ("'mean_matched_sensory_precision_runtime_v30'", "'population_gain_default_circuit_v30'", 2),
    ])


def validation(root):
    raw = (Path(root) / 'behavioral/research/synaptic_image_validation.py').read_text(encoding='utf-8')
    return edited(raw, [
        ('behavioral.research.synaptic_image_gpu', 'behavioral.research.population_gain_gpu', 1),
        ('behavioral.research.synaptic_image_plan', 'behavioral.research.population_gain_plan', 1),
    ])


def collector(root):
    raw = (Path(root) / 'tools/collect_synaptic_images.py').read_text(encoding='utf-8')
    return edited(raw, [
        ('behavioral.research.synaptic_image_plan', 'behavioral.research.population_gain_plan', 1),
        ('behavioral.research.synaptic_image_validation', 'behavioral.research.population_gain_validation', 1),
        ('from tools.build_recurrence_image_jobs import bind,read,sha,DESIGN', 'from tools.population_gain_api import bind,read,sha,DESIGN', 1),
        ("len(manifest['jobs'])==4,'All four registered sensory-precision initial measurements required'", "len(manifest['jobs'])==6,'All six registered persistent-gain components required'", 1),
        ("job['synaptic_image_design']", "job['population_gain_design']", 1),
        ("sensory_event_scale=plan['amplitude']", "common_gain_fraction=plan['gain_fraction'],sensory_event_scale=1.", 1),
        ('sensory_event_precision_changed=True', 'sensory_event_precision_changed=False,common_sensory_gain_changed=True', 1),
        ("'verified_sensory_precision_initial_image_R3_v30'", "'verified_persistent_population_gain_component_R3_v30'", 1),
    ])


def materialize(root):
    root = Path(root)
    for name, function in [('behavioral/research/population_gain_gpu.py', worker),
                           ('behavioral/research/population_gain_validation.py', validation),
                           ('tools/collect_population_gain.py', collector)]:
        value = function(root)
        target = root / name
        if target.exists():
            if target.read_bytes() != value:
                raise ValueError('Preserve changed scientific source: ' + name)
        else:
            target.write_bytes(value)


if __name__ == '__main__':
    materialize(Path(__file__).resolve().parents[1])
