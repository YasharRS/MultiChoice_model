"""Use the same native executor/review for the separate sensory-precision model."""
from pathlib import Path
from tools.recurrence_image_sources import edited


def worker(root):
    raw=(Path(root)/'behavioral/research/recurrence_image_gpu.py').read_text(encoding='utf-8')
    return edited(raw,[
        ('bridge.recurrence_image_capsule','bridge.synaptic_image_capsule',1),
        ('behavioral.research.recurrence_image_plan','behavioral.research.synaptic_image_plan',2),
        ("BACKEND='two_gpu_true_recurrence_OFF_frozen_input_v30'","BACKEND='two_gpu_sensory_precision_frozen_input_v30'",1),
        ('decision.recurrence_ablation_validation_iofix','decision.synaptic_precision_validation',1),
        ('from decision.recurrence_ablation import build_recurrence_network as build_extended_network',
         'from decision.synaptic_precision import build_synaptic_network as build_extended_network',1),
        ("'true_recurrence_transmission_runtime_v30'","'mean_matched_sensory_precision_runtime_v30'",2),
    ])


def validation(root):
    raw=(Path(root)/'behavioral/research/recurrence_image_validation.py').read_text(encoding='utf-8')
    return edited(raw,[('behavioral.research.recurrence_image_gpu','behavioral.research.synaptic_image_gpu',1),
        ('behavioral.research.recurrence_image_plan','behavioral.research.synaptic_image_plan',1),
        ('validation_evidence/recurrence/','validation_evidence/synaptic_precision/',1)])


def collector(root):
    raw=(Path(root)/'tools/collect_recurrence_images.py').read_text(encoding='utf-8')
    return edited(raw,[
        ('bridge.recurrence_image_capsule','bridge.synaptic_image_capsule',1),
        ('behavioral.research.recurrence_image_plan','behavioral.research.synaptic_image_plan',1),
        ('behavioral.research.recurrence_image_validation','behavioral.research.synaptic_image_validation',1),
        ('tools.review_standalone_readback_v2','tools.review_synaptic_precision_readback',1),
        ("len(manifest['jobs'])==2,'Both registered same-input task arms required'",
         "len(manifest['jobs'])==4,'All four registered sensory-precision initial measurements required'",1),
        ("job['recurrence_image_design']","job['synaptic_image_design']",1),
        ("job['recurrence_CPU_reference']","job['synaptic_CPU_reference']",5),
        ("'true_recurrence_ablation_full_neuron_gpu_v29'","'synaptic_precision_full_neuron_gpu_v30'",1),
        ("                and gate['parameter_cases']==reference['parameter_cases']\n",'',1),
        ("            old=inv.json(ref_prefix+'retained/report.json');fixture_spec=old['cases'][str(k)]['files']['fixture.npz']\n            with np.load(inv.get(ref_prefix+'retained/'+fixture_spec['path']),allow_pickle=False) as archive:fixture_rates=archive['rates'].copy()",
         "            fixture_spec=reference['cases'][str(k)]['files']['fixture.npz']\n            with np.load(inv.get(ref_prefix+fixture_spec['path']),allow_pickle=False) as archive:fixture_rates=archive['rates'].copy()",1),
        ('recurrence_off=True,',"sensory_event_scale=plan['amplitude'],",1),
        ('recurrent_transmission_changed=True','sensory_event_precision_changed=True',1),
        ("'verified_same_input_true_recurrence_OFF_image_R3_v30'","'verified_sensory_precision_initial_image_R3_v30'",1),
    ])


def materialize(root):
    root=Path(root)
    for name,fn in [('behavioral/research/synaptic_image_gpu.py',worker),
                    ('behavioral/research/synaptic_image_validation.py',validation),
                    ('tools/collect_synaptic_images.py',collector)]:
        target=root/name;value=fn(root)
        if target.exists():
            if target.read_bytes()!=value:raise ValueError('Preserve changed scientific source: '+name)
        else:target.write_bytes(value)


if __name__=='__main__':materialize(Path(__file__).resolve().parents[1])
