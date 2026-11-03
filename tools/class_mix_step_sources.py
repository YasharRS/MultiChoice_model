"""Retain all qualified neuronal execution/review functions for a new input search."""
from tools.class_mix_native_sources import derive


def worker(root):
    return derive(root,'behavioral/research/class_mix_image_gpu.py',(
        ('bridge.class_mix_capsule','bridge.class_mix_step_capsule'),
        ('behavioral.research.class_mix_image_plan','behavioral.research.class_mix_step_plan'),
        ("BACKEND='two_gpu_fixed_Wang_class_mix_R3_v29'","BACKEND='two_gpu_class_mix_native_step_R3_v29'"),
        ('varied_sensory_parameters=[]',"varied_sensory_parameters=['class_mix_strength','contrast']"),
    ))


def validation(root):
    return derive(root,'behavioral/research/class_mix_image_validation.py',(
        ('behavioral.research.class_mix_image_gpu','behavioral.research.class_mix_step_gpu'),
        ('behavioral.research.class_mix_image_plan','behavioral.research.class_mix_step_plan'),
    ))


def collector(root):
    return derive(root,'tools/collect_class_mix_images.py',(
        ('bridge.class_mix_capsule','bridge.class_mix_step_capsule'),
        ('behavioral.research.class_mix_image_plan','behavioral.research.class_mix_step_plan'),
        ('behavioral.research.class_mix_image_validation','behavioral.research.class_mix_step_validation'),
        ('tools.build_class_mix_image_jobs','tools.build_class_mix_step_jobs'),
        ("len(manifest['jobs'])==2","len(manifest['jobs'])==3"),
        ('Two disjoint registered K4 connector shards required','Three registered K4 native optimization points required'),
        ("job['class_mix_design']","job['class_mix_step_design']"),
        ("'class_mix_evidence/')","'class_mix_evidence/','class_mix_step_evidence_p0/','class_mix_step_evidence_p1/','class_mix_step_evidence_p2/')"),
        ('verified_class_mix_fixed_Wang_source0_R3_v29','verified_class_mix_step_fixed_intrinsic_source0_R3_v29'),
    ))


def controller(root):
    return derive(root,'tools/monitor_class_mix_images.py',(
        ('class_mix_controller.json','class_mix_step_controller.json'),
        ('class_mix_controller_logs','class_mix_step_controller_logs'),
        ('finite_class_mix_image_controller_v29','finite_class_mix_native_step_controller_v29'),
        ('tools/collect_class_mix_images.py','tools/collect_class_mix_step_images.py'),
        ('class_mix_bank_verified','class_mix_step_bank_verified'),
    ))


def preflight(root):
    return derive(root,'tools/preflight_class_mix_images.py',(
        ('tools.build_class_mix_image_jobs','tools.build_class_mix_step_jobs'),
        ('tools.class_mix_native_sources','tools.class_mix_step_sources'),
        ('bridge.class_mix_capsule','bridge.class_mix_step_capsule'),
        ('behavioral.research.class_mix_image_plan','behavioral.research.class_mix_step_plan'),
        ('behavioral.research.class_mix_image_gpu','behavioral.research.class_mix_step_gpu'),
        ('behavioral/research/class_mix_image_gpu.py','behavioral/research/class_mix_step_gpu.py'),
        ('behavioral/research/class_mix_image_validation.py','behavioral/research/class_mix_step_validation.py'),
        ('tools/collect_class_mix_images.py','tools/collect_class_mix_step_images.py'),
        ('tools/monitor_class_mix_images.py','tools/monitor_class_mix_step_images.py'),
        ("len(manifest['jobs']) != 2", "len(manifest['jobs']) != 3"),
        ("{'ibrainbytes', 'barekati77'}","{'yasharrshahir', 'ibrainbytes', 'barekati77'}"),
        ('Two declared disjoint K4 shards/accounts required','Three declared K4 native points/accounts required'),
        ("job['class_mix_design']","job['class_mix_step_design']"),
        ('CLASS_MIX_ISOLATED_IMPORT_PASS','CLASS_MIX_STEP_ISOLATED_IMPORT_PASS'),
        ("item = batch['items'][slot]; key = item['index'], item['repeat']",
         "item = batch['items'][slot]; stream_key = item['index'], item['repeat']; key = (job['job'], *stream_key)"),
        ('!= streams[key]', '!= streams[stream_key]'),
        ("expected = np.einsum('ti,ij->tj', original, capsule.matrix)",
         "mixed = np.einsum('ti,ij->tj', original, capsule.matrix)\n                    contrast = batch['setting']['contrast']\n                    expected = contrast*mixed+(1.-contrast)*mixed.mean(axis=1,keepdims=True)"),
        ('if len(paths) != 300:', 'if len(paths) != 600:'),
        ('native_paths=300', 'native_paths=600'),
        ('if len(seen) != 600:', 'if len(seen) != 1800:'),
        ('Disjoint complete600-path pilot required','All1800distinct actual proposal paths required'),
        ('native_data_paths_planned=600','native_data_paths_planned=1800'),
    ))


if __name__=='__main__':
    from pathlib import Path
    root=Path(__file__).resolve().parents[1]
    for fn,path in ((worker,'behavioral/research/class_mix_step_gpu.py'),
                    (validation,'behavioral/research/class_mix_step_validation.py'),
                    (collector,'tools/collect_class_mix_step_images.py'),
                    (controller,'tools/monitor_class_mix_step_images.py'),
                    (preflight,'tools/preflight_class_mix_step_images.py')):
        with (root/path).open('xb') as stream:stream.write(fn(root))
