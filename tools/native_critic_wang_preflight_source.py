"""Retain every existing input/slot/clock check under an explicit pilot scope."""
from pathlib import Path
import ast


def derive(root):
    root=Path(root)
    raw=(root/'tools/preflight_wang_bo_adaptive.py').read_text()
    changes={
        'Independent portable-source/input/stream check before any source upload.':'Independent explicit two-task native-critic source/input/stream preflight; no submission.',
        'behavioral.research.wang_bo_adaptive_plan':'behavioral.research.native_critic_wang_plan',
        'from tools.wang_bo_adaptive_source import derive_gpu':
            'from tools.wang_bo_adaptive_source import derive_gpu as derive_adaptive\nfrom tools.native_critic_wang_source import derive\ndef derive_gpu(raw):return derive(derive_adaptive(raw))',
        'tools.wang_bo_adaptive_inventory':'tools.native_critic_wang_inventory',
        "require(len(manifest['jobs'])==6,'Six registered notebooks required')":
            "require(len(manifest['jobs'])==2 and {tuple(j['tasks']) for j in manifest['jobs']}=={('3class',),('4class',)},'Two explicit task pilots required')",
        "z.read('behavioral/research/wang_bo_adaptive_gpu.py')":
            "z.read('behavioral/research/native_critic_wang_gpu.py')",
        "design=manifest['jobs'][0]['bo_design'];expected={(task,g['id']) for task,groups in design['physical_groups'].items() for g in groups}":
            "design=manifest['jobs'][0]['native_critic_design'];expected={(task,spec['candidate']['id']) for task,spec in design['tasks'].items()}",
        "total==design['physical_native_paths']": "total==design['native_data_paths']",
        "schema='independent_native_Wang_context_GP_preflight_v29'": "schema='independent_native_critic_Wang_source_pilot_preflight_v29'",
    }
    for before,after in changes.items():
        if raw.count(before)!=1:raise ValueError('Expected qualified preflight structure changed: '+before)
        raw=raw.replace(before,after)
    marker="        task=j['tasks'][0];require("
    if raw.count(marker)!=1:raise ValueError('Explicit per-job scope hook missing')
    check="""        design=j['native_critic_design'];binding=j['native_critic_registration']
        require(sha(binding['path'])==binding['sha256'] and read(binding['path'])==design,'Immutable pilot source design changed')
        for name,digest in design['source_sha256'].items():require(sha(ROOT/name)==digest,'Registered pilot source changed')
        require(j.get('current_native_critic_Wang_GP_v29') is True and j.get('current_Wang_BO_adaptive_v29') is False and j.get('current_Wang_BO_initial_v29') is False,'Pilot cannot masquerade as old full-context wave')
"""
    raw=raw.replace(marker,check+marker)
    marker2="            require(not source['human_outcomes_included']"
    if raw.count(marker2)!=1:raise ValueError('Original private supervision guard missing')
    raw=raw.replace(marker2,"            for name in ADDITIONS:require(source['files'][name]==sha(ROOT/name),'Actual packaged pilot module differs')\n"+marker2)
    ast.parse(raw)
    return raw.encode()


if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]
    target=root/'tools/preflight_native_critic_wang.py'
    if target.exists():raise FileExistsError('Preserve generated independent preflight')
    target.write_bytes(derive(root))
