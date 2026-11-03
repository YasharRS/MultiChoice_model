"""Retain the diagnostic; distinguish two saved endpoint-mean conventions."""
from pathlib import Path
import ast


def source(root):
    original=(Path(root)/'tools/diagnose_class_mix_native_link.py').read_text(encoding='utf-8-sig')
    edits=(
        ('CLASS_MIX_NATIVE_LINK_DIAGNOSIS_20261103_v29.json',
         'CLASS_MIX_NATIVE_LINK_DIAGNOSIS_20261103_v29_02.json'),
        ("'tools/diagnose_class_mix_native_link.py', 'tools/review_class_mix_native_link.py')",
         "'tools/diagnose_class_mix_native_link.py', 'tools/review_class_mix_native_link.py',\n            'tools/diagnose_class_mix_native_link_v2.py', 'tools/review_class_mix_native_link_v2.py')"),
        ("timing='Latency is native dwell-END relative to50ms onset, not humanDT/RT; exact0.1ms input-bin boundaries used.',",
         "timing='Latency is native dwell-END relative to50ms onset, not humanDT/RT; exact0.1ms input-bin boundaries used.',\n        metadata_repair='Cached original reference input_mean_hz is exact time-weighted active-window mean; new class-mix endpoint uses equal-bin mean. Reconstruct each convention strictly. No raw input or spike change.',\n        failed_diagnostic=meta(BASE/'class_mix_link_diagnostic_failure_01/failure.json'),"),
        ("expected_mean = ee[i].mean(axis=0) * (40.*8./m['fixed_scale95'])",
         "weights = np.diff(np.rint(np.linspace(50.,1050.,31)/.1)) / 10000.\n            endpoint_mean = weights @ ee[i] if name == 'reference' else ee[i].mean(axis=0)\n            expected_mean = endpoint_mean * (40.*8./m['fixed_scale95'])"),
    )
    result=original
    for before,after in edits:
        if result.count(before)!=1:raise ValueError('Retained diagnostic source changed')
        result=result.replace(before,after)
    reversed_source=result
    for before,after in reversed(edits):reversed_source=reversed_source.replace(after,before)
    if ast.dump(ast.parse(original))!=ast.dump(ast.parse(reversed_source)):
        raise ValueError('Undeclared diagnostic change')
    return result


if __name__=='__main__':
    exec(compile(source(Path(__file__).resolve().parents[1]),__file__,'exec'),globals())
