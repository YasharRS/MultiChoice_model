"""Retain every independent raw-image/device check and verify all eight cases."""
from pathlib import Path
from tools.nmda_charge_image_source import functions


def derive(root):
    raw = (Path(root)/'behavioral/research/native_aware_validation.py').read_text(encoding='utf-8-sig')
    edits = (
        ('behavioral.research.native_aware_gpu', 'behavioral.research.nmda_charge_image_gpu'),
        ('behavioral.research.native_aware_plan', 'behavioral.research.nmda_charge_image_plan'),
        ('validation_evidence/tunable/', 'validation_evidence/nmda_charge/'),
        ("for name in ('default','mixed_ab','mixed_ba','excitation_only','membrane_only'):",
         "for name in cpu['parameter_cases']:"),
    )
    result = raw
    for a, b in edits:
        if a not in result:
            raise ValueError('Retained validation shape changed: '+a)
        result = result.replace(a, b)
    reverse = result
    for a, b in reversed(edits):
        reverse = reverse.replace(b, a)
    if functions(reverse) != functions(raw):
        raise ValueError('Undeclared physical/raster/slot/readout validation change')
    return result.encode('utf-8')
