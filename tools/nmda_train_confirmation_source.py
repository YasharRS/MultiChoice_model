"""Derive unchanged physics/execution with a distinct paired coverage plan."""
from pathlib import Path


def _replace(source, replacements):
    for old,new,count in replacements:
        if source.count(old) != count:
            raise ValueError('Preserved executor source differs: '+old)
        source=source.replace(old,new)
    return source


def worker_source(root):
    source=(Path(root)/'behavioral/research/nmda_charge_image_gpu.py').read_bytes()
    return _replace(source,[(b'behavioral.research.nmda_charge_image_plan',b'behavioral.research.nmda_train_confirmation_plan',2),
        (b"BACKEND='two_gpu_NMDA_area75_frozen_input_v29'",b"BACKEND='two_gpu_NMDA_full_TRAIN_confirmation_v29'",1)])


def validation_source(root):
    source=(Path(root)/'behavioral/research/nmda_charge_image_validation.py').read_bytes()
    return _replace(source,[(b'behavioral.research.nmda_charge_image_gpu',b'behavioral.research.nmda_train_confirmation_gpu',1),
        (b'behavioral.research.nmda_charge_image_plan',b'behavioral.research.nmda_train_confirmation_plan',1)])


def materialize(root):
    root=Path(root)
    for name,data in [('behavioral/research/nmda_train_confirmation_gpu.py',worker_source(root)),
                      ('behavioral/research/nmda_train_confirmation_validation.py',validation_source(root))]:
        target=root/name
        if target.exists():
            if target.read_bytes()!=data:
                raise ValueError('Never overwrite a changed coverage executor')
        else:target.write_bytes(data)
