"""Unchanged frozen sensory programs for the new recurrent parameter block."""
from bridge.synaptic_image_capsule import batch_input as retained_input
from behavioral.research.column_joint import verify_fixed_parent


def metadata_capsule(capsule, batch):
    return capsule


def batch_input(capsule, batch, config):
    result = retained_input(capsule, batch, config)
    physical = result[3]
    if (physical.ampa_decay_ms, physical.sensory_event_scale) != (2., 1.):
        raise ValueError("This block does not change sensory shot size or AMPA decay")
    return result
