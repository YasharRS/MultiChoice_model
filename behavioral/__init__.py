"""Explicit, provenance-bound human trial ingestion; no behavioral fitting."""

from .contract import TASK_CLASSES, VISION_CLASSES, parse_stimulus_name


def audit_repository(*args, **kwargs):
    """Load the optional local SciPy reader only for an explicit audit call."""
    from .audit import audit_repository as implementation
    return implementation(*args, **kwargs)

__all__ = ["TASK_CLASSES", "VISION_CLASSES", "parse_stimulus_name", "audit_repository"]
