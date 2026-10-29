"""Frozen event-evidence bridge; no classifier, SNN training, or remote actions."""
from .data import load_task_cache, materialize_task_cache
from .pooling import PoolingModel, fit_pooling
from .calibration import calibration_candidates, prepare_split_manifest, select_candidate
from .schedule import construct_schedule

__all__ = ["load_task_cache", "materialize_task_cache", "PoolingModel", "fit_pooling",
           "calibration_candidates", "prepare_split_manifest", "select_candidate", "construct_schedule"]
