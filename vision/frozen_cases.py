"""Restore learned sensory cases and share their unchanged Conv1/2 computation.

The physical threshold array is part of a case identity. It is restored from
the INITIAL-mass calibration saved with the checkpoint, never recomputed from
learned weights. This module extracts only; it contains no learning operation.
"""
from __future__ import annotations

from pathlib import Path
import hashlib
import json
import numpy as np
import torch
from SpykeTorch import functional as sf

from .balanced_retraining import layer_hash
from .checkpoints import file_sha256, state_sha256
from .config import get_task
from .homeostatic_controls import IncomingMassVisionModel
from .model import VisionModel, Conv3Activity, _latched_first_crossings
from .training_settings import configure_training_thresholds


def restore_learned_case(path, metadata, task, device='cpu', *, expected_metadata_sha256):
    """Validate identity, then restore weights AND their physical activation."""
    path = Path(path)
    metadata = Path(metadata)
    if file_sha256(metadata) != expected_metadata_sha256:
        raise ValueError('Independently pinned checkpoint metadata changed')
    meta = json.loads(metadata.read_text())
    spec = get_task(task)
    if (meta['task'] != task or meta['classes'] != list(spec.classes)
            or meta['geometry'] != [30, 400, 15, 15]
            or meta['preprocessing'] != 'gray_background'
            or file_sha256(path) != meta['weight_sha256']):
        raise ValueError('Learned weight task/classes/pixels/hash differs')
    settings = dict(meta['model_settings'])
    expected = dict(conv1_t=5., conv2_t=5., conv3_t=10. if task == '3class' else 2.)
    if settings != expected:
        raise ValueError('Unexpected matched physical scalar thresholds')
    threshold = meta.get('channel_thresholds')
    if (meta.get('plasticity_variant') in ('incoming_mass_threshold', 'multiwinner_class_modulated')
            and meta.get('model_class') != 'IncomingMassVisionModel'):
        raise ValueError('Physical-threshold learner cannot be loaded as a scalar model')
    if meta.get('model_class', 'VisionModel') not in ('VisionModel', 'IncomingMassVisionModel'):
        raise ValueError('Unknown saved sensory model class')
    if (meta.get('model_class') == 'IncomingMassVisionModel') != (threshold is not None):
        raise ValueError('Physical channel thresholds missing or unexpected')
    model = (IncomingMassVisionModel() if threshold is not None else VisionModel()).to(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True), strict=True)
    configure_training_thresholds(model, settings)
    if threshold is not None:
        restored = model.configure_channel_thresholds(saved=threshold['values'])
        if restored != threshold:
            raise ValueError('Saved physical channel threshold identity differs')
    if state_sha256(model) != meta['parameter_sha256']:
        raise ValueError('Learned parameter hash differs')
    if any(layer_hash(model, i) != meta['frozen_layers'][str(i)] for i in (1, 2)):
        raise ValueError('Frozen lower layers differ')
    model.eval()
    identity = dict(task=task, classes=list(spec.classes), checkpoint_sha256=file_sha256(path),
                    checkpoint_metadata_sha256=expected_metadata_sha256,
                    parameter_sha256=meta['parameter_sha256'], profile=meta['preprocessing'],
                    model_settings=settings, channel_threshold_sha256=None if threshold is None else threshold['sha256'])
    identity['activation_sha256'] = hashlib.sha256(json.dumps(
        {key: identity[key] for key in ('profile', 'model_settings', 'channel_threshold_sha256')},
        sort_keys=True).encode()).hexdigest()
    return model, identity


def event_summaries(activity):
    events = activity.events
    if events.shape != (30, 400, 15, 15) or events.dtype != torch.uint8:
        raise ValueError('Expected30 ordered bins,400 channels,15x15 first-event maps')
    if bool((events > 1).any()) or bool((events.sum(dim=0) > 1).any()):
        raise ValueError('A spatial neuron emitted repeated first events')
    total = events.sum(dim=(-2, -1))
    regional = events.reshape(30, 400, 3, 5, 3, 5).sum(dim=(3, 5))
    if not torch.equal(total, regional.sum(dim=(-2, -1))) or bool((regional > 25).any()):
        raise ValueError('Nonoverlapping3x3 spatial sums do not match global counts')
    return dict(global_sum=total.cpu().numpy().astype(np.uint16),
                global_presence=(total > 0).cpu().numpy().astype(np.uint8),
                regional_sum=regional.cpu().numpy().astype(np.uint8))


class SharedFrozenExtractor:
    """Compute the common prefix once; preserve each case's own Conv3 and threshold."""
    def __init__(self, models):
        self.models = dict(models)
        if not self.models or any(m.training for m in self.models.values()):
            raise ValueError('Nonempty eval-mode sensory cases required')
        first = next(iter(self.models.values()))
        self.prefix = first
        self.initial_parameters = {name: state_sha256(m) for name, m in self.models.items()}
        self.initial_activation = {name: self.activation_signature(m) for name, m in self.models.items()}
        common = [layer_hash(first, i) for i in (1, 2)]
        for model in self.models.values():
            if ([layer_hash(model, i) for i in (1, 2)] != common
                    or (model.conv1_t, model.conv2_t) != (first.conv1_t, first.conv2_t)
                    or model.conv3.weight.device != first.conv3.weight.device):
                raise ValueError('Cases cannot share different lower weights/thresholds/devices')

    @staticmethod
    def activation_signature(model):
        values=getattr(model,'conv3_channel_thresholds',None)
        digest=None if values is None else hashlib.sha256(values.detach().cpu().numpy().tobytes()).hexdigest()
        return (float(model.conv1_t),float(model.conv2_t),float(model.conv3_t),digest)

    @torch.no_grad()
    def __call__(self, spikes, *, verify_full_paths=False):
        wave2 = self.prefix._layers(spikes, 2, training=False)[2][1]
        inputs = sf.pad(sf.pooling(wave2, 2, 2), (2, 2, 2, 2))
        result = {}
        for name, model in self.models.items():
            raw = model.conv3(inputs)
            if isinstance(model, IncomingMassVisionModel):
                threshold = model.conv3_channel_thresholds
                if threshold is None or threshold.device != raw.device:
                    raise ValueError('Saved physical thresholds absent or on wrong device')
                wave = torch.where(raw > threshold[None, :, None, None], raw, 0.).sign()
            else:
                wave, _ = sf.fire(raw, model.conv3_t, True)
            cumulative, events = _latched_first_crossings(wave)
            activity = Conv3Activity(raw, cumulative, events)
            if verify_full_paths:
                reference = model.extract_conv3(spikes)
                if any(not torch.equal(getattr(reference, key), getattr(activity, key))
                       for key in ('potentials', 'cumulative', 'events')):
                    raise ValueError('Shared-prefix route differs from full case inference')
            result[name] = event_summaries(activity)
        return result

    def verify_weights_unchanged(self):
        if {name: state_sha256(m) for name, m in self.models.items()} != self.initial_parameters:
            raise ValueError('Frozen sensory weights changed during extraction')
        if {name:self.activation_signature(m) for name,m in self.models.items()}!=self.initial_activation:
            raise ValueError('Frozen physical activation changed during extraction')
        return True
