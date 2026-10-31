"""Two label-free interventions on R-STDP learning competition.

These are controlled hypotheses, not reproductions of Diehl--Cook. Normalization
changes incoming synapses; winner-history changes only eligibility for plasticity.
Neither changes inference thresholds, invents spikes, or uses a target class to
decide which active channel is eligible. Reward still uses visual TRAIN labels.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from SpykeTorch import functional as sf

from .reward import RewardLearning


VARIANTS = ('synaptic_normalization', 'winner_history')


@torch.no_grad()
def normalize_filter_sums_(weight, target, channels=None):
    """Bounded multiplicative scaling, retaining exact zero synapses and aliases.

    Solve sum(min(1, scale*w)) = target for each requested output filter. A target
    beyond the positive synapse capacity fails explicitly rather than creating
    positive weights at zeros. float64 is used only for the projection arithmetic.
    """
    if weight.ndim < 2 or not weight.is_floating_point():
        raise ValueError('Expected floating output-filter weights')
    if not math.isfinite(float(target)) or target <= 0:
        raise ValueError('Positive finite normalization target required')
    indices = (torch.arange(len(weight), device=weight.device) if channels is None
               else torch.as_tensor(channels, dtype=torch.long, device=weight.device))
    if indices.ndim != 1 or not len(indices) or len(indices.unique()) != len(indices):
        raise ValueError('Distinct output filters required')
    if int(indices.min()) < 0 or int(indices.max()) >= len(weight):
        raise ValueError('Output filter index out of range')
    flat = weight[indices].reshape(len(indices), -1).double()
    if not bool(torch.isfinite(flat).all()) or bool(((flat < 0) | (flat > 1)).any()):
        raise ValueError('Normalization requires finite [0,1] synapses')
    capacity = (flat > 0).sum(dim=1)
    if bool((capacity < target).any()):
        raise ValueError('Normalization target exceeds positive synapse capacity')
    before = flat.sum(dim=1)
    low = torch.zeros((len(indices), 1), dtype=torch.float64, device=flat.device)
    high = torch.ones_like(low)
    for _ in range(64):
        missing = (flat * high).clamp_max(1).sum(dim=1) < target
        if not bool(missing.any()):
            break
        high[missing] *= 2
    else:
        raise ValueError('Could not bracket bounded synaptic normalization')
    for _ in range(40):
        middle = (low + high) / 2
        below = ((flat * middle).clamp_max(1).sum(dim=1) < target)[:, None]
        low = torch.where(below, middle, low)
        high = torch.where(below, high, middle)
    projected = (flat * ((low + high) / 2)).clamp_max(1).to(weight.dtype)
    error = (projected.double().sum(dim=1) - target).abs()
    if bool((error > max(1e-6, target * 1e-6)).any()):
        raise ValueError('Bounded synaptic projection failed its sum tolerance')
    weight[indices] = projected.reshape_as(weight[indices])
    after = projected.double().sum(dim=1)
    return dict(filters=len(indices), target=float(target),
                before_min=float(before.min()), before_max=float(before.max()),
                after_min=float(after.min()), after_max=float(after.max()),
                max_absolute_error=float(error.max()))


def winner_summary(counts, mapping):
    counts = np.asarray(counts, dtype=float)
    mapping = np.asarray(mapping, dtype=int)
    if counts.ndim != 1 or counts.shape != mapping.shape or (counts < 0).any():
        raise ValueError('Invalid learning winner counts')
    p = counts / counts.sum() if counts.sum() else np.zeros_like(counts)
    positive = p[p > 0]
    return dict(active_channels=int(np.count_nonzero(counts)), channels=len(counts),
                dominant_channel_fraction=float(p.max()),
                normalized_channel_entropy=float(-(positive*np.log(positive)).sum()/np.log(len(counts))),
                assigned_class_winner_counts=np.bincount(mapping, weights=counts).astype(int).tolist(),
                scope='TRAIN plasticity winners, not inference spikes or Wang responses')


class CompetitionRewardLearning(RewardLearning):
    def __init__(self, model, mapping, *, variant, history_tau=400., ap=.0004, an=-.0003):
        if variant not in VARIANTS or not math.isfinite(history_tau) or history_tau <= 0:
            raise ValueError('Unknown plasticity variant or invalid history timescale')
        super().__init__(model, mapping, family='rstdp', ap=ap, an=an)
        self.variant = variant
        self.history_tau = float(history_tau)
        self.history = torch.zeros(len(mapping), device=model.conv3.weight.device)
        # One label-free target, computed once from the frozen starting checkpoint.
        self.normalization_target = float(model.conv3.weight.detach().double().flatten(1).sum(1).mean())
        self.normalization_calls = 0
        self.initial_normalization = None
        if variant == 'synaptic_normalization':
            self.initial_normalization = normalize_filter_sums_(model.conv3.weight, self.normalization_target)
            self.normalization_calls += 1

    @torch.no_grad()
    def context(self, x):
        if self.variant != 'winner_history':
            return super().context(x)
        trace = self.model._layers(x, 3, training=False)
        inputs = sf.pad(sf.pooling(trace[2][1], 2, 2), (2, 2, 2, 2))
        physical = trace[3][2]
        # History is causal, label-free and decays on EVERY presentation, including
        # silence. Eligibility raises the local learning threshold; positive gain
        # alone would not change get_k_winners' earliest-spike priority.
        self.history.mul_(math.exp(-1 / self.history_tau))
        score = physical / (1 + self.history[None, :, None, None])
        score = torch.where(score > float(self.model.conv3_t), score, torch.zeros_like(score))
        inhibited = sf.pointwise_inhibition(score.clone())
        eligible = inhibited > 0
        potential = torch.where(eligible, physical, torch.zeros_like(physical))
        wave = potential.sign()
        winners = sf.get_k_winners(inhibited, 1, 0, inhibited.sign())
        if bool((wave > physical.sign()).any()):
            raise ValueError('Learning eligibility manufactured a spike')
        return inputs, potential, wave, winners

    @torch.no_grad()
    def update_context(self, inputs, potential, wave, winners, label):
        for channel, y, x in winners:
            if not bool((wave[:, channel, y, x] > 0).any()):
                raise ValueError('Plasticity winner has no genuine physical spike')
        choice = super().update_context(inputs, potential, wave, winners, label)
        if winners:
            channel = int(winners[0][0])
            if self.variant == 'winner_history':
                self.history[channel] += 1
            else:
                normalize_filter_sums_(self.model.conv3.weight, self.normalization_target, [channel])
                self.normalization_calls += 1
        return choice

    def metadata(self):
        return dict(super().metadata(), plasticity_variant=self.variant,
                    normalization_target=self.normalization_target,
                    normalization_calls=self.normalization_calls,
                    initial_normalization=self.initial_normalization,
                    history_tau_presentations=self.history_tau,
                    winner_history=self.history.detach().cpu().tolist(),
                    inference_uses_history=False, label_used_for_competition=False,
                    inference_thresholds_unchanged=True,
                    competition=winner_summary(self.winners, self.mapping),
                    hypothesis='Label-free bounded synaptic normalization or adaptive plasticity eligibility; not an exact Diehl-Cook replication')
