"""Targeted local controls after inspecting inherited Conv3 synaptic masses.

No small synapse is amplified into activity. The three-choice control changes
physical thresholds explicitly; the four-choice control only shrinks filter
weights that exceed a fixed incoming-synapse budget. Neither equalizes responses
per image, class or noise level. Visual TRAIN alone provides reinforcement.
"""
from __future__ import annotations
import hashlib
import math
import torch
from .model import VisionModel
from .reward import RewardLearning


@torch.no_grad()
def cap_filter_sums_(weight, cap, channels=None):
    if weight.ndim < 2 or not math.isfinite(float(cap)) or cap <= 0:
        raise ValueError('Finite positive synaptic cap required')
    ids = torch.arange(len(weight), device=weight.device) if channels is None else torch.as_tensor(channels, device=weight.device, dtype=torch.long)
    if ids.ndim != 1 or not len(ids) or len(ids.unique()) != len(ids) or int(ids.min()) < 0 or int(ids.max()) >= len(weight):
        raise ValueError('Distinct valid filter indices required')
    values = weight[ids]
    if not bool(torch.isfinite(values).all()) or bool(((values < 0) | (values > 1)).any()):
        raise ValueError('Finite bounded synapses required')
    sums = values.double().flatten(1).sum(1)
    scale = torch.minimum(torch.ones_like(sums), float(cap)/sums.clamp_min(torch.finfo(torch.float64).tiny))
    after = (values.double() * scale.reshape((-1,) + (1,)*(values.ndim-1))).to(values.dtype)
    if bool((after > values).any()) or bool((after.double().flatten(1).sum(1) > cap+max(1e-6,cap*1e-6)).any()):
        raise ValueError('Synaptic cap amplified a weight or exceeded its budget')
    weight[ids] = after
    return dict(cap=float(cap), filters=len(ids), filters_shrunk=int((scale < 1).sum()),
        minimum_scale=float(scale.min()), amplification_allowed=False,
        before_max=float(sums.max()), after_max=float(after.double().flatten(1).sum(1).max()))


class SynapticBudgetLearning(RewardLearning):
    def __init__(self, model, mapping, *, ap=.0004, an=-.0003):
        super().__init__(model,mapping,family='rstdp',ap=ap,an=an)
        self.cap=float(model.conv3.weight.detach().double().flatten(1).sum(1).mean())
        self.initial_cap=cap_filter_sums_(model.conv3.weight,self.cap)
        self.cap_calls=1

    @torch.no_grad()
    def update_context(self,inputs,potential,wave,winners,label):
        result=super().update_context(inputs,potential,wave,winners,label)
        if winners:
            cap_filter_sums_(self.model.conv3.weight,self.cap,[int(winners[0][0])])
            self.cap_calls+=1
        return result

    def metadata(self):
        return dict(super().metadata(),plasticity_variant='synaptic_budget',
            incoming_sum_cap=self.cap,cap_calls=self.cap_calls,initial_cap=self.initial_cap,
            synaptic_amplification=False,label_used_for_competition=False,
            inference_thresholds_unchanged=True)


class IncomingMassVisionModel(VisionModel):
    """Checkpoint-compatible weights with explicit, separately saved thresholds.

    Configure once from the frozen initial weights or restore the SAVED array.
    Never recompute thresholds from learned weights when reloading a checkpoint.
    The array is not a parameter/state_dict entry, like the original scalar
    thresholds; its SHA must be included in every evidence-cache identity.
    """
    def __init__(self):
        super().__init__()
        self.conv3_channel_thresholds=None

    @torch.no_grad()
    def configure_channel_thresholds(self, *, fraction=None, saved=None):
        if (fraction is None)==(saved is None):
            raise ValueError('Provide initial mass fraction OR saved thresholds')
        if saved is None:
            if not math.isfinite(fraction) or not 0 < fraction < 1:
                raise ValueError('Mass fraction must be inside (0,1)')
            mass=self.conv3.weight.detach().double().flatten(1).sum(1)
            values=torch.minimum(mass*fraction,torch.full_like(mass,float(self.conv3_t))).float()
        else:
            values=torch.as_tensor(saved,dtype=torch.float32,device=self.conv3.weight.device)
        if values.shape!=(400,) or not bool(torch.isfinite(values).all()) or bool(((values<=0)|(values>float(self.conv3_t))).any()):
            raise ValueError('Invalid physical per-channel thresholds')
        self.conv3_channel_thresholds=values.detach().clone()
        return self.channel_threshold_metadata()

    def channel_threshold_metadata(self):
        values=self.conv3_channel_thresholds
        if values is None:raise RuntimeError('Configure or restore physical thresholds first')
        return dict(schema='fixed_incoming_mass_thresholds_v1',values=values.cpu().tolist(),
            sha256=hashlib.sha256(values.cpu().numpy().tobytes()).hexdigest(),
            minimum=float(values.min()),maximum=float(values.max()),
            scalar_cap=float(self.conv3_t),frozen_during_training=True,
            source='Frozen INITIAL checkpoint incoming masses; label-free; restore saved values with trained checkpoint',
            cache_identity_requires_threshold_sha256=True)

    def _layers(self,x,stop_layer=3,training=False):
        if stop_layer!=3:return super()._layers(x,stop_layer,training)
        trace=super()._layers(x,3,training=False)
        values=self.conv3_channel_thresholds
        if values is None or values.device!=trace[3][0].device:
            raise RuntimeError('Physical channel thresholds absent or on another device')
        raw=trace[3][0]
        thresholded=torch.where(raw>values[None,:,None,None],raw,torch.zeros_like(raw))
        wave=thresholded.sign()
        trace[3]=(raw,wave,thresholded)
        if training:
            from SpykeTorch import functional as sf
            inputs=sf.pad(sf.pooling(trace[2][1],2,2),(2,2,2,2))
            return self._training_output(3,inputs,thresholded,wave)
        return trace
