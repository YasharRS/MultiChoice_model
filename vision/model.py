"""Checkpoint-compatible v31 network with a single inference path."""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import Parameter
from SpykeTorch import functional as sf, snn


def _latched_first_crossings(wave):
    """Latch the first observed threshold crossing without changing inference.

    SpykeTorch thresholds each bin independently. Finite-precision convolution
    can make a flag fall below threshold after an earlier crossing. A neuron
    has still fired once: later flag changes must neither erase nor repeat it.
    """
    if wave.ndim < 1 or wave.shape[0] == 0:
        raise ValueError("A nonempty time axis is required")
    if not bool(torch.all((wave == 0) | (wave == 1))):
        raise ValueError("Expected binary threshold spike-wave")
    cumulative = wave.to(torch.uint8).cummax(dim=0).values
    events = cumulative.clone()
    events[1:] = cumulative[1:] - cumulative[:-1]
    return cumulative, events


def first_crossing_events(wave):
    """Emit once at each neuron's first observed 1; counts are not rates in Hz."""
    return _latched_first_crossings(wave)[1]


@dataclass
class Conv3Activity:
    potentials: torch.Tensor
    cumulative: torch.Tensor
    events: torch.Tensor

    def summaries(self):
        return {
            "temporal_potentials": self.potentials.amax(dim=(-2, -1)),
            "temporal_event_counts": self.events.sum(dim=(-2, -1)),
        }


class VisionModel(nn.Module):
    """Original field names intentionally preserve the complete v31 state_dict.

    A time bin is an ordered latency bin, not a calibrated millisecond.
    Inference is non-leaky, at most one event per spatial neuron.
    """
    def __init__(self):
        super().__init__()
        self.conv1 = snn.Convolution(2, 4, 5, 0.8, 0.05)
        self.conv2 = snn.Convolution(4, 400, 16, 0.8, 0.05)
        self.conv3 = snn.Convolution(400, 400, 5, 0.8, 0.05)
        self.conv1_t, self.conv2_t, self.conv3_t = 10, 60, 2
        self.k1, self.r1 = 5, 3
        self.k2, self.r2 = 8, 1
        self.k3, self.r3 = 8, 1
        self.stdp1 = snn.STDP(self.conv1, (0.000004, -0.000003))
        self.stdp2 = snn.STDP(self.conv2, (0.00004, -0.00003))
        self.stdp3 = snn.STDP(self.conv3, (0.0004, -0.0003))
        self.max_ap = Parameter(torch.tensor([0.15]))
        self.spk_cnt1 = self.spk_cnt2 = self.spk_cnt3 = 0
        self.ctx = dict(input_spikes=None, potentials=None, output_spikes=None, winners=None)

    def save_data(self, input_spike, potentials, output_spikes, winners):
        self.ctx.update(input_spikes=input_spike, potentials=potentials,
                        output_spikes=output_spikes, winners=winners)

    def _training_output(self, layer, inputs, pot, wave):
        counter = getattr(self, f"spk_cnt{layer}") + 1
        if counter >= 500:
            counter = 0
            rule = getattr(self, f"stdp{layer}")
            ap = min(float(rule.learning_rate[0][0].item()) * 2, float(self.max_ap.item()))
            rule.update_all_learning_rate(ap, -0.75 * ap)
        setattr(self, f"spk_cnt{layer}", counter)
        pot = sf.pointwise_inhibition(pot)
        wave = pot.sign()
        winners = sf.get_k_winners(pot, getattr(self, f"k{layer}"),
                                  getattr(self, f"r{layer}"), wave)
        self.save_data(inputs, pot, wave, winners)
        return wave, pot

    def _layers(self, x, stop_layer=3, training=False):
        if x.ndim != 4 or x.shape[1] != 2:
            raise ValueError(f"Expected (T,2,H,W), received {tuple(x.shape)}")
        if stop_layer not in (1, 2, 3):
            raise ValueError("Layer must be 1, 2 or 3")
        # This is the ONLY initial spike-space pad. Zero means no spikes.
        inputs = sf.pad(x.float(), (2, 2, 2, 2), 0)
        trace = {}
        for layer in (1, 2, 3):
            raw = getattr(self, f"conv{layer}")(inputs)
            wave, thresholded = sf.fire(raw, getattr(self, f"conv{layer}_t"), True)
            trace[layer] = (raw, wave, thresholded)
            if layer == stop_layer:
                if training:
                    return self._training_output(layer, inputs, thresholded, wave)
                return trace
            if layer == 1:
                inputs = sf.pad(sf.pooling(wave, 7, 6), (1, 1, 1, 1))
            else:
                inputs = sf.pad(sf.pooling(wave, 2, 2), (2, 2, 2, 2))
        raise AssertionError("Unreachable")

    def forward(self, x, max_layer=3):
        if self.training:
            return self._layers(x, max_layer, training=True)
        trace = self._layers(x, max_layer)
        raw, wave, thresholded = trace[max_layer]
        if max_layer < 3:
            return wave, thresholded
        return raw.amax(dim=(-2, -1))  # (T,400), same as v31

    @torch.no_grad()
    def extract_conv3(self, x):
        if self.training:
            raise RuntimeError("Call model.eval() before extracting frozen evidence")
        raw, wave, _ = self._layers(x, 3)[3]
        cumulative, events = _latched_first_crossings(wave)
        return Conv3Activity(raw, cumulative, events)

    @torch.no_grad()
    def intermediate(self, x):
        if self.training:
            raise RuntimeError("Intermediate diagnostics require eval mode")
        return self._layers(x, 3)

    def stdp(self, layer_idx):
        if layer_idx not in (1, 2, 3):
            raise ValueError("Layer must be 1, 2 or 3")
        winners = self.ctx["winners"]
        if winners is None:
            raise RuntimeError("Run a training forward pass before STDP")
        if not len(winners):
            return False
        getattr(self, f"stdp{layer_idx}")(
            self.ctx["input_spikes"], self.ctx["potentials"],
            self.ctx["output_spikes"], winners)
        return True


# Compatibility for code importing the original notebook class name.
visionmoduleETHSELECTED = VisionModel
