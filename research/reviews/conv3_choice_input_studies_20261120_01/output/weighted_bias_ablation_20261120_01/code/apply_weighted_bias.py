"""Shared Conv3 weighted readout with one fixed bias per response option.

Bias is applied once to the final image logits. It is not counted as a Conv3
spike and is not injected into each of the 30 temporal bins. This module does
not specify a physical bias-current schedule or run Gaussian/Poisson/Wang.
"""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np


def apply_weighted_bias(first_bin, model_path, *, checkpoint_sha256, activation_sha256):
    first = np.asarray(first_bin)
    if (first.ndim != 2 or first.shape[1] != 90000 or
            not np.issubdtype(first.dtype, np.integer) or
            first.min(initial=0) < 0 or first.max(initial=0) > 30):
        raise ValueError("Expected first_bin[N,90000] with 0=silent and 1..30=first event.")
    with np.load(model_path, allow_pickle=False) as model:
        if (str(model["checkpoint_sha256"].item()) != checkpoint_sha256 or
                str(model["activation_sha256"].item()) != activation_sha256):
            raise ValueError("Visual checkpoint or activation identity differs.")
        if not np.array_equal(model["geometry"], [30, 400, 15, 15]):
            raise ValueError("Conv3 geometry differs.")
        if bool(model["nominal_noise_required"].item()) or bool(model["bias_is_noise_specific"].item()):
            raise ValueError("Expected fixed noise-independent option biases and pools.")
        classes = model["classes"].copy()
        bias = model["bias_centered"].copy()
        nonnegative_bias = model["bias_nonnegative_equivalent"].copy()
        if bias.shape != (len(classes),) or not np.isfinite(bias).all():
            raise ValueError("Invalid option bias.")
        events = np.zeros((len(first), 30, len(classes)))
        for c, name in enumerate(classes.tolist()):
            ids = model[f"{name}_neuron_ids_0"]
            weights = model[f"{name}_weights"]
            if (len(ids) != len(weights) or len(np.unique(ids)) != len(ids) or
                    np.any(ids < 0) or np.any(ids >= 90000) or
                    not np.isfinite(weights).all() or np.any(weights < 0)):
                raise ValueError("Invalid neuron IDs or nonnegative weights.")
            first_events = first[:, ids]
            for b in range(1, 31):
                events[:, b-1, c] = (first_events == b) @ weights
    neural = events.sum(1)
    logits = neural+bias
    nonnegative_score = neural+nonnegative_bias
    exp_score = np.exp(logits-logits.max(1, keepdims=True))
    return dict(classes=classes, neural_first_event_by_bin=events,
                neural_summed_input=neural, bias_centered=bias,
                bias_nonnegative_equivalent=nonnegative_bias, logits=logits,
                nonnegative_score_equivalent=nonnegative_score,
                choice_probability=exp_score/exp_score.sum(1, keepdims=True),
                units=np.array("Dimensionless readout logits; bias is a final statistical offset, not a Conv3 event or membrane current."))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with np.load(args.cache, allow_pickle=False) as cache:
        result = apply_weighted_bias(cache["first_bin"], args.model,
            checkpoint_sha256=str(cache["checkpoint_sha256"].item()),
            activation_sha256=str(cache["activation_sha256"].item()))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **result)


if __name__ == "__main__":
    main()
