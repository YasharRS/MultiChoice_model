"""Run the selected unit-weight, zero-bias pools using only frozen Conv3 events."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np


def apply_pure_softmax(first_bin, pools_path, *, checkpoint_sha256, activation_sha256):
    first = np.asarray(first_bin)
    if (first.ndim != 2 or first.shape[1] != 90000 or
            not np.issubdtype(first.dtype, np.integer) or
            first.min(initial=0) < 0 or first.max(initial=0) > 30):
        raise ValueError("Expected first_bin[N,90000], with 0=silent and 1..30=first event.")
    with np.load(pools_path, allow_pickle=False) as model:
        if str(model["checkpoint_sha256"].item()) != checkpoint_sha256:
            raise ValueError("Visual checkpoint differs from the selected pools.")
        if str(model["activation_sha256"].item()) != activation_sha256:
            raise ValueError("Visual activation identity differs from the selected pools.")
        if not np.array_equal(model["geometry"], [30, 400, 15, 15]):
            raise ValueError("Conv3 geometry differs.")
        if (not bool(model["coefficients_are_all_one"].item()) or
                not bool(model["bias_is_zero"].item()) or
                bool(model["nominal_noise_required"].item()) or
                bool(model["pool_size_normalization"].item()) or
                float(model["softmax_temperature"].item()) != 1.):
            raise ValueError("Expected exact unit coefficients, zero bias, fixed temperature 1.")
        classes = model["classes"].copy()
        counts = np.zeros((len(first), 30, len(classes)), dtype=np.int32)
        for c, name in enumerate(classes.tolist()):
            ids = model[f"{name}_neuron_ids_0"]
            if (len(ids) == 0 or len(np.unique(ids)) != len(ids) or
                    np.any(ids < 0) or np.any(ids >= 90000)):
                raise ValueError("Invalid physical neuron IDs.")
            values = first[:, ids]
            for b in range(1, 31):
                counts[:, b-1, c] = (values == b).sum(1)
    score = counts.sum(1)
    exponential = np.exp(score-score.max(1, keepdims=True))
    return dict(classes=classes, first_event_counts_by_bin=counts, summed_input=score,
                choice_probability=exponential/exponential.sum(1, keepdims=True),
                bias=np.zeros(len(classes)), nominal_noise_required=np.array(False),
                units=np.array("Unit first-event counts; no native membrane current or Wang output."))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--pools", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with np.load(args.cache, allow_pickle=False) as cache:
        result = apply_pure_softmax(cache["first_bin"], args.pools,
            checkpoint_sha256=str(cache["checkpoint_sha256"].item()),
            activation_sha256=str(cache["activation_sha256"].item()))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **result)


if __name__ == "__main__":
    main()
