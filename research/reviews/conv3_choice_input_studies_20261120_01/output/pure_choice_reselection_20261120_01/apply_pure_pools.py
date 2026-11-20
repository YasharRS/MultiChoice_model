"""Apply the fixed unit-coefficient Conv3 pools; no human/noise input required."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np


def apply(first_bin, pools_path, checkpoint_sha256, activation_sha256):
    values = np.asarray(first_bin)
    if (values.ndim != 2 or values.shape[1] != 90000 or
            not np.issubdtype(values.dtype, np.integer) or
            values.min(initial=0) < 0 or values.max(initial=0) > 30):
        raise ValueError("Expected first_bin[N,90000] with zero=silent and bins 1..30.")
    with np.load(pools_path, allow_pickle=False) as pool:
        if str(pool["checkpoint_sha256"].item()) != checkpoint_sha256:
            raise ValueError("Visual checkpoint identity differs from the selected pools.")
        if str(pool["activation_sha256"].item()) != activation_sha256:
            raise ValueError("Visual activation identity differs from the selected pools.")
        if not np.array_equal(pool["geometry"], [30, 400, 15, 15]):
            raise ValueError("Unexpected Conv3 geometry.")
        if not bool(pool["coefficients_are_all_one"].item()) or not bool(pool["bias_is_zero"].item()):
            raise ValueError("Expected the pure unit-coefficient, zero-bias model.")
        classes = pool["classes"].copy()
        counts = np.zeros((len(values), 30, len(classes)), dtype=np.int32)
        for c, name in enumerate(classes.tolist()):
            ids = pool[f"{name}_neuron_ids_0"]
            if len(ids) == 0 or len(np.unique(ids)) != len(ids):
                raise ValueError("Empty or duplicated physical neuron IDs within a pool.")
            events = values[:, ids]
            for b in range(1, 31):
                counts[:, b-1, c] = (events == b).sum(1)
    return dict(classes=classes, first_event_counts_by_bin=counts,
                summed_input=counts.sum(1),
                units=np.array("Unit-coefficient first-event counts; not membrane current in pA."),
                nominal_noise_required=np.array(False))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--pools", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with np.load(args.cache, allow_pickle=False) as cache:
        output = apply(cache["first_bin"], args.pools,
                       str(cache["checkpoint_sha256"].item()),
                       str(cache["activation_sha256"].item()))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **output)


if __name__ == "__main__":
    main()
