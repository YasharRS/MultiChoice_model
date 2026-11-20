"""Portable, human-free rate generator for the fixed weighted Conv3 inputs.

Rates are Hz per selective Wang neuron. Gaussian rate noise is shared inside
an option pool, independent across options/images/repetitions, and held for one
visual bin. Entirely silent visual bins and padded slots remain zero. Poisson
spikes are to be generated once by the target circuit's independent sources.
"""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import numpy as np

DT_MS = .1
ON_MS, OFF_MS, DURATION_MS = 50., 550., 3000.
TICK_EDGES = np.rint(np.linspace(ON_MS, OFF_MS, 31)/DT_MS).astype(np.int64)
WIDTHS = np.diff(TICK_EDGES)
SECONDS = WIDTHS*DT_MS/1000
SEED = 2026112009
MODES = ("poisson_only", "gaussian_poisson")


def image_keys(task, source_ids, noise_levels, model_sha256):
    result = []
    for i, (source, noise) in enumerate(zip(source_ids, noise_levels)):
        text = f"weighted-wang-input-v1|{SEED}|{task}|{i}|{source}|{float(noise):.12g}|{model_sha256}"
        result.append(int.from_bytes(sha256(text.encode("utf-8")).digest()[:8], "little"))
    return np.asarray(result, dtype=np.uint64)


def splitmix64(counter):
    with np.errstate(over="ignore"):
        value = np.asarray(counter, dtype=np.uint64)+np.uint64(0x9E3779B97F4A7C15)
        value = (value ^ (value >> np.uint64(30)))*np.uint64(0xBF58476D1CE4E5B9)
        value = (value ^ (value >> np.uint64(27)))*np.uint64(0x94D049BB133111EB)
        return value ^ (value >> np.uint64(31))


def normal_draws(keys, repetitions, n_options):
    """Stateless Box-Muller draws; independent of batch order and chunking."""
    keys, repetitions = np.asarray(keys, dtype=np.uint64), np.asarray(repetitions)
    if keys.ndim != 1 or repetitions.shape != keys.shape or not np.issubdtype(repetitions.dtype, np.integer) or np.any(repetitions < 0):
        raise ValueError("One nonnegative integer repetition for every image key is required.")
    with np.errstate(over="ignore"):
        counter = ((repetitions.astype(np.uint64)[:, None, None]*np.uint64(30)
                    +np.arange(30, dtype=np.uint64)[None, :, None])*np.uint64(n_options)
                   +np.arange(n_options, dtype=np.uint64)[None, None, :])
        first = splitmix64(counter+keys[:, None, None])
        second = splitmix64(counter+keys[:, None, None]+np.uint64(0xD2B74407B1CE6E93))
    u = ((first >> np.uint64(11)).astype(float)+.5)*2.**-53
    v = ((second >> np.uint64(11)).astype(float)+.5)*2.**-53
    return np.sqrt(-2*np.log(u))*np.cos(2*np.pi*v)


def load_capsule(path):
    with np.load(path, allow_pickle=False) as archive:
        capsule = {key: archive[key] for key in archive.files}
    events, classes = capsule["weighted_first_event_by_bin"], capsule["classes"]
    if (events.ndim != 3 or events.shape[1:] != (30, len(classes)) or len(classes) not in (3, 4)
            or not np.isfinite(events).all() or np.any(events < 0)):
        raise ValueError("Expected nonnegative weighted first-event inputs [image,30,K].")
    if not bool(capsule["bias_is_zero"].item()) or bool(capsule["nominal_noise_required"].item()):
        raise ValueError("Expected the fixed noise-independent, zero-bias input model.")
    if len(capsule["image_keys"]) != len(events):
        raise ValueError("Input identity keys do not match the image order.")
    return capsule


def bin_rates(capsule, image_indices, repetition_ids=0, *, mode="poisson_only", mu0=1., sigma_hz=4.):
    if mode not in MODES:
        raise ValueError("Unknown input mode.")
    if np.ndim(mu0) or np.ndim(sigma_hz) or not np.isfinite(mu0) or mu0 <= 0 or not np.isfinite(sigma_hz) or sigma_hz < 0:
        raise ValueError("One finite positive task-wide gain and nonnegative shared sigma in Hz are required.")
    ids = np.asarray(image_indices)
    if ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer) or np.any(ids < -1) or np.any(ids >= len(capsule["image_keys"])):
        raise ValueError("Image indices must be valid integers; -1 is an explicitly padded empty slot.")
    repetition = np.broadcast_to(np.asarray(repetition_ids), ids.shape)
    if not np.issubdtype(repetition.dtype, np.integer) or np.any(repetition < 0):
        raise ValueError("Repetition IDs must be nonnegative integers.")
    valid = ids >= 0
    safe = np.maximum(ids, 0)
    events = capsule["weighted_first_event_by_bin"][safe]
    result = events/SECONDS[None, :, None]*float(mu0)
    if mode == "gaussian_poisson" and sigma_hz > 0:
        draws = normal_draws(capsule["image_keys"][safe], repetition, result.shape[2])
        active = events.sum(2) > 0
        result = np.maximum(result+float(sigma_hz)*draws*active[:, :, None], 0.)
    result[~valid] = 0.
    if not np.isfinite(result).all() or np.any(result < 0) or np.any(result*DT_MS/1000 > 1):
        raise ValueError("Rate is outside the native source domain; no high-rate clipping is applied.")
    return result


def materialize_schedule(capsule, image_indices, repetition_ids=0, *, mode="poisson_only", mu0=1., sigma_hz=4.):
    rates = bin_rates(capsule, image_indices, repetition_ids, mode=mode, mu0=mu0, sigma_hz=sigma_hz)
    schedule = np.zeros((round(DURATION_MS/DT_MS), len(rates), rates.shape[2]), dtype=float)
    for b, (start, stop) in enumerate(zip(TICK_EDGES[:-1], TICK_EDGES[1:])):
        schedule[start:stop] = rates[:, b]
    return schedule


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--capsule", type=Path, required=True)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--indices", type=int, nargs="+", required=True)
    parser.add_argument("--repeat", type=int, default=0)
    parser.add_argument("--mu0", type=float, default=1.)
    parser.add_argument("--sigma-hz", type=float, default=4.)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    capsule = load_capsule(args.capsule)
    values = materialize_schedule(capsule, args.indices, args.repeat, mode=args.mode, mu0=args.mu0, sigma_hz=args.sigma_hz)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, rates_hz=values, classes=capsule["classes"], image_indices_0=np.array(args.indices),
                        repetition_id=np.array(args.repeat), mode=np.array(args.mode), mu0=np.array(args.mu0),
                        effective_sigma_hz=np.array(args.sigma_hz if args.mode == "gaussian_poisson" else 0.),
                        dt_ms=np.array(DT_MS), stimulus_on_ms=np.array(ON_MS), stimulus_off_ms=np.array(OFF_MS),
                        already_physical_Hz=np.array(True), requires_additional_gain=np.array(False))


if __name__ == "__main__":
    main()
