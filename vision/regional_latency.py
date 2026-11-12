"""Reorder an existing S1 wave across spatial regions at fixed spike budget."""


def regional_first_spikes(reference):
    """Interleave local latency percentiles while replaying the reference bin sizes.

    The input is the pinned encoder's actual cumulative wave. Its final support
    already reflects the original encoder's treatment of ties and remainders.
    Within each polarity and each of nine regions, earlier original bins keep
    priority. Flat coordinate order resolves exact ties deterministically.
    """
    import torch

    if reference.ndim != 4 or reference.shape[1] != 2 or reference.dtype != torch.uint8:
        raise ValueError("Expected an unsigned (bins, 2, height, width) S1 wave")
    bins, polarities, height, width = reference.shape
    if bins < 1 or min(height, width) < 3 or bool((reference > 1).any()) or bool(
        (reference[1:] < reference[:-1]).any()
    ):
        raise ValueError("Expected a binary cumulative first-spike wave")

    first = bins - reference.sum(dim=0)
    active = first.flatten() < bins
    # Preserve the reference's separate sparse policy, including a blank image.
    if int(active.sum()) < bins:
        return reference.clone()

    priorities = torch.full(first.shape, torch.inf, dtype=torch.float64, device=reference.device)
    ys = [i * height // 3 for i in range(4)]
    xs = [i * width // 3 for i in range(4)]
    for channel in range(polarities):
        for row in range(3):
            for column in range(3):
                index = (channel, slice(ys[row], ys[row+1]), slice(xs[column], xs[column+1]))
                local = first[index]
                present = local < bins
                times = local[present]
                if not times.numel():
                    continue
                order = torch.argsort(times, stable=True)
                rank = torch.empty_like(order)
                rank[order] = torch.arange(times.numel(), device=reference.device)
                priorities[index][present] = (rank.to(torch.float64) + .5) / times.numel()

    flat = first.flatten()
    indices = torch.nonzero(active, as_tuple=True)[0]
    order = torch.argsort(priorities.flatten()[indices], stable=True)
    assignment = torch.full_like(flat, bins)
    assignment[indices[order]] = torch.sort(flat[indices]).values
    clock = torch.arange(bins, device=reference.device)[:, None]
    wave = (clock >= assignment[None]).reshape(reference.shape).to(torch.uint8)
    if not torch.equal(wave[-1], reference[-1]) or not torch.equal(
        wave.flatten(1).sum(1), reference.flatten(1).sum(1)
    ):
        raise AssertionError("Regional ranking changed support or a reference bin budget")
    return wave
