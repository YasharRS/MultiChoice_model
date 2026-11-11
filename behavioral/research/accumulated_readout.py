"""Read causal accumulated population spikes from complete Wang trajectories."""

from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


DT_MS = .1
ONSET_MS = 50
WINDOW_MS = 1000
STEP_MS = 5
DWELL_MS = 50
POOL_SIZE = 240


@dataclass(frozen=True)
class AccumulatedSpikes:
    elapsed_ms: np.ndarray
    leader: np.ndarray
    strength: np.ndarray
    gap_hz: np.ndarray
    terminal_leader: np.ndarray
    terminal_tie: np.ndarray
    terminal_silent: np.ndarray


def accumulate(counts, clock):
    """Use a 5 ms observation grid over actual 0.1 ms population counts."""
    onset = round(ONSET_MS / DT_MS)
    elapsed_ms = np.arange(STEP_MS, WINDOW_MS + STEP_MS, STEP_MS)
    sample = (elapsed_ms / DT_MS).round().astype(int)
    stop = onset + sample[-1]
    if (counts.ndim != 3 or counts.shape[1] < 2 or counts.shape[-1] <= stop
            or clock.shape != (counts.shape[-1],) or counts.dtype.kind not in "ui"
            or np.min(counts) < 0 or np.max(counts) > POOL_SIZE
            or not np.allclose(clock, np.arange(len(clock)) * DT_MS, rtol=0, atol=1e-8)):
        raise ValueError("Expected full discrete population counts on the archived 0.1 ms clock")
    sums = np.cumsum(counts[:, :, onset:stop + 1], axis=-1, dtype=np.int64)[:, :, sample]
    top = np.partition(sums, -2, axis=1)[:, -2:]
    difference = top[:, 1] - top[:, 0]
    winner = np.where(difference > 0, np.argmax(sums, axis=1), -1)
    raw = difference / np.sqrt(np.maximum(1, top.sum(axis=1)))
    points = DWELL_MS // STEP_MS + 1
    windows = sliding_window_view(winner, points, axis=-1)
    unique = (windows[:, :, -1] >= 0) & np.all(windows == windows[:, :, -1:], axis=-1)
    sustained = np.zeros_like(raw)
    sustained[:, points - 1:] = np.where(unique, sliding_window_view(raw, points, axis=-1).min(axis=-1), 0)
    terminal_silent = top[:, 1, -1] == 0
    terminal_tie = (winner[:, -1] < 0) & ~terminal_silent
    return AccumulatedSpikes(elapsed_ms, winner, sustained,
        difference / (POOL_SIZE * elapsed_ms[None, :] / 1000.),
        winner[:, -1], terminal_tie, terminal_silent)


def eligible_times(data, exposure_ms):
    if not (0 <= exposure_ms <= WINDOW_MS - DWELL_MS) or exposure_ms % STEP_MS:
        raise ValueError("Exposure must leave one full dwell on the registered time grid")
    return data.elapsed_ms >= exposure_ms + DWELL_MS


def background_boundary(data, exposure_ms):
    """Choose a label-free bound with at most one unique background response."""
    peaks = np.max(data.strength[:, eligible_times(data, exposure_ms)], axis=1)
    if len(peaks) < 2:
        raise ValueError("At least two background trajectories required")
    return max(1., float(np.sort(peaks)[-2]))


def decide(data, exposure_ms, boundary):
    if not np.isfinite(boundary) or boundary <= 0:
        raise ValueError("A positive finite accumulated-spike boundary is required")
    possible = eligible_times(data, exposure_ms)[None, :] & (data.strength > boundary)
    chose = np.any(possible, axis=1)
    tick = np.argmax(possible, axis=1)
    index = np.arange(len(chose))
    choice = np.where(chose, data.leader[index, tick], -1)
    tie = ~chose & data.terminal_tie
    return np.stack((choice, tie, ~chose & ~tie, np.where(chose, data.elapsed_ms[tick] / 1000., np.nan),
                     np.where(chose, data.gap_hz[index, tick], np.nan)), axis=1)
