"""Explicit 500 ms sensory schedule and first-crossing Wang decoder."""

import hashlib
import json
import math
from numbers import Real

import numpy as np

from bridge.schedule import construct_schedule
from decision.readout import causal_rates, threshold_readout


SCHEMA = "roshan_wang_native_protocol_v1"
ONSET_MS = 50.
DURATION_MS = 500.
RATE_WINDOW_MS = 50.
LEGACY_DURATION_MS = 1000.
DOSE_POLICIES = ("keep_rate", "preserve_expected_events")


def make_protocol(*, threshold_hz=25., rate_dose="preserve_expected_events"):
    if (isinstance(threshold_hz, bool) or not isinstance(threshold_hz, Real)
            or not math.isfinite(threshold_hz) or threshold_hz <= 0. or rate_dose not in DOSE_POLICIES):
        raise ValueError("Expected a finite positive first-crossing threshold and registered dose policy")
    body = dict(schema=SCHEMA, stimulus_onset_ms=ONSET_MS, stimulus_duration_ms=DURATION_MS,
                rate_window_ms=RATE_WINDOW_MS, decision_rule="first_strict_threshold_crossing",
                threshold_hz=float(threshold_hz), rate_dose=rate_dose)
    digest = hashlib.sha256(json.dumps(body, sort_keys=True, allow_nan=False).encode()).hexdigest()
    return dict(body, protocol_sha256=digest)


def validate_protocol(protocol):
    if (not isinstance(protocol, dict) or "threshold_hz" not in protocol or "rate_dose" not in protocol
            or protocol != make_protocol(threshold_hz=protocol["threshold_hz"], rate_dose=protocol["rate_dose"])):
        raise ValueError("Native protocol settings do not match their registered hash")
    return protocol


def bin_ticks(dt_ms, duration_ms):
    """Use the same rounded physical boundaries as the existing native schedule."""
    return np.rint(np.linspace(ONSET_MS, ONSET_MS + duration_ms, 31) / dt_ms).astype(int)


def stimulus_schedule(evidence, gain_hz, cfg, protocol, *, control=False):
    validate_protocol(protocol)
    if (cfg.dt_ms != .1 or cfg.duration_ms != 3000. or cfg.stim_on_ms != ONSET_MS
            or cfg.stim_off_ms != ONSET_MS + DURATION_MS):
        raise ValueError("Short stimulus needs the registered native integration clock")
    boundaries = bin_ticks(cfg.dt_ms, DURATION_MS)
    values = np.asarray(evidence, dtype=np.float64)
    if values.shape != (cfg.batch_size, 30, cfg.n_choices):
        raise ValueError("The short stimulus uses all 30 evidence bins of every physical slot and class")
    if not control and protocol["rate_dose"] == "preserve_expected_events":
        # Physical controls already specify the intended Hz. Compensate the
        # shorter tick widths only for image evidence, including image anchors.
        widths = np.diff(bin_ticks(cfg.dt_ms, LEGACY_DURATION_MS)) / np.diff(boundaries)
        values = values * widths[None, :, None]
    schedule = construct_schedule(values, gain_hz, dt_ms=cfg.dt_ms, duration_ms=cfg.duration_ms,
                                  onset_ms=ONSET_MS, offset_ms=ONSET_MS + DURATION_MS)
    if (schedule[:boundaries[0]].any() or schedule[boundaries[-1]:].any()
            or not np.array_equal(schedule[boundaries[:-1]], (values * gain_hz).transpose(1, 0, 2))):
        raise ValueError("Short sensory schedule or per-class rates changed")
    return schedule


def decode(pool_counts, time_ms, cfg, protocol):
    validate_protocol(protocol)
    rates = causal_rates(pool_counts, dt_ms=cfg.dt_ms, pool_size=cfg.pool_size, window_ms=RATE_WINDOW_MS)
    return threshold_readout(rates, time_ms, threshold_hz=protocol["threshold_hz"], stimulus_on_ms=ONSET_MS)
