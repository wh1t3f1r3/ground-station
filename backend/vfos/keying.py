"""Identify on/off keying of a narrow carrier without decoding its content."""

import numpy as np

from constants.modulations import ModulationType


def keyed_carrier(iq, sample_rate, tone_hz):
    """Return CW only for repeated Morse-like marks and spaces at a shared speed."""
    # Integrate coherently at the spectral peak. Two milliseconds smooths
    # sample noise while preserving the gaps between even fast hand-keyed marks.
    step = max(1, round(sample_rate * 0.002))
    count = len(iq) // step
    if count < 100:
        return None
    blocks = iq[: count * step].reshape(count, step)
    mixer = np.exp(-2j * np.pi * tone_hz * np.arange(step) / sample_rate)
    level = np.abs((blocks * mixer).mean(axis=1))
    high = np.percentile(level, 90)
    if high <= 0 or np.percentile(level, 10) > high * 0.15:
        return None
    # Reject smooth fading and ordinary AM. Both key states should be flat.
    if np.mean((level < high * 0.2) | (np.abs(level - high) < high * 0.2)) < 0.85:
        return None

    on = level > high / 2
    changes = np.flatnonzero(np.diff(on)) + 1
    # The snapshot can start and end partway through a mark or space.
    durations = np.diff(changes) * step / sample_rate
    marks = durations[on[changes[:-1]]]
    spaces = durations[~on[changes[:-1]]]
    if len(marks) < 4 or len(spaces) < 3 or np.min(durations) < 0.008:
        return None

    # Equal pulses, packet bursts and repeating beacons are often OOK.
    # Require both dots and dashes, and at least one letter or word gap.
    unit = np.median(marks[marks < 1.6 * marks.min()])
    if 0.022 <= unit <= 0.24:
        dots = np.abs(marks / unit - 1) < 0.3
        dashes = np.abs(marks / unit - 3) < 0.6
        gaps = spaces / unit
        valid_gaps = np.minimum.reduce([np.abs(gaps - k) / k for k in (1, 3, 7)]) < 0.3
        if (
            np.all(dots | dashes)
            and dots.sum() >= 2
            and dashes.sum() >= 2
            and np.all(valid_gaps)
            and np.any(gaps < 1.3)
            and np.any(gaps > 2)
        ):
            return ModulationType.CW
    return ModulationType.OOK
