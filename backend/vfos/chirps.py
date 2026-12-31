"""Search a VFO for the repeated chirps and direction reversal of a LoRa preamble."""

from fractions import Fraction

import numpy as np
from scipy.signal import resample_poly

from demodulators.loraconfig import BANDWIDTHS, lora_bandwidth


def _preamble(samples, size, *, retry=True):
    # At one sample per chip an aligned or cyclically shifted chirp
    # collapses to a tone. The search need not begin on a symbol boundary.
    count = len(samples) // size
    if count < 9:
        return False
    rows = samples[: count * size].reshape(count, size)
    t = np.arange(size)
    reference = np.exp(1j * np.pi * t * (t / size - 1))
    power = np.abs(np.fft.fft(rows * reference.conj(), axis=1)) ** 2
    bins = np.argmax(power, axis=1)
    peak = power[np.arange(count), bins]
    # Require a coherent line above both noise and diffuse interference.
    strong = peak > max(0.045, 15 / size) * power.sum(axis=1)
    delta = (np.diff(bins) + size // 2) % size - size // 2
    pairs = strong[1:] & strong[:-1] & (np.abs(delta) <= 1)
    ends = np.flatnonzero(np.convolve(pairs.astype(int), np.ones(4), "valid") == 4) + 4
    if not len(ends):
        # A chirp split across symbols can produce two competing peaks.
        # Only retry when enough strong chirps exist, preserving all the
        # sync and direction checks on the shifted observations.
        if retry and np.count_nonzero(strong) >= 5:
            return _preamble(samples[size // 2 :], size, retry=False)
        return False

    # After the sync symbols expect two downchirps. Half-symbol offsets
    # let us verify both even when a window straddles a direction change.
    # Only test the end of each run, keeping long unbroken sweeps cheap.
    for end in ends[np.r_[np.diff(ends) > 1, True]]:
        for delay in (2, 3, 4, 5):
            for shift in (0, size // 2):
                start = (end + delay) * size + shift
                if start + 2 * size > len(samples):
                    continue
                chunk = samples[start : start + 2 * size].reshape(2, size)
                down = np.abs(np.fft.fft(chunk * reference, axis=1)) ** 2
                a, b = down.argmax(axis=1)
                if min(abs(a - b), size - abs(a - b)) <= 1 and np.all(
                    down.max(axis=1) > max(0.04, 13 / size) * down.sum(axis=1)
                ):
                    return True
    return False


def chirp_parameters(iq, rate, offset, span):
    """Return nominal bandwidth and spreading factor for conventional upchirp preambles."""
    mixed = None
    for bandwidth in BANDWIDTHS:
        if not bandwidth <= span < 2 * bandwidth:
            continue
        # Rounded decoder labels are not accurate enough to integrate
        # multiple long chirps. Use the same physical rate as the decoder.
        chip_rate = float(lora_bandwidth(bandwidth))
        if len(iq) * chip_rate < 9 * 128 * rate:
            continue
        ratio = Fraction(chip_rate / rate).limit_denominator(4096)
        if abs(float(ratio) * rate - chip_rate) > chip_rate * 1e-5:
            continue
        if mixed is None:
            mixed = iq * np.exp((-2j * np.pi * offset / rate) * np.arange(len(iq)))
        chips = resample_poly(mixed, ratio.numerator, ratio.denominator)
        for sf in range(7, 13):
            if _preamble(chips, 1 << sf):
                return bandwidth, sf, chip_rate / (1 << sf)
    return None
