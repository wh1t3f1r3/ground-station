"""Identify on/off keying of a narrow carrier without decoding its content."""

import numpy as np
from scipy.fft import next_fast_len

from constants.modulations import ModulationType


def carrier_evidence(iq, sample_rate, tone_hz):
    """Return the keying mode and whether a steady line is still plausible."""
    # Integrate coherently at the spectral peak. Two milliseconds smooths
    # sample noise while preserving the gaps between even fast hand-keyed marks.
    step = max(1, round(sample_rate * 0.002))
    count = len(iq) // step
    if count < 100:
        return None, True
    blocks = iq[: count * step].reshape(count, step)
    mixer = np.exp(-2j * np.pi * tone_hz * np.arange(step) / sample_rate)
    base = (blocks * mixer).mean(axis=1)
    level = np.abs(base)
    # Independent noise in the blocks can hide the keying pattern.
    # Changes persisting for 8 ms still contradict a steady carrier.
    mean = level.mean()
    residual = level - mean
    steady = np.mean(residual[:-4] * residual[4:]) <= 0.08 * mean**2
    mode = _keying_mode(blocks, mixer, base, level, sample_rate, tone_hz)
    return mode, bool(steady)


def _keying_mode(blocks, mixer, base, level, sample_rate, tone_hz):
    count, step = blocks.shape
    result = _key_pattern(level, step / sample_rate)
    if result:
        return result if _power_drops(blocks, mixer, level, tone_hz / sample_rate, result) else None

    # A weak mark can be buried in a single 2 ms estimate. Restore phase
    # continuity between blocks and integrate over 8 ms with a 2 ms hop.
    # Keep the original short-window decision for fast keying.
    base *= np.exp(-2j * np.pi * tone_hz * step * np.arange(count) / sample_rate)
    level = np.abs(np.convolve(base, np.ones(4) / 4, "valid"))
    result = _key_pattern(level, step / sample_rate, minimum=0.016)
    if result:
        return result if _power_drops(blocks, mixer, level, tone_hz / sample_rate, result) else None

    # At low SNR the magnitude has a positive bias even during silence.
    # A phase-continuous Morse station also allows coherent detection.
    # Never override a failed power check or infer generic OOK this way.
    marks = _coherent_morse(base, step / sample_rate)
    if marks is not None and _power_drops(
        blocks, mixer, marks, tone_hz / sample_rate, ModulationType.CW
    ):
        return ModulationType.CW
    return None


def _coherent_morse(base, interval):
    """Recover weak, phase-continuous Morse only when spaces resemble noise."""
    size = next_fast_len(4 * len(base))
    freq = np.fft.fftfreq(size)
    power = np.abs(np.fft.fft(base, size))
    peak = (power * (np.abs(freq) < 0.035)).argmax()
    if power[peak] < 0.42 * np.abs(base).sum():
        return None
    aligned = base * np.exp(-2j * np.pi * freq[peak] * np.arange(len(base)))
    aligned *= np.exp(-1j * np.angle(aligned.sum()))
    smooth = np.convolve(aligned.real, np.ones(6) / 6, "valid")
    high = np.percentile(smooth, 90)
    if high <= 0 or np.percentile(smooth, 10) > 0.12 * high:
        return None
    marks = smooth > high / 2
    level = marks.astype(float)
    if _key_pattern(level, interval, minimum=0.022) != ModulationType.CW:
        return None

    # Thresholding a fade also gives a binary pattern. Check the actual
    # levels and edge slopes before accepting the measured timing.
    edges = np.flatnonzero(np.diff(marks))
    edges = edges[(edges >= 3) & (edges + 4 < len(smooth))]
    if len(edges) < 7 or np.median(abs(smooth[edges + 4] - smooth[edges - 3])) < 0.65 * high:
        return None
    mean = smooth[marks].mean()
    if (
        mean < 0.7 * high
        or smooth[marks].std() > 0.24 * mean
        or smooth[~marks].mean() > 0.14 * high
    ):
        return None

    # Measure lag-one correlation well inside spaces. A residual tone
    # from another carrier or an FSK space is coherent, unlike white noise.
    off = np.convolve(1 - level, np.ones(10), "valid") == 10
    samples = aligned[7 : 7 + len(off)]
    pairs = off[1:] & off[:-1]
    if pairs.sum() < 32:
        return None
    before, after = samples[:-1][pairs], samples[1:][pairs]
    if abs(np.vdot(before, after)) > 0.35 * np.linalg.norm(before) * np.linalg.norm(after):
        return None
    return level


def _power_drops(blocks, mixer, level, cycles, mode):
    """Check that the signal disappears instead of switching frequency."""
    # Coherent averaging over 8 ms cancels tones spaced by multiples of
    # 125 Hz. Measure power in shorter intervals before averaging to keep
    # nearby FSK tones visible during an apparent space.
    width = max(1, len(mixer) // 4)
    count = len(mixer) // width
    rows = blocks[:, : count * width].reshape(len(blocks), count, width)
    subblocks = (rows * mixer[:width]).mean(axis=2)
    power = (np.abs(subblocks) ** 2).mean(axis=1)
    window = len(power) - len(level) + 1
    power = np.convolve(power, np.ones(window) / window, "valid")
    on = level > np.percentile(level, 90) / 2
    if np.median(power[~on]) >= 0.5 * np.median(power[on]):
        return False

    # Selective fading can make the other FSK tone look like a space.
    # Compare spectra of 16 ms frames entirely inside each state. An
    # unrelated steady neighbor should appear in both spectra.
    frames = np.lib.stride_tricks.sliding_window_view(on, 8)
    marks = frames.all(axis=1)
    spaces = ~frames.any(axis=1)
    if min(marks.sum(), spaces.sum()) < 4:
        return True

    # Restore mixer phase at each subblock, including any remainder
    # samples discarded when a block does not divide evenly.
    starts = np.arange(len(blocks))[:, None] * len(mixer) + np.arange(count) * width
    stream = (subblocks * np.exp(-2j * np.pi * cycles * starts)).ravel()
    # Align the frames with the centers of the smoothed level estimates.
    offset = (window - 1) * count // 2
    samples = np.lib.stride_tricks.sliding_window_view(stream[offset:], 8 * count)
    samples = samples[::count][: len(frames)]
    taper = np.hanning(8 * count)

    # Refine the mark frequency within half a frame bin. Otherwise a
    # coarse receiver FFT can shift the mark into the adjacent tone.
    t = np.arange(len(taper))
    shifts = np.arange(-8, 9) / (16 * len(taper))
    projections = np.exp(-2j * np.pi * shifts[:, None] * t)
    fine = (np.abs((samples[marks] * taper) @ projections.T) ** 2).mean(axis=0)
    samples = samples * projections[fine.argmax()]

    def spectrum(mask):
        return (np.abs(np.fft.fft(samples[mask] * taper, axis=1)) ** 2).mean(axis=0)

    off_power = spectrum(spaces)
    peak = int(off_power.argmax())
    floor = np.median(off_power)
    # With enough frames in both states a weak FSK space can stand
    # consistently above noise. Keep the stronger threshold for short
    # captures and Morse with residual key-up energy.
    frames_per_state = min(spaces.sum(), marks.sum())
    # Average power fluctuates less with more observations. Scale the
    # required excess like the standard error, with a floor because
    # neighboring frames overlap and are not independent.
    margin = (
        min(1.0, max(0.3, 3.5 / np.sqrt(frames_per_state))) if mode == ModulationType.OOK else 1.0
    )
    contrast = max(2.2, 1 + 3 * margin)
    if off_power[peak] <= (1 + 5 * margin) * floor:
        return True
    # Receiver gain can rise in the spaces. That lifts the noise and a
    # steady neighbor together, so compare the line relative to the floor.
    on_power = spectrum(marks)
    gain = max(1, floor / max(np.median(on_power), 1e-30))
    if off_power[peak] > contrast * gain * on_power[peak]:
        return False
    # Adjacent bins overlap under the Hann taper. A full rectangular
    # frame has a null one bin from the mark, revealing close FSK pairs.
    # Check down to roughly 30 baud (17 frames of 2 ms). Preserve the
    # stricter timing limit for Morse, which can have key-up leakage.
    runs = np.diff(np.flatnonzero(np.diff(on)))
    limit = 11 if mode == ModulationType.CW else 17
    # Repeated bits can push the lower
    # quartile above one symbol. The shortest complete run still
    # bounds the symbol period.
    short = runs.min() if mode == ModulationType.OOK else np.percentile(runs, 25)
    if peak in (1, len(taper) - 1) and short <= limit:
        line = np.exp(-2j * np.pi * peak * np.arange(len(taper)) / len(taper))
        adjacent = np.abs(samples @ line) ** 2
        if adjacent[spaces].mean() > contrast * gain * adjacent[marks].mean():
            return False
    return True


def _key_pattern(level, interval, minimum=0.008):
    high = np.percentile(level, 90)
    if high <= 0 or np.percentile(level, 10) > high * 0.15:
        return None
    # Reject smooth fading and ordinary AM. Both key states should be flat.
    if np.mean((level < high * 0.2) | (np.abs(level - high) < high * 0.2)) < 0.85:
        return None

    on = level > high / 2
    changes = np.flatnonzero(np.diff(on)) + 1
    # The snapshot can start and end partway through a mark or space.
    durations = np.diff(changes) * interval
    marks = durations[on[changes[:-1]]]
    spaces = durations[~on[changes[:-1]]]
    if len(marks) < 4 or len(spaces) < 3 or np.min(durations) < minimum:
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
