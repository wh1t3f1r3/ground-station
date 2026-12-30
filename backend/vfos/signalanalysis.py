"""Read-only measurements on one contiguous IQ snapshot around a manual VFO."""

from dataclasses import dataclass
from math import isfinite, log10

import numpy as np
from scipy.signal import welch

from common.iqsamples import require_complex64
from constants.modulations import ModulationType
from vfos.keying import keyed_carrier

MAX_SAMPLES = 1_048_576
MIN_SAMPLES = 32768


@dataclass(frozen=True)
class SignalAnalysis:
    status: str
    samples: int
    resolution_hz: float
    peak_above_noise_db: float | None = None
    offset_hz: float | None = None
    bandwidth_hz: float | None = None
    snr_db: float | None = None
    candidate: str | None = None
    baud_rate: float | None = None
    deviation_hz: float | None = None
    agreeing_windows: int | None = None


@dataclass(frozen=True)
class _Hint:
    mode: str
    baud: float | None = None
    deviation: float | None = None


def _symbol_clock(edges, sample_rate, bandwidth):
    """Find the repetition rate of transitions, including clocks between FFT bins."""
    # Random payloads skip symbol boundaries, but transitions that do occur
    # share a clock. A long run of the same symbol is insufficient evidence.
    n = len(edges)
    total = edges.sum()
    if total <= 0:
        return None
    window = np.hanning(n)
    spectrum = np.abs(np.fft.rfft((edges - edges.mean()) * window, 4 * n))
    step = sample_rate / (4 * n)
    first = 4 * 24
    last = int(min(bandwidth, sample_rate / 4) / step)
    if last <= first:
        return None
    band = spectrum[first:last]
    peak = float(band.max())
    if peak < max(8 * np.median(band), 0.12 * total):
        return None
    # The lowest strong line avoids reporting a harmonic as the symbol rate.
    maxima = (band[1:-1] > band[:-2]) & (band[1:-1] >= band[2:])
    strong = np.flatnonzero(maxima & (band[1:-1] >= 0.7 * peak))
    if not len(strong):
        return None
    return float((first + 1 + strong[0]) * step)


def _frequency_hint(channel, sample_rate, bandwidth):
    # Measure phase across a fraction of an occupied-band cycle to suppress
    # sample noise without wrapping either tone. Require repeated transitions.
    lag = max(1, int(0.35 * sample_rate / bandwidth))
    phase_step = np.angle(channel[lag:] * channel[:-lag].conj())
    frequencies = phase_step * sample_rate / (2 * np.pi * lag)
    # Average nearby frequency estimates within a small fraction of a symbol.
    smooth = min(lag * 2 + 1, 15)
    frequencies = np.convolve(frequencies, np.ones(smooth) / smooth, mode="valid")
    lower, upper = np.percentile(frequencies, [25, 75])
    separation = upper - lower
    if separation > 0.25 * bandwidth and lower < 0 < upper:
        distance = np.minimum(np.abs(frequencies - lower), np.abs(frequencies - upper))
        stable = distance < 0.1 * separation
        states = frequencies[stable] > (lower + upper) / 2
        if np.mean(stable) > 0.60 and np.count_nonzero(np.diff(states)) >= 6:
            edges = np.abs(frequencies[smooth:] - frequencies[:-smooth])
            clock = _symbol_clock(edges, sample_rate, bandwidth)
            if clock is not None or np.mean(stable) > 0.78:
                return _Hint(ModulationType.FSK, clock, float(separation / 2))
            return None

    # Repeated sawtooth sweeps can occupy the same bandwidth as audio FM.
    # Average over a few phase measurements before checking slope direction
    # so that small noise fluctuations do not look like changes of direction.
    block = max(1, int(2 * sample_rate / bandwidth))
    count = len(frequencies) // block
    if count < 12:
        return None
    trend = frequencies[: count * block].reshape(count, block).mean(axis=1)
    rising = np.mean(np.diff(trend) > 0)
    if not 0.25 < rising < 0.75:
        return None

    # The measured swing depends on the programme material. Do not infer
    # transmitter limits or stereo support from a short slice of audio.
    low, high = np.percentile(frequencies, [0.5, 99.5])
    swing = float((high - low) / 2)
    excursions = trend[np.abs(trend - (high + low) / 2) > 0.25 * swing]
    if np.count_nonzero(np.diff(excursions > (high + low) / 2)) < 6:
        return None
    if swing < 0.15 * bandwidth or swing > 0.75 * bandwidth:
        return None
    if bandwidth <= 25000 and 500 <= swing <= 7500:
        return _Hint("nfm", deviation=swing)
    if bandwidth >= 50000 and swing >= 15000:
        return _Hint("wfm", deviation=swing)
    return None


def _candidate(channel, sample_rate, bandwidth):
    """Conservative first-pass hints for an isolated signal, never decoder settings."""
    if not np.any(channel):
        return None

    # Squaring removes BPSK sign changes. QPSK needs the fourth power.
    # Look for a coherent line near the estimated carrier, allowing residual offset.
    n = len(channel)
    # Interpolate between bins so a half-bin offset does not hide a coherent line.
    frequencies = np.fft.fftfreq(4 * n, 1 / sample_rate)
    envelope = np.abs(channel)
    spread = np.std(envelope) / np.mean(envelope)
    phase = channel / np.maximum(envelope, np.mean(envelope) * 0.1)
    for order in (1, 2, 4):
        spectrum = np.abs(np.fft.fft(phase**order, 4 * n)) / n
        line = spectrum[np.abs(frequencies) <= order * bandwidth * 0.1].max()
        if line < 0.58:
            continue
        if order == 1:
            # Reject deep keying and phase modulation with a residual carrier.
            if (
                line > 0.85
                and 0.15 < spread < 0.55
                and np.percentile(envelope, 5) > 0.1 * np.mean(envelope)
            ):
                return _Hint(ModulationType.AM)
            break
        if spread < 0.35:
            mode = ModulationType.BPSK if order == 2 else ModulationType.QPSK
            # Phase transitions cause envelope dips after channel filtering.
            edges = np.maximum(np.median(envelope) - envelope, 0)
            return _Hint(mode, _symbol_clock(edges, sample_rate, bandwidth))
        return None
    if spread < 0.12:
        return _frequency_hint(channel, sample_rate, bandwidth)
    return None


def analyze_signal(
    samples: np.ndarray, sample_rate: float, vfo_offset_hz: float, span_hz: float
) -> SignalAnalysis:
    """Analyze the selected channel. Input offset is VFO minus SDR centre, in Hz.

    The caller supplies one continuous block at a single tuning and rate. Reserve
    half a channel either side for noise. Output offset is relative to the VFO.
    """
    if not all(isfinite(x) for x in (sample_rate, vfo_offset_hz, span_hz)):
        raise ValueError("Expected finite frequencies")
    if span_hz <= 0 or abs(vfo_offset_hz) + span_hz > sample_rate / 2:
        raise ValueError("Channel and noise reference must fit in the sampled spectrum")
    if samples.ndim != 1 or len(samples) < MIN_SAMPLES:
        raise ValueError("Need a longer one-dimensional IQ snapshot")
    iq = require_complex64(samples[:MAX_SAMPLES], "signal analysis")
    if not np.isfinite(iq).all():
        raise ValueError("Non-finite IQ samples")

    # Average at least 16 windows. Cap the FFT size for predictable memory use.
    size = min(32768, 1 << ((len(iq) // 16).bit_length() - 1))
    resolution = sample_rate / size
    if span_hz < 64 * resolution:
        raise ValueError("Too few frequency bins, provide more samples or decimate first")

    # RTL receivers can put a large spur at DC even on an empty channel.
    # Remove only the snapshot mean, not the mean of each FFT segment.
    iq = iq.astype(np.complex128)
    iq -= iq.mean()
    freqs, power = welch(iq, fs=sample_rate, nperseg=size, return_onesided=False, detrend=False)
    relative = np.fft.fftshift(freqs) - vfo_offset_hz
    power = np.fft.fftshift(power)
    inside = np.abs(relative) <= span_hz / 2
    reference = (~inside) & (np.abs(relative) < span_hz)
    noise = float(np.median(power[reference]))
    if not power.any():
        return SignalAnalysis("no_signal", len(iq), resolution)
    if noise <= 0:
        return SignalAnalysis("no_noise_reference", len(iq), resolution)

    density = power[inside] / noise
    positions = relative[inside]
    peak = 10 * log10(max(float(density.max()), 1e-30))
    if peak < 6:
        return SignalAnalysis("no_signal", len(iq), resolution, peak)
    # Avoid counting thousands of small positive fluctuations as occupied spectrum.
    excess = np.where(density > 2, density - 1, 0)
    cumulative = np.cumsum(excess)
    low, high = np.searchsorted(cumulative, cumulative[-1] * np.array([0.005, 0.995]))
    if low < 2 or high >= len(positions) - 2:
        return SignalAnalysis("clipped", len(iq), resolution, peak)

    occupied = slice(low, high + 1)
    width = int(high - low + 1)
    bandwidth = width * resolution
    offset = float(np.average(positions[occupied], weights=excess[occupied]))
    # Integrate noise across the whole occupied interval, including gaps between tones.
    ratio = float(density[occupied].mean() - 1)
    # Separated weak spurs can clear the peak threshold yet leave mostly
    # noise between them. Avoid reporting their separation as a signal width.
    if ratio < 1:
        return SignalAnalysis("uncertain", len(iq), resolution, peak)
    snr = 10 * log10(ratio)

    # A short FFT window can see just one dot or just silence. Inspect
    # key timing over the entire snapshot before calling a line a carrier.
    if snr >= 12 and bandwidth <= max(600, 4 * resolution):
        tone = float(positions[np.argmax(density)]) + vfo_offset_hz
        keying = keyed_carrier(iq, sample_rate, tone)
        if keying:
            return SignalAnalysis(
                "detected", len(iq), resolution, peak, offset, bandwidth, snr, keying
            )

    if snr < 12 or width <= 4:
        # Compare to the original PSD resolution, before any decimation.
        # A narrow carrier alone does not establish CW keying.
        candidate = "carrier" if snr >= 12 else None
        return SignalAnalysis(
            "detected", len(iq), resolution, peak, offset, bandwidth, snr, candidate
        )

    # Isolate only the chosen channel for the phase and envelope tests.
    # At RTL-SDR rates a narrow signal can have only a few symbols in
    # one FFT. Observe longer, then decimate after rejecting other channels.
    factor = min(len(iq) // (3 * size), int(sample_rate / (3 * span_hz)), 16)
    factor = max(1, factor)
    length = size * factor
    t = np.arange(length) / sample_rate
    mixer = np.exp(-2j * np.pi * (vfo_offset_hz + offset) * t)
    bins = np.fft.fftfreq(length, 1 / sample_rate) + offset
    # A short burst or a changing channel should not get a mode from a single window.
    hints: list[_Hint] = []
    quiet_carriers = 0
    for start in (0, (len(iq) - length) // 2, len(iq) - length):
        spectrum = np.fft.fft(iq[start : start + length] * mixer)
        spectrum[np.abs(bins) > span_hz / 2] = 0
        channel = np.fft.ifft(spectrum)[::factor]
        hint = _candidate(channel, sample_rate / factor, bandwidth)
        # A speech pause leaves a coherent carrier near the same centre.
        # Missing samples, noise and other modulations cannot vote for FM.
        if hint is None and bandwidth <= 25000:
            local_power = np.abs(np.fft.fft(channel)) ** 2
            near = np.abs(np.fft.fftfreq(size, factor / sample_rate)) <= max(150, resolution * 2)
            if local_power[near].sum() > 0.9 * local_power.sum():
                quiet_carriers += 1
                continue
        if hint is None or (hints and hint.mode != hints[0].mode):
            return SignalAnalysis("detected", len(iq), resolution, peak, offset, bandwidth, snr)
        hints.append(hint)

    if quiet_carriers:
        candidate = "nfm" if len(hints) == 2 and hints[0].mode == "nfm" else None
        return SignalAnalysis(
            "detected",
            len(iq),
            resolution,
            peak,
            offset,
            bandwidth,
            snr,
            candidate,
            agreeing_windows=2 if candidate else None,
        )

    # A mode can be clear even when there is too little timing evidence.
    baud = _consistent([h.baud for h in hints], 0.04)
    deviation = _consistent([h.deviation for h in hints], 0.25)
    return SignalAnalysis(
        "detected",
        len(iq),
        resolution,
        peak,
        offset,
        bandwidth,
        snr,
        hints[0].mode,
        baud,
        deviation,
        agreeing_windows=len(hints),
    )


def _consistent(values, tolerance):
    if None in values:
        return None
    middle = float(np.median(values))
    if max(values) - min(values) > tolerance * middle:
        return None
    return middle
